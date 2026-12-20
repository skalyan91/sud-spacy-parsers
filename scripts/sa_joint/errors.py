import pickle,sys; from collections import Counter,defaultdict
J=sys.argv[1]; O=pickle.load(open(J+"/pred_dev.pkl","rb")); S=range(3); N=sum(len(o["hl"]) for o in O)
b=lambda l:l.split("@")[0]
def rows():
    for o in O:
        for i,(gh,gl) in enumerate(o["hl"]):
            for s in S: yield o,i,s,gh,gl
g=Counter();m={k:[Counter(),Counter(),Counter()] for k in("sc","jo")}; lo=Counter(); err=Counter(); hok=Counter()
for o,i,s,gh,gl in rows():
    g[b(gl)]+=1
    for k in m:
        h,l=o[k][s]; h,l=h[i],l[i]; m[k][0][b(l)]+=1; ok=h==gh and l==gl; m[k][1][b(gl)]+=ok; m[k][2][b(gl)]+=h==gh
        err[k,"right" if ok else "label only" if h==gh else "head only" if l==gl else "both"]+=1
        err[k,"base-label LAS"]+=h==gh and b(l)==b(gl)
        c=lambda x:"OBL" if b(x) in("udep","mod","comp:obl") else x
        err[k,"LAS merging udep/mod/comp:obl"]+=h==gh and c(l)==c(gl)
        if k=="jo" and h==gh and l!=gl: lo[gl,l]+=1
for k,v in sorted(err.items()): print(k,round(100*v/3/N,2))
print("label n | scorer UAS LAS F | joint UAS LAS F | share of joint errs")
E=3*N-err["jo","right"]
for l,n in g.most_common(20):
    r=[]
    for k in("sc","jo"): p,c,u=m[k]; r+=[100*u[l]/n,100*c[l]/n,200*c[l]/(p[l]+n)]
    print(f"{l:14s}{n//3:6d} | "+" ".join(f"{x:5.1f}" for x in r[:3])+" | "+" ".join(f"{x:5.1f}" for x in r[3:])+f" | {100*(n-m['jo'][1][l])/E:.1f}")
t=sum(lo.values()); print("label-only confusions, gold>pred, share"); 
sym=Counter()
for (a,c),n in lo.items(): sym[tuple(sorted((a,c)))]+=n
for (a,c),n in sym.most_common(22): print(f"  {a} / {c}: {n/3:.0f} ({100*n/t:.1f}%)  {a}>{c} {lo[a,c]/3:.0f}")
# structure
def cross(H):
    A=[(min(h,d+1),max(h,d+1)) for d,h in enumerate(H)]
    return [any(a<x<c<y or x<a<y<c for x,y in A) if H[j] else False for j,(a,c) in enumerate(A)]
bk=defaultdict(lambda:[0,0,0,0,0]); at=Counter(); ln=Counter()
def anc(H,i):
    r=[];x=i+1
    while H[x-1] and len(r)<200: x=H[x-1]; r.append(x)
    return r
for o in O:
    H=[h for h,_ in o["hl"]]; X=cross(H); n=len(H)
    for i in range(n):
        dist=abs(H[i]-i-1); ks=["root" if H[i]==0 else "dist "+("1" if dist==1 else "2-3" if dist<4 else "4-7" if dist<8 else "8+"),"crossing" if X[i] else "not crossing","len "+("1-5" if n<6 else "6-10" if n<11 else "11-20" if n<21 else "21+")]
        if H[i]: ks.append("head right of dep" if H[i]>i+1 else "head left of dep")
        for s in S:
            v=[o["sc"][s][0][i]==H[i],o["sc"][s][0][i]==H[i] and o["sc"][s][1][i]==o["hl"][i][1],o["jo"][s][0][i]==H[i],o["jo"][s][0][i]==H[i] and o["jo"][s][1][i]==o["hl"][i][1]]
            for k in ks:
                q=bk[k]; q[0]+=1
                for j in range(4): q[j+1]+=v[j]
            p=o["jo"][s][0][i]
            if p!=H[i]:
                A=anc(H,i)
                at["gold root, given a head" if H[i]==0 else "made root" if p==0 else "attached to its own descendant" if i+1 in anc(H,p-1) else "to grandparent or higher" if p in A else "to a sibling" if H[p-1]==H[i] else "to a descendant of a sibling" if H[i] in anc(H,p-1) else "elsewhere"]+=1
for k,q in sorted(bk.items()): print(f"{k:20s} {q[0]//3:6d} scorer {100*q[1]/q[0]:.1f}/{100*q[2]/q[0]:.1f} joint {100*q[3]/q[0]:.1f}/{100*q[4]/q[0]:.1f}")
t=sum(at.values()); print("wrong heads",t/3,[(k,round(100*v/t,1)) for k,v in at.most_common()])
# seed agreement
ag=Counter()
for o in O:
    for i,(gh,gl) in enumerate(o["hl"]):
        ag[sum(o["jo"][s][0][i]==gh and o["jo"][s][1][i]==gl for s in S)]+=1
print("seeds right",{k:round(100*v/N,1) for k,v in sorted(ag.items())})
# morphology
F=["POS"]+["?"]*20
import os; sys.path.insert(0,"scripts"); import sud_morph_pair as mp; FE=mp.FEATS
def kind(a,c):
    df={FE[j] for j in range(len(FE)) if a[j]!=c[j]}
    return "POS" if "POS" in df else "case" if "Case" in df else "gender only" if df=={"Gender"} else "number(+gender)" if df<={"Number","Gender"} else "verbal"
a0=Counter();a1=Counter();fx=Counter();br=0;nc=0;pp0=Counter();pp1=Counter();tab=defaultdict(lambda:[0,0,0])
for o in O:
    for i,(gh,gl) in enumerate(o["hl"]):
        G=o["gv"][i];p=o["p0"][i]
        if p!=G: a0[kind(G,p)]+=3; pp0[tuple(sorted((G[0],p[0])))]+=3*(G[0]!=p[0])
        for s in S:
            q=o["rd"][s][i]
            if q!=G: a1[kind(G,q)]+=1; nc+=not o["cand"][i]; br+=p==G; pp1[tuple(sorted((G[0],q[0])))]+=G[0]!=q[0]
            hr=gh==0 or o["rd"][s][gh-1]==o["gv"][gh-1]; t=tab[("dep ok" if q==G else "dep bad")+(", head ok" if hr else ", head bad")]; t[0]+=1; t[1]+=o["jo"][s][0][i]==gh; t[2]+=o["jo"][s][0][i]==gh and o["jo"][s][1][i]==gl
print("morph before",sum(a0.values())/3,{k:v//3 for k,v in a0.items()}); print("after",sum(a1.values())/3,{k:round(v/3) for k,v in a1.items()},"broken",br/3,"not candidate",nc/3)
print({k:v//3 for k,v in pp0.most_common(8)}); print({k:round(v/3) for k,v in pp1.most_common(8)})
for k,t in tab.items(): print(k,t[0]//3,"%.1f/%.1f"%(100*t[1]/t[0],100*t[2]/t[0]))
