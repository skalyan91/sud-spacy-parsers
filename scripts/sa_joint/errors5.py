"""errors5.py OUTDIR: what the new parser got better and worse at, joined pairs, quotations, and verbless/nominal roots"""
import sys,pickle,random; sys.path.insert(0,"scripts"); from collections import Counter,defaultdict
O=pickle.load(open(sys.argv[1]+"/pred_dev.pkl","rb")); P=pickle.load(open(sys.argv[1]+"/pairs.pkl","rb")); b=lambda l:l.split("@")[0]; S=range(3)
def sc(o,k,i):
    h,l=o["hl"][i]; return sum(o[k][s][0][i]==h and o[k][s][1][i]==l for s in S),sum(o[k][s][0][i]==h for s in S)
print("== joined pairs: where the loss is")
T=defaultdict(lambda:[0]*5); R=Counter(); B=defaultdict(Counter)
sg={}
for o in P:
    n=len(o["words"]); c=o["cut"]; g={i for i,(h,_) in enumerate(o["hl"]) if h==0}
    for k in("sc","jo"):
        for s in S:
            H,L=o[k][s]; r={i for i,h in enumerate(H) if h==0}
            x=sum((i<c)!=(h-1<c) for i,h in enumerate(H) if h); B[k]["glued" if x else "kept apart"]+=1
            B[k]["roots exactly right" if r==g else "too few roots" if len(r)<2 else "two roots, wrong" if len(r)==2 else "too many roots"]+=1
            f=[L[i] for i,h in enumerate(H) if h and (i<c)!=(h-1<c)]
            if k=="jo" and x: R["link "+b(f[0])+(" 2nd->1st" if [i for i,h in enumerate(H) if h and (i<c)!=(h-1<c)][0]>=c else " 1st->2nd")]+=1
            ok=sum(H[i]==h and L[i]==l for i,(h,l) in enumerate(o["hl"])); t=T[k,"glued" if x else "apart"]; t[0]+=n; t[1]+=ok
for k,v in B.items(): print(k,{a:round(100*x/3/len(P),1) for a,x in v.items()})
for k,t in T.items(): print(k,"tokens",t[0]//3,"LAS %.1f"%(100*t[1]/t[0]))
t=sum(R.values()); print([(k,round(100*v/t,1)) for k,v in R.most_common(12)])
G=defaultdict(lambda:[0,0])
for o in P:
    c=o["cut"]; A=o["pos"]; r=[i for i,(h,_) in enumerate(o["hl"]) if h==0]; w=o["lem"][c]; V=("VERB","AUX")
    key=["2nd opens with "+(w if w in("tad","atha","sa","eta","yad","na","iti") else "other"),"roots "+"+".join("V" if A[i] in V else "N" for i in r)]
    for s in S:
        H=o["jo"][s][0]; x=any(h and (i<c)!=(h-1<c) for i,h in enumerate(H))
        for k in key: G[k][0]+=1; G[k][1]+=x
print("glued %:",[(k,v[0]//3,round(100*v[1]/v[0])) for k,v in sorted(G.items(),key=lambda z:-z[1][0])])
print("\n== quotations (dev)"); Q=defaultdict(lambda:[0]*5); why=Counter(); ex=[]
for o in O:
    for q,w in enumerate(o["lem"]):
        if w!="iti": continue
        cs=[i for i in range(q) if o["hl"][i]==(q+1,"comp:obj")]
        if not cs: kk="no complement"
        else:
            c=cs[-1]; ks=[b(l) for i,(h,l) in enumerate(o["hl"]) if h==c+1]
            kk="one word" if q-c==1 and not ks else "mantra (flat)" if "flat" in ks else "several clauses" if "parataxis" in ks else "one clause/phrase"
        h,l=o["hl"][q]; lab="root" if h==0 else b(l)+(" right" if h-1>q else " left")
        a,u=sc(o,"jo",q); a0,u0=sc(o,"sc",q)
        for k in("quote: "+kk,"iti as "+lab):
            t=Q[k]; t[0]+=3; t[1]+=a; t[2]+=u; t[3]+=a0
            if cs: t[4]+=sc(o,"jo",cs[-1])[0]
        for s in S:
            ph,pl=o["jo"][s][0][q],o["jo"][s][1][q]
            if ph!=h:
                why["gold root, given a head" if h==0 else "made root" if ph==0 else ("verb" if o["gv"][ph-1][0] in("VERB","AUX") else "nonverb")+" instead of "+("verb" if o["gv"][h-1][0] in("VERB","AUX") else "nonverb")]+=1
                if s==0: ex.append((o,q,ph,pl,h,l))
            elif pl!=l: why["label only: "+l+" > "+pl]+=1
for k,t in sorted(Q.items(),key=lambda z:(z[0][:3],-z[1][0])): print(f"{k:28s} n={t[0]//3:4d} iti UAS {100*t[2]/t[0]:.0f} LAS {100*t[1]/t[0]:.0f} (old+rule {100*t[3]/t[0]:.0f}) quotation head {100*t[4]/t[0]:.0f}")
print([(k,round(v/3)) for k,v in why.most_common(16)]); random.seed(2)
for o,q,ph,pl,h,l in random.sample(ex,16): print("  "," ".join(f"{w}[{i+1}]" if i+1 in(q+1,h,ph) else w for i,w in enumerate(o["words"]))[:260],"| iti",q+1,"GOLD",h,l,"PRED",ph,pl)
print("\n== labels: gain over the old parser + rule, in tokens")
D=Counter();N=Counter()
for o in O:
    for i,(h,l) in enumerate(o["hl"]):
        if o["lem"][i]=="iti": l="(iti)"
        D[b(l)]+=(sc(o,"jo",i)[0]-sc(o,"sc",i)[0])/3; N[b(l)]+=1
print([(k,N[k],round(v)) for k,v in sorted(D.items(),key=lambda z:-z[1]) if abs(v)>=4])
print("\n== adverbs and particles by lemma"); A=defaultdict(lambda:[0,0,0]); C=defaultdict(Counter)
for o in O:
    for i,g in enumerate(o["gv"]):
        if g[0] in("ADV","PART","SCONJ","CCONJ") and o["lem"][i]!="iti":
            a,u=sc(o,"jo",i); t=A[o["lem"][i]]; t[0]+=3; t[1]+=u; t[2]+=a; h,l=o["hl"][i]
            for s in S:
                p=o["jo"][s][0][i],o["jo"][s][1][i]
                if p!=(h,l): C[o["lem"][i]]["label "+l+">"+p[1] if p[0]==h else "head"+("" if l==p[1] else "+label")]+=1
for k,t in sorted(A.items(),key=lambda z:z[1][2]-z[1][0])[:14]: print(f"{k:8s} n={t[0]//3} UAS {100*t[1]/t[0]:.0f} LAS {100*t[2]/t[0]:.0f} wrong {round((t[0]-t[2])/3)}",[(a,round(v/3)) for a,v in C[k].most_common(4)])
