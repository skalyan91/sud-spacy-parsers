import sys,pickle; sys.path.insert(0,"scripts"); from collections import Counter,defaultdict
b=lambda l:l.split("@")[0]; V=("VERB","AUX")
def load(sp):
    out=[];cur=[]
    for L in open(f"assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-{sp}.relabeled_rules.conllu"):
        L=L.rstrip("\n")
        if L and L[0]!="#":
            f=L.split("\t")
            if f[0].isdigit(): cur.append((f[1],f[2],f[3],f[5],int(f[6]),"ROOT" if f[7]=="root" else f[7]))
        elif not L and cur: out.append(cur);cur=[]
    return out
def kind(s,i):
    """iti at index i (0-based); returns (pattern, relation)"""
    h,l=s[i][4],s[i][5]; q=[j for j in range(len(s)) if s[j][4]==i+1 and b(s[j][5])=="comp:obj"]
    q=q[0] if q else None
    if h==0: return "iti is root",q
    if h>i+1: return "attaches to the right",q
    H=s[h-1]
    if b(l) in("flat","parataxis","conj:coord","cc","conj:dicto","conj"): return "chained to earlier part of quote ("+b(l)+")",q
    return "attaches left to "+("a verb" if H[2] in V else "a non-verb"),q
T=load("train"); C=Counter();D=defaultdict(Counter);F=Counter()
for s in T:
    for i,w in enumerate(s):
        if w[1]=="iti":
            k,q=kind(s,i); C[k]+=1
            if q is not None: D[k]["complement is previous word"]+=q==i-1
            if "flat" in k: D[k]["head is two words back"]+=w[4]==i-1; 
            if "chained" in k:
                j=w[4]-1; seen=0
                while s[j][4] and b(s[j][5]) in("flat","parataxis","conj:coord","cc","conj") and s[j][4]<j+1 and seen<200: j=s[j][4]-1; seen+=1
                top=s[j]; D[k]["chain top -> "+("ROOT" if top[4]==0 else b(top[5])+(" of verb" if s[top[4]-1][2] in V else " of other"))+(" right" if top[4]>i+1 else " left" if top[4] else "")]+=1
n=sum(C.values()); print("train iti",n)
for k,v in C.most_common(): print(f"  {k:52s}{v:5d} {100*v/n:.1f}%",{a:f"{100*x/v:.0f}%" for a,x in D[k].most_common(7)})
P=pickle.load(open(sys.argv[1]+"/ev/pred_dev.pkl","rb")); S=load("dev"); A=defaultdict(lambda:[0,0,0]); M=defaultdict(Counter)
for s,o in zip(S,P):
    assert len(s)==len(o["words"])
    for i,w in enumerate(s):
        if w[1]=="iti":
            k,q=kind(s,i)
            for z in range(3):
                H,L=o["jo"][z]; a=A[k]; a[0]+=1; a[1]+=H[i]==w[4]; a[2]+=H[i]==w[4] and L[i]==w[5]
                if H[i]!=w[4]:
                    s2=list(s); s2[i]=s[i][:4]+(H[i],L[i]); M[k][kind(s2,i)[0]]+=1
print("\ndev, by gold pattern")
for k,a in sorted(A.items(),key=lambda z:-z[1][0]): print(f"  {k:52s} n={a[0]//3:4d} UAS {100*a[1]/a[0]:.1f} LAS {100*a[2]/a[0]:.1f}  wrong as:",{x:round(y/3) for x,y in M[k].most_common(4)})
# quoted material: accuracy of tokens in the flat chains and of chain tops
fl=[0,0]
# hi / vai in verbless sentences: which side is the predicate?
def verbless(s): return not any(x[2] in V for x in s)
for p in("hi","vai"):
    R=defaultdict(Counter)
    for s in T:
        if not verbless(s): continue
        for i,w in enumerate(s):
            if w[1]!=p or i==0 or w[4]==0: continue
            r=[j for j,x in enumerate(s) if x[4]==0][0]; pv=s[i-1]; nx=next((x for x in s[i+1:] if x[2] not in("PART","ADV","CCONJ")),None)
            key=(pv[2]+(" "+("Nom" if "Case=Nom" in pv[3] else "other case")), (nx[2] if nx else "end")); R[key]["predicate is the word before" if r==i-1 else "predicate after" if r>i else "predicate earlier"]+=1
    print("\n",p,"verbless sentences:",sum(sum(c.values()) for c in R.values()))
    for k,c in sorted(R.items(),key=lambda z:-sum(z[1].values()))[:9]: print("  before:",k[0],"| after:",k[1],sum(c.values()),dict(c.most_common()))
# dev: verbless sentences with hi/vai: what the parser does
Q=Counter()
for s,o in zip(S,P):
    if not verbless(s): continue
    r=[j for j,x in enumerate(s) if x[4]==0][0]; k=next((p for p in("hi","vai") if any(x[1]==p for x in s)),"neither")
    i=next((i for i,x in enumerate(s) if x[1]==k),None)
    for z in range(3):
        H=o["jo"][z][0]; pr=[j for j,h in enumerate(H) if h==0]; Q[k,"n"]+=1; Q[k,"right"]+=pr==[r]
        if i is not None and pr!=[r]: side=lambda j:"before" if j<i else "after"; Q[k,"gold "+side(r)+" pred "+("two roots" if len(pr)>1 else side(pr[0]))]+=1
print({k:round(v/3) for k,v in Q.items()})
# clause-level rate: head of hi/vai's clause, over clause heads generally
B=Counter()
for s in T:
    for x in s:
        if x[4]==0 or b(x[5]) in("parataxis",) or b(x[5])=="conj:coord" and x[2] in V: B["clause"]+=1; B["nominal"]+=x[2] not in V
print("clause heads that are not verbs",round(100*B["nominal"]/B["clause"],1))
