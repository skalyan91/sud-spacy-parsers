"""Two-noun verbless clauses: is the context there to be given, is the treebank consistent, and what can a small classifier
learn from givenness, order, particles and each lemma's own habits? Fitted on train, scored on dev."""
import sys,re,math; sys.path.insert(0,"scripts"); sys.path.insert(0,"scripts/sa_joint"); import given as G,numpy as np; from collections import Counter,defaultdict
D="assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-%s"; import build_sa_udep_corpus as B
src={"train":[j for j in B.JOBS if "train" in j[1]][0],"dev":[j for j in B.JOBS if "dev" in j[1]][0]}
def meta(split):
    out=[]; cur={}
    for a,_ in src[split][2]:
        f=a if isinstance(a,str) else str(a)
        for L in open(f):
            if L.startswith("# ") and " = " in L: k,_,v=L[2:].strip().partition(" = "); cur[k]=v
            elif not L.strip() and cur: out.append(cur); cur={}
        if cur: out.append(cur); cur={}
    return out
def typ(x): return "pro" if x.lemma_ in G.PERS|G.DEM else "rel" if x.lemma_ in G.REL|G.WH or x.pos_=="PRON" else "noun" if x.pos_ in("NOUN","PROPN") else "adj"
def collect(split):
    S=list(G.sents(split)); M=meta(split); assert len(S)==len(M),(len(S),len(M)); P=[]; hist=[]; text=None; gap=Counter(); last=None
    for s,m in zip(S,M):
        t=m.get("citation_text"); n=int(re.match(r"\d+",m["sent_id"])[0]) if re.match(r"\d+",m["sent_id"]) else None
        if t!=text: hist=[]; text=t; gap["new text"]+=1
        elif last is not None and n is not None: gap["next line or same" if 0<=n-last<=1 else "gap"]+=1; hist=hist if 0<=n-last<=3 else []
        last=n
        for x in s:
            h=x.head
            if x.dep_.split("@")[0]=="subj" and h.pos_ in G.NOM and G.case(h)==G.case(x)=="Nom" and not any(c.dep_.startswith("comp:pred") for c in h.children):
                P.append((x,h,[dict(z) for z in hist[-20:]],t,s))
        r={}
        for x in s:
            if x.pos_ in G.NOM: r[x.lemma_]="P" if x.dep_=="ROOT" else "S" if x.dep_.startswith("subj") else "o"
        hist.append(r)
    print(split,"pairs",len(P),dict(gap)); return P
def feats(a,b,hist,L,s,on):
    """antisymmetric features: positive = a is the subject"""
    f={}
    def rec(x):
        for k,h in enumerate(reversed(hist)):
            if x.lemma_ in h: return k
        return 99
    if "given" in on:
        ra,rb=rec(a),rec(b)
        for w in(1,3,10,20): f[f"g{w}"]=(ra<w)-(rb<w)
        f["freq"]=math.log1p(sum(a.lemma_ in h for h in hist))-math.log1p(sum(b.lemma_ in h for h in hist))
        f["wasP"]=any(h.get(a.lemma_)=="P" for h in hist[-2:])-any(h.get(b.lemma_)=="P" for h in hist[-2:]); f["wasS"]=any(h.get(a.lemma_)=="S" for h in hist[-2:])-any(h.get(b.lemma_)=="S" for h in hist[-2:])
    if "type" in on:
        for k in("pro","rel","noun","adj"): f["t"+k]=(typ(a)==k)-(typ(b)==k)
    if "pos" in on:
        o=1 if a.i<b.i else -1; f["first"]=o
        nb=lambda x,w:x.i+1<s.end and x.doc[x.i+1].lemma_ in w
        pw={"vai","ha","u","hi"}; f["pw"]=nb(a,pw)-nb(b,pw); f["eva"]=nb(a,{"eva"})-nb(b,{"eva"}); f["fin"]=(a.i==s.end-1)-(b.i==s.end-1); f["ini"]=(a.i==s.start)-(b.i==s.start)
        f["firstvai"]=o*any(t.lemma_ in pw for t in s); f["num"]=((a.morph.get("Number")==["Plur"])-(b.morph.get("Number")==["Plur"]))
    if "lex" in on:
        sc=lambda x:(L[x.lemma_,1]-L[x.lemma_,0]*1.0)/(L[x.lemma_,1]+L[x.lemma_,0]+2.0); f["lex"]=sc(a)-sc(b)
        f["seen"]=0
    return f
def lex(P,skip=None):
    L=Counter()
    for x,h,*_ in P: L[x.lemma_,1]+=1; L[h.lemma_,0]+=1
    return L
def fit(P,on,L):
    X=[];
    for x,h,hi,t,s in P:
        L2=L
        if "lex" in on: L2=L.copy(); L2[x.lemma_,1]-=1; L2[h.lemma_,0]-=1     # leave this pair out
        X.append(feats(x,h,hi,L2,s,on))
    K=sorted(X[0]); A=np.array([[float(f[k]) for k in K] for f in X]); w=np.zeros(len(K))
    for _ in range(3000): p=1/(1+np.exp(-A@w)); w+=0.5*(A.T@(1-p)/len(A)-1e-4*w)
    return K,w
def acc(P,K,w,on,L): 
    c=[sum(w[i]*float(f[k]) for i,k in enumerate(K)) for x,h,hi,t,s in P for f in[feats(x,h,hi,L,s,on)]]; return 100*np.mean([(v>0)+.5*(v==0) for v in c])
if __name__=="__main__":
    tr,dv=collect("train"),collect("dev"); nn=lambda P:[p for p in P if typ(p[0])==typ(p[1])=="noun"]
    for nm,T,V in(("all",tr,dv),("two nouns",nn(tr),nn(dv))):
        L=lex(T); print("\n",nm,len(T),len(V))
        for on in(["type"],["given"],["pos"],["lex"],["type","given"],["pos","given"],["pos","lex"],["type","pos"],["type","pos","lex"],["type","pos","given"],["type","pos","given","lex"]):
            K,w=fit(T,on,L); print(f"  {'+'.join(on):22s} train {acc(T,K,w,on,L) if 'lex' not in on else float('nan'):.1f} dev {acc(V,K,w,on,L):.1f}")
        print("  weights",{k:round(float(v),2) for k,v in zip(K,w)})
    by=defaultdict(list)
    for x,h,hi,t,s in nn(tr): by[t].append(x.i>h.i)
    print("\npredicate first, two nouns, by text:",{t:f"{100*np.mean(v):.0f}% of {len(v)}" for t,v in sorted(by.items(),key=lambda z:-len(z[1]))[:14]})
    pr=defaultdict(Counter); 
    for x,h,hi,t,s in nn(tr)+nn(dv): pr[frozenset((x.lemma_,h.lemma_))][x.lemma_]+=1
    r=[c for c in pr.values() if sum(c.values())>1]; print("noun pairs seen more than once",len(r),"tokens",sum(sum(c.values()) for c in r),"| agree with majority %.1f%%"%(100*sum(max(c.values()) for c in r)/sum(sum(c.values()) for c in r)))
    for k,c in sorted(pr.items(),key=lambda z:-min(z[1].values()) if len(z[1])>1 else 0)[:14]: print("   ",dict(c))
