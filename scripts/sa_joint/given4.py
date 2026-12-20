"""Does a stretch with no verb and exactly two nominative groups force a predication? Gold train/dev, then the parser on dev."""
import sys,random; sys.path[:0]=["scripts","scripts/sa_joint"]; import given as G,json,spacy,seg_code,train_arcfactored as tr; from collections import Counter,defaultdict
from spacy.tokens import DocBin
V=("VERB","AUX"); lab=lambda t:t.dep_.split("@")[0]
marks={s:json.load(open(tr.corpus_path("sa",s).replace(".spacy",".marks.json"))) for s in("train","dev")}
def stretches(s,m):
    a=0
    for i in range(len(s)):
        if m[i] or i==len(s)-1: yield [s[j] for j in range(a,i+1)]; a=i+1
def key(x): return "dem" if x.lemma_ in G.DEM else "pers" if x.lemma_ in G.PERS else "rel" if x.lemma_ in G.REL else "wh" if x.lemma_ in G.WH else "noun" if x.pos_ in("NOUN","PROPN") else "adj" if x.pos_ in("ADJ","NUM") else "pron"
def bare(st):
    """exactly two nominatives and nothing else that could be the predicate"""
    if any(t.pos_ in V for t in st): return None
    n=[t for t in st if G.case(t)=="Nom" and t.pos_ in G.NOM and lab(t)!="compound" and t.morph.get("Compound")!=["Yes"]]
    return n if len(n)==2 else None
C=defaultdict(Counter); ex=defaultdict(list)
def gold(split):
    for d,M in zip(DocBin().from_disk(tr.corpus_path("sa",split)).get_docs(G.nlp.vocab),marks[split]):
        for s in d.sents:
            for st in stretches(s,M[s.start:s.end]): yield s,st,len(st)==len(s)
def rel(a,b):
    if a.head.i==b.i: return "PRED" if lab(a)=="subj" else lab(a)
    if b.head.i==a.i: return "PRED" if lab(b)=="subj" else lab(b)
    return "not linked"
for split in("train","dev"):
    C.clear()
    for s,st,whole in gold(split):
        n=bare(st)
        if not n: continue
        k=" + ".join(sorted(map(key,n))); r=rel(*n); C["stretch is the whole sentence" if whole else "stretch inside a longer sentence"][r]+=1
        if whole: C[k][r]+=1; ex[k,r=="PRED"].append(s) if split=="train" else None
    print("\n==",split,"verbless stretches with exactly two nominatives")
    for k,c in sorted(C.items(),key=lambda z:-sum(z[1].values()))[:11]: t=sum(c.values()); print(f"  {k:34s} n={t:5d} predication {100*c['PRED']/t:5.1f}% ",c.most_common(5)[1:] if c.most_common(1)[0][0]=="PRED" else c.most_common(4))
random.seed(5)
for k in("dem + noun","adj + noun","noun + noun"):
    print("\n not predication in gold:",k)
    for s in random.sample(ex[k,False],min(9,len(ex[k,False]))): print("   "," ".join(f"{t.text}/{t.dep_}" for t in s)[:170])
T=defaultdict(Counter); q=[0,0,0]
for sd in range(3):
    nlp=spacy.load(f"training_sa_rl4m_ev_s{sd}_graft")
    for k,d in enumerate(tr.load("sa","dev",nlp)):
        for g in d.sents:
            m=marks["dev"][k][g.start:g.end]; p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=m
            for _,c in nlp.pipeline: p=c(p)
            for a,b in zip(stretches(g,m),stretches(p[:],m)):
                for nm,n,o in(("gold tags: two nominatives",bare(a),0),("predicted tags: two nominatives",bare(b),1)):
                    if not n or len(a)!=len(g): continue
                    x=[g[t.i-n[0].doc[0].i-(g.start if n[0].doc is g.doc else 0)] for t in n] if False else None
                    ix=[t.i-(g.start if o==0 else 0) for t in n]; gr=rel(g[ix[0]],g[ix[1]]); pr=rel(p[ix[0]],p[ix[1]])
                    T[nm][("gold pred" if gr=="PRED" else "gold other")+" / parser "+("pred" if pr=="PRED" else "other")]+=1
print()
for k,c in T.items(): print(k,{a:round(b/3) for a,b in c.items()})
