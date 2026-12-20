# extra-root penalty: a tree with k roots pays lam*(k-1). dev, single sentences and joined pairs.
import sys,pickle; sys.path.insert(0,"scripts"); import seg_code,spacy,numpy as np,train_arcfactored as tr; from spacy.tokens import Doc
import sud_arcfactored_parser as ap; from sud_cle import mst as mst0
LAM=[0.]
def score(S,h): return sum(S[h[d],d] for d in range(1,len(h)))
def mst1(S):
    h=mst0(S); lam=LAM[0]
    if lam==0 or (lam>0 and (h[1:]==0).sum()<=1): return h
    best=(score(S,h)-lam*((h[1:]==0).sum()-1),h)
    # penalise every root by lam: the optimum of sum - lam*k over trees, exactly (k>=1 so the constant does not matter)
    T=S.copy(); T[0,1:]-=lam; h2=mst0(T); v=score(S,h2)-lam*((h2[1:]==0).sum()-1)
    return h2 if v>best[0] else h
ap.mst=mst1
def join(a,b):
    d=Doc.from_docs([a,b],ensure_whitespace=True); return d
R={}
for s in range(3):
    nlp=spacy.load(f"training_sa_rl4j_ev_s{s}_graft"); G=tr.explode_sentences(tr.load("sa","dev",nlp)); P=nlp.get_pipe("parser"); X=[]
    sets=dict(single=[(g,) for g in G],pairs=[(G[i],G[i+1]) for i in range(0,len(G)-1,2)])
    for nm,sets_ in sets.items():
        pre=[]
        for gs in sets_:
            ds=[tr.input_doc(nlp,g,["NORM","Compound"]) for g in gs]; w=[t.text for d in ds for t in d]; d=Doc(nlp.vocab,words=w)
            for t,u in zip(d,[t for q in ds for t in q]):
                t.norm_=u.norm_
                if u.morph.get("Compound"): t.set_morph("Compound=Yes")
            for q in("tok2vec","tagger","morphologizer","lemmatizer"): d=nlp.get_pipe(q)(d)
            pre.append(d)
        for lam in(-.5,0.,.5,1.,1.5,2.):
            LAM[0]=lam; n=u=l=ro=k=0; ex=0
            for gs,d0 in zip(sets_,pre):
                d=P(d0.copy()); o=0; pr={t.i for t in d if t.head.i==t.i}; gr=set()
                for g in gs:
                    for t in g:
                        a=d[o+t.i]; n+=1; h=a.head.i-o==t.head.i; u+=h; l+=h and a.dep_==t.dep_
                        if t.head.i==t.i: gr.add(o+t.i)
                    o+=len(g)
                ro+=pr==gr; k+=len(pr); ex+=len(gr)
            R.setdefault((nm,lam),[]).append((100*u/n,100*l/n,100*ro/len(pre),k/ex))
for k,v in R.items(): print(k,"UAS %.2f LAS %.2f root set right %.1f%% roots/gold roots %.2f"%tuple(np.mean(v,0)),[round(x[1],2) for x in v])
