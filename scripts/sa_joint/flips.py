"""dev: what the parser does with gold (subject, nominal predicate) pairs, by kind of pair"""
import sys,json; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr,given as G; from collections import Counter,defaultdict
M=json.load(open(tr.corpus_path("sa","dev").replace(".spacy",".marks.json"))); T=defaultdict(Counter)
K=lambda x:"pers/dem" if x.lemma_ in G.PERS|G.DEM else "rel/wh" if x.lemma_ in G.REL|G.WH else "noun" if x.pos_ in("NOUN","PROPN") else "adj/num" if x.pos_ in("ADJ","NUM") else "pron"
for s in range(3):
    nlp=spacy.load(f"training_sa_rl4m_ev_s{s}_graft")
    for k,d in enumerate(tr.load("sa","dev",nlp)):
        for g in d.sents:
            P=[(t,t.head) for t in g if t.dep_.split("@")[0]=="subj" and t.head.pos_ in G.NOM and G.case(t)==G.case(t.head)=="Nom"]
            if not P: continue
            p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=M[k][g.start:g.end]
            for _,q in nlp.pipeline: p=q(p)
            for t,h in P:
                a,b=p[t.i-g.start],p[h.i-g.start]; r="right" if a.head.i==b.i and a.dep_[:4]=="subj" else "REVERSED" if b.head.i==a.i and b.dep_[:4]=="subj" else "same arc, other label" if a.head.i==b.i else "pred under subj, other label" if b.head.i==a.i else "not linked"
                for key in("all",K(t)+" / "+K(h)): T[key][r]+=1
                if G.case(a)!="Nom" or G.case(b)!="Nom": T["(tagger missed a nominative)"][r]+=1
for k,c in sorted(T.items(),key=lambda z:-sum(z[1].values())): n=sum(c.values()); print(f"{k:34s} n={n/3:.0f} "+", ".join(f"{a} {100*v/n:.0f}" for a,v in c.most_common()))
