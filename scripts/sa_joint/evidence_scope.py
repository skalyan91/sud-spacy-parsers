# verb evidence restricted by dependent class, dev, runtime code; then build the arms
import sys,copy; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr; from collections import Counter
B=lambda s:s.split("@")[0]; R={}
rules=dict(all=lambda k:True,cased_nominals=lambda k:k.startswith("N|") and k!="N|",nominals=lambda k:k.startswith("N|"),cased_any=lambda k:not k.endswith("|"))
for s in range(3):
    nlp=spacy.load(f"training_sa_joint_ev_s{s}_graft"); P=nlp.get_pipe("parser"); ev=P.joint.evidence; H0,W0=ev.heads,ev.weight; G=tr.explode_sentences(tr.load("sa","dev",nlp)); base=[]
    for x in G:
        d=tr.input_doc(nlp,x,["NORM","Compound"])
        for q in("tok2vec","tagger","morphologizer","lemmatizer"): d=nlp.get_pipe(q)(d)
        base.append(d)
    for nm,w in [("none",0)]+[(n,w) for n in rules for w in((.5,) if n=="all" else (.5,.7))]:
        ev.heads={} if nm=="none" else {k:v for k,v in H0.items() if rules[nm](k.split("\t")[1])}; ev.weight=w; ev._rows={}; n=u=l=0; g=Counter();p=Counter();c=Counter()
        for x,d0 in zip(G,base):
            d=P(d0.copy())
            for a,b in zip(d,x): n+=1; h=a.head.i==b.head.i; ok=h and a.dep_==b.dep_; u+=h; l+=ok; g[B(b.dep_)]+=1; p[B(a.dep_)]+=1; c[B(b.dep_)]+=ok
        R.setdefault((nm,w),[]).append([100*u/n,100*l/n]+[200*c[k]/(g[k]+p[k]) for k in("parataxis","comp:aux","comp:obl","comp:obj","udep","conj:coord")])
import numpy as np
print("mean UAS LAS parataxis comp:aux comp:obl comp:obj udep conj:coord | LAS by seed")
for k,v in R.items(): print(k,np.mean(v,0).round(2).tolist(),[round(x[1],2) for x in v])
