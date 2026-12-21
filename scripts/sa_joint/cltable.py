"""cltable.py CHECKPOINT OUT.npy : log P(number of clause boundaries an arc crosses, 0/1/2/3+ | label) from train gold, in the label
order of CHECKPOINT (add-one, backed off to the base label); row order = meta["labels"]"""
import sys,json,pickle,numpy as np; sys.path[:0]=["scripts","scripts/sa_joint"]; import seg_code,spacy,train_arcfactored as tr,clauses as CL; from collections import Counter,defaultdict
labels=json.load(open(sys.argv[1]+"/meta.json"))["labels"]; D=pickle.load(open("/private/tmp/claude-501/s/011787564432/scratchpad/joint/tag.pkl","rb")); nlp=spacy.blank("xx")
C=defaultdict(Counter); B=defaultdict(Counter)
for s,x in zip(tr.explode_sentences(tr.load("sa","train",nlp)),D["train"]):
    H=[0 if w.head.i==w.i else w.head.i+1 for w in s]; b=CL.boundaries(H,[w.dep_ for w in s],x["lab"],[w.lemma_ for w in s]); cum=np.concatenate([[0],np.cumsum(b)])
    for w in s:
        if w.head.i==w.i: continue
        lo,hi=sorted((w.i,w.head.i)); k=min(int(cum[hi]-cum[lo]),3); C[w.dep_][k]+=1; B[w.dep_.split("@")[0]][k]+=1
T=np.zeros((len(labels),4))
for i,l in enumerate(labels):
    base=B[l.split("@")[0]]; nb=sum(base.values()); prior=np.array([(base[k]+1)/(nb+4) for k in range(4)])
    c=C[l]; n=sum(c.values()); p=np.array([(c[k]+5*prior[k])/(n+5) for k in range(4)]); T[i]=np.log(p)
np.save(sys.argv[2],T)
for l in ("subj","comp:obj","det","mod","mod@relcl","mod@tcl","parataxis","conj:coord","comp:obj@sim","flat","discourse"):
    if l in labels: c=C[l]; n=sum(c.values()); print(f"{l:14s} n={n:6d} crosses 0/1/2/3+: "+" ".join(f"{100*c[k]/max(n,1):5.1f}" for k in range(4)))
