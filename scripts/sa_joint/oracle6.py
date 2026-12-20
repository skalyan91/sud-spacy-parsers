"""oracle6.py PIPELINE+JOINT.npz@NET.pt : dev LAS on single sentences with parts of the predicted morphology replaced by gold"""
import sys,json; sys.path[:0]=["scripts","scripts/sa_joint"]; import numpy as np,spacy,seg_code,train_arcfactored as tr,newtag as N,tagdata as TD; from collections import Counter; from spacy.tokens import DocBin
mod,_,net=sys.argv[1].partition("@"); mod,_,jn=mod.partition("+"); nlp=spacy.load(mod); ps=nlp.get_pipe("parser"); T=N.Tagger(net); ps.joint=N.JointReading.from_disk(jn); N.install(nlp,T); ps.meta["root_penalty"]=1.0; ix={l:i for i,l in enumerate(T.labs)}
path=tr.corpus_path("sa","dev"); M=json.load(open(path.replace(".spacy",".marks.json"))); c=Counter(); miss=0
for k,d in enumerate(DocBin().from_disk(path).get_docs(nlp.vocab)):
    for s in d.sents:
        g=s.as_doc(); p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=M[k][s.start:s.end]; p.user_data["cpd"]=["Compound=Yes" in str(t.morph) for t in g]
        for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: p=nlp.get_pipe(q)(p)
        p=N.set_tags(p,T)
        for arm in("predicted","gold lemma","gold reading","gold both"):
            x=p.copy(); x.user_data.update(p.user_data)
            if "lemma" in arm or "both" in arm:
                for a,b in zip(x,g): a.lemma_=b.lemma_
            if "reading" in arm or "both" in arm:
                P=x.user_data["sa_probs"].copy()
                for a,b in zip(x,g):
                    l=TD.label(b); j=ix.get(l)
                    if j is None: miss+=1; continue
                    P[a.i]=1e-9; P[a.i,j]=1; q,*f=l.split("|"); a.pos_=q; a.set_morph("|".join(v for v in f if v))
                x.user_data["sa_probs"]=P
            x=ps(x)
            for a,b in zip(x,g): h=a.head.i==b.head.i; c[arm,"n"]+=1; c[arm,"u"]+=h; c[arm,"l"]+=h and a.dep_==b.dep_
for arm in("predicted","gold lemma","gold reading","gold both"): print(arm,*[round(100*c[arm,x]/c[arm,"n"],2) for x in"ul"],"unmapped",miss)
