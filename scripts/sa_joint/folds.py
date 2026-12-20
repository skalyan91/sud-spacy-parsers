import sys,collections; sys.path.insert(0,"scripts"); import seg_code,spacy
from spacy.tokens import DocBin
S=sys.argv[1]+"/joint"; nlp=spacy.blank("xx"); R=lambda p:list(DocBin().from_disk(p).get_docs(nlp.vocab))
a=R("corpus_sa_multitask_rl2/train.spacy"); b=R("corpus_sa_mwt_rl2_norm_new/train.csl_mwt.spacy"); N=5
k=lambda d:" ".join(t.text for t in d); fold={k(d):i%N for i,d in enumerate(b)}
def grams(d,g=5): w=[t.text for t in d]; return {tuple(w[i:i+g]) for i in range(len(w)-g+1)}
dcs=[d for d in a if not d.has_annotation("DEP")]; G=[grams(d) for d in dcs]
print("dup train docs",len(b)-len(fold))
gd=[set() for _ in range(N)]
for d in b:
    for s in d.sents: gd[fold[k(d)]]|=grams(s)
hit=[[i for i,g in enumerate(G) if g&gd[f]] for f in range(N)]
tot=sum(map(len,dcs)); print("dcs docs sharing a 5-gram with each fold",[len(h) for h in hit],"tokens%",[round(100*sum(len(dcs[i]) for i in h)/tot,1) for h in hit])
al=set().union(*G); print("share of fold 5-grams found in dcs",[round(len(g&al)/len(g),3) for g in gd])
for f in range(N):
    h=set(hit[f]); di=iter(range(len(dcs))); db=DocBin(store_user_data=True); n=0
    j=0
    for d in a:
        if d.has_annotation("DEP"):
            if fold[k(d)]==f: continue
        else:
            j+=1
            if j-1 in h: continue
        db.add(d); n+=len(d)
    db.to_disk(f"{S}/fold{f}.spacy"); print(f,n)
import json; json.dump([fold[k(d)] for d in b],open(f"{S}/folds.json","w"))
