"""refresh.py WORKDIR: jktrain.pkl with the CURRENT labels -> jk4.pkl; the same plus joined sentences for half the docs -> jk4j.pkl"""
import sys,pickle,numpy as np; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr
S=sys.argv[1]+"/joint"; D=pickle.load(open(f"{S}/jktrain.pkl","rb")); nlp=spacy.blank("xx"); docs=tr.load("sa","train",nlp); k=0; by=[]
hl=lambda g:[(0 if t.head.i==t.i else t.head.i+1,t.dep_) for t in g]
for d in docs:
    by.append([])
    for g in tr.explode_sentences([d]):
        r=D["sents"][k]; k+=1; assert r["words"]==[t.text for t in g]; r["hl"]=hl(g); by[-1].append(r)
assert k==len(D["sents"]); pickle.dump(D,open(f"{S}/jk4.pkl","wb")); half=np.random.default_rng(0).random(len(docs))<.5; new=[]; pos={}
for i,g in tr.joined_chunks(docs,0):
    p=pos.get(i,0); w=[t.text for t in g]; rs=[]; n=0
    while n<len(w): r=by[i][p]; rs.append(r); n+=len(r["words"]); p+=1
    pos[i]=p; assert w==[x for r in rs for x in r["words"]]
    if half[i]: new.append(dict(words=w,idx=np.concatenate([r["idx"] for r in rs]),lp=np.concatenate([r["lp"] for r in rs]),gv=[v for r in rs for v in r["gv"]],hl=hl(g)))
D["sents"]=D["sents"]+new; pickle.dump(D,open(f"{S}/jk4j.pkl","wb")); print(k,"single",len(new),"joined")
