"""foldtag.py JOINTDIR NET.pt OUT : tag train with the fold net that never saw each sentence, dev/test/UFAL with NET.
OUT.tags.pkl: {split: [[(pos, feats, lemma)]]} per sentence in corpus order, for train_arcfactored.py --tags.
OUT.pkl / OUTj.pkl: training items of the joint reading model (fit.py), without and with joined sentences."""
import sys,pickle,json,numpy as np; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,newtag as N,tagger as G,train_arcfactored as tr,sud_morph_pair as mp
from sud_joint_reading import reading_values
J,net,out=sys.argv[1:4]; D=pickle.load(open(f"{J}/tag.pkl","rb")); folds=json.load(open(f"{J}/folds_tag.json")); K=10; full=N.Tagger(net.split(",")); L=list(full.labs); ix={l:i for i,l in enumerate(L)}
def rv(l): p,*f=l.split("|"); return reading_values("|".join(["POS="+p]+[x for x in f if x]))
tags={}; rec=[]
def one(T,s,m=None):
    p,q=T.probs(s["form"],s["norm"],s["cpd"],s["marks"]); T.c.clear(); t=[]
    for w,i,j in zip(s["norm"],p.argmax(1),q.argmax(1)): a,*f=T.labs[i].split("|"); t.append((a,"|".join(x for x in f if x),G.apply_script(w,T.scr[j]) or w))
    return t,p
for sp in("dev","test","ufal"): tags[sp]=[one(full,s)[0] for s in D[sp]]
tags["train"]=[None]*len(D["train"]); rec=[None]*len(D["train"]); c=np.zeros(5); n=0
for f in range(5):
    T=N.Tagger(f"{J}/tf{f}.pt"); m=[]
    for l in T.labs:
        if l not in ix: ix[l]=len(L); L.append(l)
        m.append(ix[l])
    m=np.array(m)
    for k,s in enumerate(D["train"]):
        if folds[s["doc"]]!=f: continue
        t,p=one(T,s); tags["train"][k]=t; o=np.argsort(-p,1)[:,:K]; rec[k]=dict(words=s["form"],idx=m[o],lp=np.log(np.take_along_axis(p,o,1)+1e-12)); g=s["lab"]
        for i in range(len(g)): v=[L[j]==g[i] for j in rec[k]["idx"][i]]; n+=1; c+=[v[0],any(v[:3]),any(v[:6]),any(v),np.exp(rec[k]["lp"][i,0])]
print("train, held-out tagging: right @1 @3 @6 @10, mean p1",(c/n).round(4)); pickle.dump(tags,open(out+".tags.pkl","wb"))
nlp=spacy.blank("xx"); docs=tr.load("sa","train",nlp); k=0; by=[]; hl=lambda g:[(0 if t.head.i==t.i else t.head.i+1,t.dep_) for t in g]
for d in docs:
    by.append([])
    for g in tr.explode_sentences([d]): r=rec[k]; s=D["train"][k]; k+=1; assert r["words"]==[t.text for t in g]; r["hl"]=hl(g); r["gv"]=[rv(x) for x in s["lab"]]; by[-1].append(r)
O=dict(sents=rec,L=L,LV=[rv(l) for l in L]); pickle.dump(O,open(out+".pkl","wb")); half=np.random.default_rng(0).random(len(docs))<.5; pos={}; new=[]
for i,g in tr.joined_chunks(docs,0):
    p=pos.get(i,0); w=[t.text for t in g]; rs=[]; a=0
    while a<len(w): r=by[i][p]; rs.append(r); a+=len(r["words"]); p+=1
    pos[i]=p
    if half[i]: new.append(dict(words=w,idx=np.concatenate([r["idx"] for r in rs]),lp=np.concatenate([r["lp"] for r in rs]),gv=[v for r in rs for v in r["gv"]],hl=hl(g)))
O["sents"]=rec+new; pickle.dump(O,open(out+"j.pkl","wb")); print(len(rec),"single",len(new),"joined")
