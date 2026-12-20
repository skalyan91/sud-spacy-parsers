"""train.pkl again, with readings from the fold tagger that never saw each sentence"""
import sys,pickle,json,numpy as np; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr,sud_morph_pair as mp
S=sys.argv[1]+"/joint"; D=pickle.load(open(f"{S}/train.pkl","rb")); L=list(D["L"]); LV=list(D["LV"]); ix={l:i for i,l in enumerate(L)}
nlp=spacy.load("training_sa_mp2_sub_s1/model-best"); docs=tr.load("sa","train",nlp); folds=json.load(open(f"{S}/folds.json")); I=("NORM","Compound"); K=10
sid=0; slots=[]
for i,d in enumerate(docs):
    for g in tr.explode_sentences([d]): slots.append((folds[i],g))
assert len(slots)==len(D["sents"])
for r,(_,g) in zip(D["sents"],slots):
    assert r["words"]==[t.text for t in g]; r["hl"]=[(0 if t.head.i==t.i else t.head.i+1,t.dep_) for t in g]
print("labels refreshed",flush=True)
if len(sys.argv)>2: sys.exit()
pass; c=np.zeros(5); n=0
def vals(l): d=dict(x.split("=",1) for x in l.split("|") if "=" in x); return tuple([d.get("POS","")]+[d.get(f,"") for f in mp.FEATS[1:]])
for f in range(5):
    m=spacy.load(f"{S}/jk{f}/model-best"); mo=m.get_pipe("morphologizer"); mp_=[]
    for l in mo.labels:
        if l not in ix: ix[l]=len(L); L.append(l); LV.append(vals(l))
        mp_.append(ix[l])
    mp_=np.array(mp_)
    for r,(ff,g) in zip(D["sents"],slots):
        if ff!=f: continue
        assert r["words"]==[t.text for t in g]
        d=tr.input_doc(m,g,I)
        for x in("tok2vec","tagger"): m.get_pipe(x)(d)
        sc=mo.model.predict([d])[0].astype("float64")
        if abs(sc.sum(1)-1).max()>1e-3: sc=np.exp(sc-sc.max(1,keepdims=True)); sc/=sc.sum(1,keepdims=True)
        o=np.argsort(-sc,1)[:,:K]; r["lp"]=np.log(np.take_along_axis(sc,o,1)+1e-12); r["idx"]=mp_[o]
        for i in range(len(g)):
            v=[LV[j]==r["gv"][i] for j in r["idx"][i]]; n+=1; c+=[v[0],any(v[:3]),any(v[:5]),any(v),np.exp(r["lp"][i,0])]
print("train readings, jackknifed: @1 @3 @5 @10 mean-p1",(c/n).round(4)); D["L"],D["LV"]=L,LV; pickle.dump(D,open(f"{S}/jktrain.pkl","wb"))
