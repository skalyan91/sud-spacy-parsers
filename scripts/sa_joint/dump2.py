"""cache: per sentence top-K readings + logp, gold reading, gold heads/labels, base combined scores (3 seeds; dev/test)"""
import sys,pickle,json,numpy as np,collections
sys.path.insert(0,"scripts"); S=sys.argv[1]; K=10
import seg_code,spacy
import train_arcfactored as tr, train_morph_pair as tm, sud_morph_pair as mp
meta=json.load(open(sys.argv[2]+"_s0/meta.json")); nlp=spacy.load(meta["src"]); cfg=tr.LANGS["sa"]
mo=nlp.get_pipe("morphologizer"); L=list(mo.labels); ups=meta["upstream"]; print("labels",len(L),flush=True)
def parse(l):
    d=dict(x.split("=",1) for x in l.split("|") if "=" in x); return d
LD=[parse(l) for l in L]
def vals(d): return tuple([d.get("POS","")]+[d.get(f,"") for f in mp.FEATS[1:]])
LV=[vals(d) for d in LD]
Ps=[]
for s in(0,1,2):
    P=tm.load_parser(nlp,f"{sys.argv[2]}_s{s}"); P.morph_pair=mp.MorphPair.from_disk(f"{sys.argv[4]}{s}_tuned.npz"); Ps.append(P)
    P._confidence=(lambda P:lambda Sx,combined,*a:(setattr(P,"_c",combined.astype("float32")),[None]*Sx.shape[1])[1])(P)
for sp in("dev","test"):
    gold=tr.explode_sentences(tr.load("sa",sp,nlp)); out=[]; c=collections.Counter()
    o2=[[0,0] for _ in range(6)]; orc=[[0,0] for _ in range(3)]; orc5=[[0,0] for _ in range(3)]
    for g in gold:
        d=tr.input_doc(nlp,g,cfg["tokeniser_inputs"])
        for x in ups[:ups.index("morphologizer")]: nlp.get_pipe(x)(d)
        comp=[t.morph.get("Compound")!=[] for t in d]
        sc=mo.model.predict([d])[0].astype("float64")
        if abs(sc.sum(1)-1).max()>1e-3: sc=np.exp(sc-sc.max(1,keepdims=True)); sc/=sc.sum(1,keepdims=True)
        for x in ups[ups.index("morphologizer"):]: nlp.get_pipe(x)(d)
        idx=np.argsort(-sc,1)[:,:K]; lpv=np.log(np.take_along_axis(sc,idx,1)+1e-12)
        gv=[tuple(r) for r in mp.token_values(g)]; pv=[tuple(r) for r in mp.token_values(d)]
        gfull=[dict(t.morph.to_dict(),POS=t.pos_) for t in g]
        for i in range(len(g)):
            c["n"]+=1; c["top1=doc"]+=LV[idx[i,0]]==pv[i]
            ks=[LV[j] for j in idx[i]]; 
            for k in(1,2,3,5,10): c[f"val@{k}"]+=gv[i] in ks[:k]
            c["full@1"]+=LD[idx[i,0]]==gfull[i]; c["nll"]+=-np.log(sum(sc[i,j] for j in range(len(L)) if LD[j]==gfull[i])+1e-12); c["p1"]+=sc[i,idx[i,0]]
        hl=[(0 if t.head.i==t.i else t.head.i+1,t.dep_) for t in g]
        r=dict(words=[t.text for t in g],idx=idx,lp=lpv,gv=gv,pv=pv,gfull=gfull,hl=hl)
        if sp!="train":
            r["base"]=[];r["mpscale"]=[P.morph_pair.scale for P in Ps]
            gd=d.copy()
            for a,v,t in zip(gd,gv,g): a.pos_=t.pos_; a.set_morph(str(t.morph)) if str(t.morph) else None
            g5=d.copy()
            for i,(a,v,t) in enumerate(zip(g5,gv,g)):
                if v in [LV[j] for j in idx[i][:5]]: a.pos_=t.pos_; a.set_morph(str(t.morph)) if str(t.morph) else None
            for k,P in enumerate(Ps):
                sc_=P.morph_pair.scale; P.morph_pair.scale=0; h0,l0,_=P._decode(P.encoder.predict([d])[0],d); r["base"].append(P._c); P.morph_pair.scale=sc_
                res=[(h0,l0,o2[k])]
                h,l,_=P._decode(P.encoder.predict([d])[0],d); res.append((h,l,o2[k+3]))
                h,l,_=P._decode(P.encoder.predict([gd])[0],gd); res.append((h,l,orc[k]))
                h,l,_=P._decode(P.encoder.predict([g5])[0],g5); res.append((h,l,orc5[k]))
                for h,l,acc in res:
                    for i,(gh,gl) in enumerate(hl):
                        if h[i]==gh: acc[0]+=1; acc[1]+=l[i]==gl
        out.append(r)
    n=c.pop("n"); print(sp,n,{k:round(v/n,4) for k,v in c.items()},flush=True)
    for nm,x in(("base/mp",o2),("gold morph",orc),("gold if in top5",orc5)): print("  ",nm,[f"{100*a/n:.2f}/{100*b/n:.2f}" for a,b in x],flush=True)
    pickle.dump(dict(sents=out,L=L,LV=LV,labels=Ps[0].meta["labels"]),open(f"{S}/joint/{sys.argv[3]}{sp}.pkl","wb"))
