# ceilings: candidate coverage under different candidate rules, and lexical evidence for POS
import sys,pickle,numpy as np; sys.path.insert(0,"scripts"); from collections import Counter,defaultdict
import seg_code,spacy,train_arcfactored as tr,sud_morph_pair as mp; from spacy.tokens import DocBin
import sud_analyser_embed as sa
J=sys.argv[1]; nlp=spacy.load("training_sa_mp2_sub_s1/model-best"); mo=nlp.get_pipe("morphologizer"); LV=[(lambda d:tuple([d.get("POS","")]+[d.get(f,"") for f in mp.FEATS[1:]]))(dict(x.split("=",1) for x in l.split("|") if "=" in x)) for l in mo.labels]
gold=tr.explode_sentences(tr.load("sa","dev",nlp)); out=[]
for g in gold:
    d=tr.input_doc(nlp,g,["NORM","Compound"])
    for x in("tok2vec","tagger","morphologizer"): nlp.get_pipe(x)(d)
    s=mo.model.predict([d])[0].astype("f8"); s=np.exp(s-s.max(1,keepdims=True)); s/=s.sum(1,keepdims=True); nlp.get_pipe("lemmatizer")(d)
    idx=np.argsort(-s,1)[:,:40]; out.append(dict(words=[t.text for t in g],norm=[t.norm_ for t in d],lem=[t.lemma_ for t in d],glem=[t.lemma_ for t in g],gv=[tuple(v) for v in mp.token_values(g)],idx=idx,p=np.take_along_axis(s,idx,1)))
pickle.dump(dict(s=out,LV=LV),open(J+"/lex_dev.pkl","wb"))
dev={" ".join(t.text for t in g) for sp in("dev","test") for g in tr.explode_sentences(tr.load("sa",sp,nlp))}
Fm=defaultdict(Counter);Lm=defaultdict(Counter); n=sk=0
for d in DocBin().from_disk("corpus_sa_multitask_rl2/train.spacy").get_docs(nlp.vocab):
    ss=list(d.sents) if d.has_annotation("SENT_START") else [d]
    for s in ss:
        if " ".join(t.text for t in s) in dev: sk+=len(s); continue
        for t,v in zip(s,mp.token_values(s)): n+=1; Fm[t.norm_][tuple(v)]+=1; Lm[t.lemma_][t.pos_]+=1
print("lexicon tokens",n,"skipped as dev/test sentences",sk,"norm==lower(text) in corpus?",len(Fm))
pickle.dump((dict(Fm),dict(Lm)),open(J+"/lexicon.pkl","wb"))
C=Counter();sz=Counter(); bv={f:sa.DEFAULT_VALUES[f] for f in sa.DEFAULT_VALUES}; CI=mp.FEATS.index
for o in out:
    for i,g in enumerate(o["gv"]):
        r=[LV[j] for j in o["idx"][i]]; p=o["p"][i]; C["n"]+=1
        def cand(K,th): return [v for k,(v,q) in enumerate(zip(r,p)) if k==0 or (k<K and q>=th)]
        base=cand(6,.01)
        an=sa.analyse(o["norm"][i],bv,list(bv)); 
        ok=lambda v:bool(an) and all(not v[CI(f)] and False or (bv[f].index(v[CI(f)]) in an.get(f,[]) if v[CI(f)] in bv[f] else False) for f in("Case","Number","Gender") if f in an)
        att=[v for v in Fm.get(o["norm"][i],{}) ]
        S={"p>=.01,6":base,"p>=.003,10":cand(10,.003),"p>=.001,10":cand(10,.001),"p>=.0003,20":cand(20,.0003),"base+vidyut in top40, max 6 more":base+[v for v in r if v not in base and ok(v)][:6],"base+attested for form":base+[v for v in att if v not in base]}
        for k,c in S.items(): C[k]+=g in c; sz[k]+=len(set(c))
        C["analyser silent"]+=not an
for k in sz: print(f"{k:36s} coverage {100*C[k]/C['n']:.2f}  mean candidates {sz[k]/C['n']:.2f}")
print("silent",C["analyser silent"]/C["n"])
def prior(tab,key,val,a=2.):
    c=tab.get(key); 
    return c
P=Counter()
for c in Lm.values(): P.update(c)
T=sum(P.values()); LP={k:v/T for k,v in P.items()}; 
FP=Counter(); 
def run(lf,ll,a=3.):
    ok=pos=n=an=0
    for o in out:
        for i,g in enumerate(o["gv"]):
            sc=np.log(o["p"][i][:10]+1e-12).copy(); sc[o["p"][i][:10]<.003]-=50*(np.arange(10)>0)[o["p"][i][:10]<.003] if False else 0
            c=Lm.get(o["lem"][i]); f=Fm.get(o["norm"][i]); 
            if ll and c: t=sum(c.values()); sc+=ll*np.array([np.log((c[LV[j][0]]+a*LP.get(LV[j][0],1e-6))/(t+a)/max(LP.get(LV[j][0],1e-6),1e-6)) for j in o["idx"][i][:10]])
            if lf and f: t=sum(f.values()); pm=o["p"][i][:10]; sc+=lf*np.array([np.log((f[LV[j]]+a*q)/(t+a)/(q+1e-9)) for j,q in zip(o["idx"][i][:10],pm)])
            v=LV[o["idx"][i][sc.argmax()]]; n+=1; ok+=v==g; pos+=v[0]==g[0]; an+={v[0],g[0]}=={"ADJ","NOUN"}
    return f"read {100*ok/n:.2f} POS {100*pos/n:.2f} ADJ/NOUN errs {an}"
for lf,ll in((0,0),(0,.1),(0,.25),(0,.5),(0,1),(.1,0),(.25,0),(.5,0),(.75,0),(.25,.25),(.5,.25)): print("form",lf,"lemma",ll,run(lf,ll))
