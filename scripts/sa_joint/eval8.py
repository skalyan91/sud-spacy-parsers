"""eval8.py SPLIT CB.pt ALPHAS [--cl TABLE.npy LAMBDAS] PIPELINE+JOINT.npz@NET.pt ... : as eval7 (valency keeper by tree, root penalty 1), with the
classifier's sentence-boundary probabilities charged to every arc that crosses them, at each WEIGHT[:FLOOR] in ALPHAS (probabilities below FLOOR are not charged)"""
import sys,json; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,train_arcfactored as tr,newtag as N,tagdata as TD,cbmodel; from collections import Counter; from spacy.tokens import DocBin
import numpy as np
cl=None
if "--cl" in sys.argv:
    i=sys.argv.index("--cl"); cl=(np.load(sys.argv[i+1]),[float(x) for x in sys.argv[i+2].split(",")]); del sys.argv[i:i+3]
sp,cb=sys.argv[1],sys.argv[2]; al=[tuple(float(y) for y in (x+":0").split(":")[:2]) for x in sys.argv[3].split(",")]; net,RV=cbmodel.load(cb)
path="corpus_sa_ufal_holdout_rl4_norm/sa_ufal_test.csl_mwt.spacy" if sp=="ufal" else tr.corpus_path("sa",sp); M=json.load(open(path.replace(".spacy",".marks.json")))
for arm in sys.argv[4:]:
    mod,_,netp=arm.partition("@"); mod,_,jn=mod.partition("+"); nlp=spacy.load(mod); ps=nlp.get_pipe("parser"); T=N.Tagger(netp)
    ps.joint=N.JointReading.from_disk(jn); N.install(nlp,T); ps.meta["root_penalty"]=1.0; ps.meta["valency"]={"penalty":None,"rounds":5,"choose":"tree"}
    D=list(DocBin().from_disk(path).get_docs(nlp.vocab)); I=[("single",d[s.start:s.end].as_doc(),M[k][s.start:s.end]) for k,d in enumerate(D) for s in d.sents]
    for _,g in tr.joined_chunks(D,0,(5,)):
        k,x,y=g.user_data["span"]; I.append(("runs of 5",g,M[k][x:y])); I.append(("runs, no marks",g,[0]*len(g)))
    P=[]
    for nm,g,m in I:
        p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=m; p.user_data["cpd"]=["Compound=Yes" in str(t.morph) for t in g]
        for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: p=nlp.get_pipe(q)(p)
        p=N.set_tags(p,T)
        if len(p)>1:
            pr_=cbmodel.predict(net,RV,[t.norm_ for t in p],[t.lemma_ for t in p],[TD.label(t) for t in p],p.user_data["cpd"],m); p.user_data["sa_cb"]=list(pr_[:,2]); p.user_data["sa_clb"]=list(pr_[:,1]); p.user_data["sa_cbp"]=[tuple(r) for r in pr_[:,1:]]
        P.append((nm,g,p))
    if cl is not None: ps.cl_table=cl[0]
    for a,lam in [(a,l) for a in al for l in (cl[1] if cl else [0.0])]:
        ps.meta["cb_alpha"],ps.meta["cb_floor"]=a; ps.meta["cl_lambda"]=lam; c=Counter()
        for nm,g,p in P:
            u=p.copy(); u.user_data.update(p.user_data); u=ps(u)
            for x,z in zip(u,g): h=x.head.i==z.head.i; c[nm,"n"]+=1; c[nm,"u"]+=h; c[nm,"l"]+=h and x.dep_==z.dep_
            gr=sum(t.head.i==t.i for t in g); pr=sum(t.head.i==t.i for t in u); c[nm,"roots right"]+=gr==pr; c[nm,"items"]+=1
        print(f"{mod} alpha {a[0]} floor {a[1]} cl {lam} | "+" | ".join(f"{nm} UAS {100*c[nm,'u']/c[nm,'n']:.2f} LAS {100*c[nm,'l']/c[nm,'n']:.2f} root count right {100*c[nm,'roots right']/c[nm,'items']:.1f}" for nm in("single","runs of 5","runs, no marks")),flush=True)
