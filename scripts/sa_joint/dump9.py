"""dump9.py SEED OUT.pkl [SPLIT [ARM]] : ARM names training_sa_{ARM}_nojoint_s{SEED}_graft (default rl4tk); the current best setup (competing heads + valency keeper by tree, root penalty 1, sentence-boundary charge 2)
on dev single sentences and runs of 5 (with marks, and with marks hidden); per item gold and parse, doc offsets, marks and P(sentence boundary)"""
import sys,json,pickle; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,train_arcfactored as tr,newtag as N,tagdata as TD,cbmodel; from spacy.tokens import DocBin
s=sys.argv[1]; sp=sys.argv[3] if len(sys.argv)>3 else "dev"; arm=sys.argv[4] if len(sys.argv)>4 else "rl4tk"; J="/private/tmp/claude-501/s/011787564432/scratchpad/joint"; net,RV=cbmodel.load(f"{J}/cb_s0.pt")
nlp=spacy.load(f"training_sa_{arm}_nojoint_s{s}_graft"); ps=nlp.get_pipe("parser"); T=N.Tagger(f"{J}/t_big_s0.pt"); ps.joint=N.JointReading.from_disk(f"models/sa_joint/rl4tev_s{s}.npz"); N.install(nlp,T)
ps.meta["root_penalty"]=1.0; ps.meta["valency"]={"penalty":None,"rounds":5,"choose":"tree"}; ps.meta["cb_alpha"]=2.0; ps.meta["cb_floor"]=0.0; ps.meta["cl_lambda"]=0.0
path=tr.corpus_path("sa",sp); M=json.load(open(path.replace(".spacy",".marks.json"))); D=list(DocBin().from_disk(path).get_docs(nlp.vocab))
I=[("single",k,s_.start,d[s_.start:s_.end].as_doc(),M[k][s_.start:s_.end]) for k,d in enumerate(D) for s_ in d.sents]
for _,g in tr.joined_chunks(D,0,(5,)):
    k,x,y=g.user_data["span"]; I.append(("runs",k,x,g,M[k][x:y])); I.append(("runs, no marks",k,x,g,[0]*len(g)))
hl=lambda d:[(0 if t.head.i==t.i else t.head.i+1,t.dep_) for t in d]; out=[]
for nm,k,x,g,m in I:
    p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=m; p.user_data["cpd"]=["Compound=Yes" in str(t.morph) for t in g]
    for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: p=nlp.get_pipe(q)(p)
    p=N.set_tags(p,T); cbp=[]
    if len(p)>1:
        pr_=cbmodel.predict(net,RV,[t.norm_ for t in p],[t.lemma_ for t in p],[TD.label(t) for t in p],p.user_data["cpd"],m); p.user_data["sa_cb"]=list(pr_[:,2]); p.user_data["sa_clb"]=list(pr_[:,1]); p.user_data["sa_cbp"]=[tuple(r) for r in pr_[:,1:]]; cbp=pr_[:,1:].astype("float16")
    u=p.copy(); u.user_data.update(p.user_data); u=ps(u)
    out.append(dict(kind=nm,doc=k,off=x,words=[t.text for t in g],lem=[t.lemma_ for t in g],gl=[TD.label(t) for t in g],hl=hl(g),p=hl(u),pr=[TD.mapped(TD.label(t),"") for t in u],
                    sstart=[t.is_sent_start for t in g],marks=list(m),cbp=cbp))
pickle.dump(out,open(sys.argv[2],"wb")); print(len(out))
