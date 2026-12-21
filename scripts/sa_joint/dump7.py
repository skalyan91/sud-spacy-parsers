"""dump7.py SEED OUT.pkl [ARM [VALENCY]] : ARM names training_sa_{ARM}_nojoint_s{SEED}_graft (default rl4t); VALENCY as eval7; dev single sentences, retrained parser + new tagger (eval6 setup, penalty 1); per sentence gold and the
parse with predicted readings ("p") and with gold readings given ("g")"""
import sys,json,pickle; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,train_arcfactored as tr,newtag as N,tagdata as TD; from spacy.tokens import DocBin
s=sys.argv[1]; J="/private/tmp/claude-501/s/011787564432/scratchpad/joint"; arm=sys.argv[3] if len(sys.argv)>3 else "rl4t"; nlp=spacy.load(f"training_sa_{arm}_nojoint_s{s}_graft"); ps=nlp.get_pipe("parser"); T=N.Tagger(f"{J}/t_big_s0.pt")
ps.joint=N.JointReading.from_disk(f"models/sa_joint/rl4tev_s{s}.npz"); N.install(nlp,T); ps.meta["root_penalty"]=1.0; ps.meta["valency"]={"penalty":None,"rounds":5,"choose":"tree"} if len(sys.argv)>4 and sys.argv[4]=="hard:tree" else None; ix={l:i for i,l in enumerate(T.labs)}
path=tr.corpus_path("sa","dev"); M=json.load(open(path.replace(".spacy",".marks.json"))); out=[]
hl=lambda d:[(0 if t.head.i==t.i else t.head.i+1,t.dep_) for t in d]
for k,d in enumerate(DocBin().from_disk(path).get_docs(nlp.vocab)):
    for sn in d.sents:
        g=sn.as_doc(); p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=M[k][sn.start:sn.end]; p.user_data["cpd"]=["Compound=Yes" in str(t.morph) for t in g]
        for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: p=nlp.get_pipe(q)(p)
        p=N.set_tags(p,T); tag1=[TD.label(t) for t in p]; o=dict(doc=k,words=[t.text for t in g],norm=[t.norm_ for t in g],lem=[t.lemma_ for t in g],gl=[TD.label(t) for t in g],hl=hl(g),tag1=tag1)
        x=p.copy(); x.user_data.update(p.user_data); x=ps(x); o["p"]=hl(x); o["pr"]=[TD.mapped(TD.label(t),"") for t in x]
        x=p.copy(); x.user_data.update(p.user_data); P=x.user_data["sa_probs"].copy()
        for a,b in zip(x,g):
            j=ix.get(TD.label(b))
            if j is None: continue
            P[a.i]=1e-9; P[a.i,j]=1; q_,*f=TD.label(b).split("|"); a.pos_=q_; a.set_morph("|".join(v for v in f if v))
        x.user_data["sa_probs"]=P; x=ps(x); o["g"]=hl(x); out.append(o)
pickle.dump(out,open(sys.argv[2],"wb")); print(len(out))
