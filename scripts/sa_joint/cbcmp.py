"""cbcmp.py SEED CB.pt : on the same dev items, clause and sentence boundaries implied by the parser's tree (competing heads + valency)
against the classifier's. Items: single sentences, runs of 5 with marks, runs of 5 without"""
import sys,json,numpy as np; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,train_arcfactored as tr,newtag as N,tagdata as TD,clauses as CL,cbmodel; from spacy.tokens import DocBin
s,cb=sys.argv[1],sys.argv[2]; J="/private/tmp/claude-501/s/011787564432/scratchpad/joint"; net,RV=cbmodel.load(cb)
nlp=spacy.load(f"training_sa_rl4tk_nojoint_s{s}_graft"); ps=nlp.get_pipe("parser"); T=N.Tagger(f"{J}/t_big_s0.pt"); ps.joint=N.JointReading.from_disk(f"models/sa_joint/rl4tev_s{s}.npz"); N.install(nlp,T)
ps.meta["root_penalty"]=1.0; ps.meta["valency"]={"penalty":None,"rounds":5,"choose":"tree"}
path=tr.corpus_path("sa","dev"); M=json.load(open(path.replace(".spacy",".marks.json"))); D=list(DocBin().from_disk(path).get_docs(nlp.vocab))
I=[("single",d[x.start:x.end].as_doc(),M[k][x.start:x.end]) for k,d in enumerate(D) for x in d.sents]
for _,g in tr.joined_chunks(D,0,(5,)):
    k,x,y=g.user_data["span"]; I.append(("runs of 5",g,M[k][x:y])); I.append(("runs, no marks",g,[0]*len(g)))
def gaps(heads,labels,reads,lems):
    """0 none / 1 clause / 2 sentence (different root tree) per gap"""
    c=CL.clause_of(heads,labels,reads,lems); top=[]
    for i in range(len(heads)):
        j,k=i,0
        while heads[j] and k<len(heads): j=heads[j]-1; k+=1
        top.append(j)
    return [2 if top[i]!=top[i+1] else int(c[i]!=c[i+1]) for i in range(len(heads)-1)]
C={}
for nm,g,m in I:
    p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=m; p.user_data["cpd"]=["Compound=Yes" in str(t.morph) for t in g]
    for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: p=nlp.get_pipe(q)(p)
    p=N.set_tags(p,T); read=[TD.label(t) for t in p]; lem=[t.lemma_ for t in p]
    cls=cbmodel.predict(net,RV,[t.norm_ for t in p],lem,read,p.user_data["cpd"],m).argmax(-1) if len(p)>1 else []
    u=p.copy(); u.user_data.update(p.user_data); u=ps(u)
    hl=lambda d:([0 if t.head.i==t.i else t.head.i+1 for t in d],[t.dep_ for t in d])
    gh,gl=hl(g); G=gaps(gh,gl,[TD.label(t) for t in g],[t.lemma_ for t in g]); ph,pl=hl(u); P=gaps(ph,pl,[TD.label(t) for t in u],lem)
    for who,Q in(("parser",P),("classifier",cls)):
        c=C.setdefault((nm,who),np.zeros((3,3)))
        for a,b in zip(G,Q): c[a,b]+=1
def f(c,ks):
    tp=sum(c[k,k] for k in ks); pp=sum(c[:,k].sum() for k in ks); gp=sum(c[k].sum() for k in ks); P,R=tp/max(pp,1),tp/max(gp,1); return f"P {100*P:.1f} R {100*R:.1f} F {200*P*R/max(P+R,1e-9):.1f}"
for (nm,who),c in C.items(): print(f"{nm:15s} {who:10s} clause {f(c,[1])} | sentence {f(c,[2]) if c[2].sum() else '-'}",flush=True)
