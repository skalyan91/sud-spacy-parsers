"""eval6.py SPLIT PENALTIES PIPELINE[+JOINT.npz][@NET.pt] ...  UAS/LAS/readings on single sentences, pairs, runs of 5, and runs of 5 without marks;
with @NET the tagger.py net supplies readings and lemmas; +JOINT attaches a joint reading model whose
readings are those of NET, which seal_sa_arcfactored.py rightly refuses to seal beside the old morphologizer. SPLIT dev|test|ufal"""
import sys,json; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,train_arcfactored as tr,newtag as N,tagdata as TD; from collections import Counter; from spacy.tokens import DocBin
sp=sys.argv[1]; pens=[float(x) for x in sys.argv[2].split(",")]; path="corpus_sa_ufal_holdout_rl4_norm/sa_ufal_test.csl_mwt.spacy" if sp=="ufal" else tr.corpus_path("sa",sp); M=json.load(open(path.replace(".spacy",".marks.json"))); Ts={}
for arm in sys.argv[3:]:
    mod,_,net=arm.partition("@"); mod,_,jn=mod.partition("+"); nlp=spacy.load(mod); ps=nlp.get_pipe("parser"); T=Ts.setdefault(net,N.Tagger(net.split(","))) if net else None
    if jn:
        ps.joint=N.JointReading.from_disk(jn); assert T and ps.joint.labels==ps.meta["labels"] and list(ps.joint.readings)==[N.spell(l) for l in T.labs],"label order"
    if T: N.install(nlp,T)
    D=list(DocBin().from_disk(path).get_docs(nlp.vocab)); I=[("single",d[s.start:s.end].as_doc(),M[k][s.start:s.end]) for k,d in enumerate(D) for s in d.sents]
    for nm,z in(("pairs",2),("runs of 5",5)):
        for _,g in tr.joined_chunks(D,0,(z,)):
            k,x,y=g.user_data["span"]; I.append((nm,g,M[k][x:y])); 
            if z==5: I.append(("runs, no marks",g,[0]*len(g)))
    R={p:Counter() for p in pens}
    for nm,g,m in I:
        p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=m; p.user_data["cpd"]=["Compound=Yes" in str(t.morph) for t in g]
        for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: p=nlp.get_pipe(q)(p)
        if T: p=N.set_tags(p,T)
        for pen in pens:
            ps.meta["root_penalty"]=pen; u=p.copy(); u.user_data.update(p.user_data); u=ps(u); c=R[pen]
            for a,b in zip(u,g): z=a.head.i==b.head.i; c[nm,"n"]+=1; c[nm,"u"]+=z; c[nm,"l"]+=z and a.dep_==b.dep_; c[nm,"r"]+=TD.mapped(TD.label(a),"")==TD.label(b)
    for pen,c in R.items(): print(f"{arm} pen {pen} | "+" | ".join(f"{nm} UAS {100*c[nm,'u']/c[nm,'n']:.2f} LAS {100*c[nm,'l']/c[nm,'n']:.2f} read {100*c[nm,'r']/c[nm,'n']:.1f}" for nm in("single","pairs","runs of 5","runs, no marks") if c[nm,"n"]),flush=True)
