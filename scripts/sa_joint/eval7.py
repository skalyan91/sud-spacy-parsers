"""eval7.py SPLIT CAND_P VALENCIES PIPELINE+JOINT.npz@NET.pt ... : as eval6 at root penalty 1, over valency settings
VALENCIES comma-separated: off | hard | a number (soft penalty), each optionally :tree (keeper chosen by whole-tree score); CAND_P > 0 gives the tagger's candidate triples to agreement"""
import sys,json; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,train_arcfactored as tr,newtag as N,tagdata as TD; from collections import Counter; from spacy.tokens import DocBin
sp=sys.argv[1]; cp=float(sys.argv[2]); vals=sys.argv[3].split(","); path="corpus_sa_ufal_holdout_rl4_norm/sa_ufal_test.csl_mwt.spacy" if sp=="ufal" else tr.corpus_path("sa",sp); M=json.load(open(path.replace(".spacy",".marks.json"))); b=lambda l:l.split("@")[0]
for arm in sys.argv[4:]:
    mod,_,net=arm.partition("@"); mod,_,jn=mod.partition("+"); nlp=spacy.load(mod); ps=nlp.get_pipe("parser"); T=N.Tagger(net); T.cand_p=cp
    ps.joint=N.JointReading.from_disk(jn); assert ps.joint.labels==ps.meta["labels"] and list(ps.joint.readings)==[N.spell(l) for l in T.labs]; N.install(nlp,T); ps.meta["root_penalty"]=1.0
    D=list(DocBin().from_disk(path).get_docs(nlp.vocab)); I=[("single",d[s.start:s.end].as_doc(),M[k][s.start:s.end]) for k,d in enumerate(D) for s in d.sents]
    for nm,z in(("pairs",2),("runs of 5",5)):
        for _,g in tr.joined_chunks(D,0,(z,)):
            k,x,y=g.user_data["span"]; I.append((nm,g,M[k][x:y]))
    P=[]
    for nm,g,m in I:
        p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=m; p.user_data["cpd"]=["Compound=Yes" in str(t.morph) for t in g]
        for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: p=nlp.get_pipe(q)(p)
        P.append((nm,g,N.set_tags(p,T)))
    for v in vals:
        v0,_,ch=v.partition(":"); ps.meta["valency"]=None if v0=="off" else {"penalty":None if v0=="hard" else float(v0),"rounds":5,"choose":ch or "label"}; c=Counter()
        for nm,g,p in P:
            u=p.copy(); u.user_data.update(p.user_data); u=ps(u)
            for a,z in zip(u,g): h=a.head.i==z.head.i; c[nm,"n"]+=1; c[nm,"u"]+=h; c[nm,"l"]+=h and a.dep_==z.dep_
            if nm=="single":
                for t in u:
                    k=Counter(b(x.dep_) for x in t.children); c["dup"]+=k["subj"]>1 or k["comp:obj"]>1
        print(f"{arm.split('+')[0]} cand_p {cp} valency {v} | "+" | ".join(f"{nm} UAS {100*c[nm,'u']/c[nm,'n']:.2f} LAS {100*c[nm,'l']/c[nm,'n']:.2f}" for nm in("single","pairs","runs of 5"))+f" | heads with 2 subj/obj {c['dup']}",flush=True)
