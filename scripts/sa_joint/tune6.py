"""tune6.py PIPELINE+JOINT.npz@NET.pt : dev LAS (single, pairs) over unary x scale of the joint reading model, root penalty 1"""
import sys,json; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,train_arcfactored as tr,newtag as N,tagdata as TD; from collections import Counter; from spacy.tokens import DocBin
mod,_,net=sys.argv[1].partition("@"); mod,_,jn=mod.partition("+"); nlp=spacy.load(mod); ps=nlp.get_pipe("parser"); T=N.Tagger(net); ps.joint=N.JointReading.from_disk(jn); assert ps.joint.labels==ps.meta["labels"] and list(ps.joint.readings)==[N.spell(l) for l in T.labs]; N.install(nlp,T); ps.meta["root_penalty"]=1.0
path=tr.corpus_path("sa","dev"); M=json.load(open(path.replace(".spacy",".marks.json"))); D=list(DocBin().from_disk(path).get_docs(nlp.vocab)); I=[("s",d[s.start:s.end].as_doc(),M[k][s.start:s.end]) for k,d in enumerate(D) for s in d.sents]
for _,g in tr.joined_chunks(D,0,(2,)): k,x,y=g.user_data["span"]; I.append(("p",g,M[k][x:y]))
P=[]
for nm,g,m in I:
    p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=m; p.user_data["cpd"]=["Compound=Yes" in str(t.morph) for t in g]
    for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: p=nlp.get_pipe(q)(p)
    P.append((nm,g,N.set_tags(p,T)))
for u in(.3,.5,.75,1.0):
    for b in(.4,.6,.8):
        ps.joint.unary,ps.joint.scale=u,b; c=Counter()
        for nm,g,p in P:
            x=p.copy(); x.user_data.update(p.user_data); x=ps(x)
            for a,z in zip(x,g): h=a.head.i==z.head.i; c[nm,"n"]+=1; c[nm,"l"]+=h and a.dep_==z.dep_; c[nm,"r"]+=TD.mapped(TD.label(a),"")==TD.label(z)
        print(u,b,*[round(100*c[k,x]/c[k,"n"],2) for k in"sp" for x in"lr"],flush=True)
