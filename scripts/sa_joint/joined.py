import sys; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr; from spacy.tokens import Doc
for m in sys.argv[1:]:
    nlp=spacy.load(m); G=tr.explode_sentences(tr.load("sa","dev",nlp)); out=[]
    for k in(1,2):
        n=l=0
        for i in range(0,len(G)-k+1,k):
            gs=G[i:i+k]; ds=[tr.input_doc(nlp,g,["NORM","Compound"]) for g in gs]; d=Doc(nlp.vocab,words=[t.text for q in ds for t in q])
            for t,u in zip(d,[t for q in ds for t in q]):
                t.norm_=u.norm_
                if u.morph.get("Compound"): t.set_morph("Compound=Yes")
            for _,q in nlp.pipeline: d=q(d)
            o=0
            for g in gs:
                for t in g: n+=1; l+=d[o+t.i].head.i-o==t.head.i and d[o+t.i].dep_==t.dep_
                o+=len(g)
        out.append(100*l/n)
    print(m,"single %.2f pairs %.2f diff %.2f"%(*out,out[1]-out[0]),flush=True)
