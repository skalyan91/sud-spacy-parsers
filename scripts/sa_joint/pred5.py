"""pred5.py J OUTDIR: dev predictions of the joined-sentence parser ("jo") beside the previous parser + sa_iti rule ("sc"), on the rl4 labels; and joined pairs"""
import sys,pickle; sys.path.insert(0,"scripts"); import seg_code,spacy,sa_iti,train_arcfactored as tr,sud_morph_pair as mp
J,OUT=sys.argv[1:3]; O=pickle.load(open(J+"/pred_dev.pkl","rb")); hd=lambda H:[0 if h==i else h+1 for i,h in enumerate(H)]; out=None; pairs=[]
for s in range(3):
    for k,m in(("sc",f"training_sa_joint_ev_s{s}_graft"),("jo",f"training_sa_rl4j_ev_s{s}_graft")):
        nlp=spacy.load(m); D=tr.load("sa","dev",nlp); G=tr.explode_sentences(D)
        if out is None: out=[dict(words=o["words"],gv=o["gv"],p0=o["p0"],cand=o["cand"],lem=[t.lemma_ for t in g],hl=list(zip(hd([t.head.i for t in g]),[t.dep_ for t in g])),sc=[],jo=[],rd=[],plem=[]) for g,o in zip(G,O)]
        def run(g):
            d=tr.input_doc(nlp,g,("NORM","Compound"))
            for _,p in nlp.pipeline: d=p(d)
            H,L=[t.head.i for t in d],[t.dep_ for t in d]
            if k=="sc": H,L,_=sa_iti.raise_iti([t.lemma_ for t in d],H,L)
            return d,hd(H),L
        for g,o in zip(G,out):
            assert o["words"]==[t.text for t in g]; d,H,L=run(g); o[k].append((H,L))
            if k=="jo": o["rd"].append([tuple(v) for v in mp.token_values(d)]); o["plem"].append([t.lemma_ for t in d])
        for j,(_,g) in enumerate(tr.joined_chunks(D,0,(2,))):
            if j>=len(pairs): pairs.append(dict(words=[t.text for t in g],hl=list(zip(hd([t.head.i for t in g]),[t.dep_ for t in g])),cut=list(g.sents)[1].start,pos=[t.pos_ for t in g],lem=[t.lemma_ for t in g],sc=[],jo=[]))
            pairs[j][k].append(run(g)[1:])
    print(s,flush=True)
pickle.dump(out,open(OUT+"/pred_dev.pkl","wb")); pickle.dump(out,open(OUT+"/ev/pred_dev.pkl","wb")); pickle.dump(pairs,open(OUT+"/pairs.pkl","wb"))
