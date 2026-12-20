# dev and test predictions of the final model (joint + verb evidence), same layout as pred_dev.pkl so errors.py can read it
import sys,pickle; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr,sud_morph_pair as mp
J=sys.argv[1]; O=pickle.load(open(J+"/pred_dev.pkl","rb")); out=[dict(words=o["words"],hl=o["hl"],gv=o["gv"],p0=o["p0"],cand=o["cand"],lem=o["lem"],sc=o["jo"],jo=[],rd=[]) for o in O]   # "sc" = joint WITHOUT evidence, for comparison
for s in range(3):
    nlp=spacy.load(f"training_sa_joint_ev_s{s}_graft")
    for g,o in zip(tr.explode_sentences(tr.load("sa","dev",nlp)),out):
        d=tr.input_doc(nlp,g,["NORM","Compound"])
        for _,p in nlp.pipeline: d=p(d)
        o["jo"].append(([0 if t.head.i==t.i else t.head.i+1 for t in d],[t.dep_ for t in d])); o["rd"].append([tuple(v) for v in mp.token_values(d)])
import os; os.makedirs(J+"/ev",exist_ok=True); pickle.dump(out,open(J+"/ev/pred_dev.pkl","wb"))
