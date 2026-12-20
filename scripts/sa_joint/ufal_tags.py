"""ufal_tags.py NET.pt : old tagger against NET on the epic/UFAL sentences, per attribute; only tokens where gold has the attribute"""
import sys,json; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,train_arcfactored as tr,newtag as N; from collections import Counter; from spacy.tokens import DocBin
nlp=spacy.load("training_sa_rl4m_ev_s0_graft"); T=N.Tagger(sys.argv[1]); path="corpus_sa_ufal_holdout_rl4_norm/sa_ufal_test.csl_mwt.spacy"; M=json.load(open(path.replace(".spacy",".marks.json"))); c=Counter(); e=Counter(); n=0; b=w=0
for k,d in enumerate(DocBin().from_disk(path).get_docs(nlp.vocab)):
    for s in d.sents:
        n+=1; g=s.as_doc(); p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=M[k][s.start:s.end]; p.user_data["cpd"]=["Compound=Yes" in str(t.morph) for t in g]
        for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: p=nlp.get_pipe(q)(p)
        o=[(t.pos_,t.morph.to_dict(),t.lemma_) for t in p]; p=N.set_tags(p,T); z=[(t.pos_,t.morph.to_dict(),t.lemma_) for t in p]
        for t,x,y in zip(g,o,z):
            G=t.morph.to_dict(); c["pos","n"]+=1; c["pos","old"]+=x[0]==t.pos_; c["pos","new"]+=y[0]==t.pos_; c["lemma","n"]+=1; c["lemma","old"]+=x[2]==t.lemma_; c["lemma","new"]+=y[2]==t.lemma_
            if x[0]!=y[0]: e[t.pos_,x[0],y[0]]+=1
            for f in("Case","Number","Gender","Person","Tense","Mood","VerbForm"):
                if f in G: c[f,"n"]+=1; c[f,"old"]+=x[1].get(f)==G[f]; c[f,"new"]+=y[1].get(f)==G[f]
print(n,"sentences"); 
for f in("pos","lemma","Case","Number","Gender","Person","Tense","Mood","VerbForm"):
    if c[f,"n"]: print(f,c[f,"n"],"old",round(100*c[f,"old"]/c[f,"n"],1),"new",round(100*c[f,"new"]/c[f,"n"],1))
print("gold, old, new POS where they differ:",e.most_common(14))
