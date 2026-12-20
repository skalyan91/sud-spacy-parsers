"""root found (exactly) in single dev sentences, by kind of sentence: the current parser, + marks, + marks and cues"""
import sys,json; sys.path.insert(0,"scripts"); import seg_code,spacy,sa_clause_cues as cc,train_arcfactored as tr; from collections import defaultdict
M=json.load(open(tr.corpus_path("sa","dev").replace(".spacy",".marks.json"))); V=("VERB","AUX"); R=defaultdict(lambda:defaultdict(lambda:[0,0,0,0]))
for s in range(3):
    for n,pen in(("rl4j",1.5),("rl4m",1.),("rl4mc",1.)):
        nlp=spacy.load(f"training_sa_{n}_ev_s{s}_graft"); nlp.get_pipe("parser").meta["root_penalty"]=pen
        for k,d in enumerate(tr.load("sa","dev",nlp)):
            for g in d.sents:
                p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=M[k][g.start:g.end]
                for _,q in nlp.pipeline: p=q(p)
                a=g.start; r=g.root.i-a; ok=[t.i for t in p if t.head.i==t.i]==[r]; nv=g.root.pos_ not in V; L={t.lemma_ for t in g}; las=sum(t.head.i==u.head.i-a and t.dep_==u.dep_ for t,u in zip(p,g))
                K=["all","verbless predicate" if nv else "verbal predicate"]
                if nv: K.append("verbless, "+("a verb elsewhere in the sentence" if any(t.pos_ in V for t in g) else "no verb at all"))
                if L&cc.WH: K.append("wh-word"); K+=["wh-word, verbless"]*nv
                if L&{"hi","vai"} and nv: K.append("hi/vai, verbless")
                if any(t.dep_=="orphan" for t in g): K.append("gapping (orphan)"); K+=["gapping, verbless"]*nv
                for x in K: z=R[x][n]; z[0]+=1; z[1]+=ok; z[2]+=len(g); z[3]+=las
for x,v in R.items(): print(f"{x:44s} n={v['rl4j'][0]//3:5d} "+" | ".join(f"{n} root {100*z[1]/z[0]:.1f} LAS {100*z[3]/z[2]:.1f}" for n,z in v.items()))
