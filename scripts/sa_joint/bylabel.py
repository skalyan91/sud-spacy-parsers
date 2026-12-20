import sys; sys.path.insert(0,"scripts"); import seg_code,spacy,numpy as np,sa_iti,train_arcfactored as tr; from collections import Counter
b=lambda t:"(iti)" if t.lemma_=="iti" else t.dep_.split("@")[0]; W=("flat","parataxis","comp:obj","subj","conj:coord","det","orphan","(iti)")
for nm,m in(("old+rule","training_sa_joint_ev_s%d_graft"),("new labels","training_sa_rl4_ev_s%d_graft"),("new labels, joined","training_sa_rl4j_ev_s%d_graft")):
    R=[]
    for s in range(3):
        nlp=spacy.load(m%s); n=Counter();c=Counter();p=Counter()
        for g in tr.explode_sentences(tr.load("sa","dev",nlp)):
            d=tr.input_doc(nlp,g,("NORM","Compound"))
            for _,q in nlp.pipeline: d=q(d)
            H,L=[t.head.i for t in d],[t.dep_ for t in d]
            if nm=="old+rule": H,L,_=sa_iti.raise_iti([t.lemma_ for t in d],H,L)
            for t in g: n[b(t)]+=1; c[b(t)]+=H[t.i]==t.head.i and L[t.i]==t.dep_; p["(iti)" if t.lemma_=="iti" else L[t.i].split("@")[0]]+=1
        R.append([200*c[k]/(n[k]+p[k]) for k in W])
    print(nm,"F",dict(zip(W,np.mean(R,0).round(1).tolist())),"flat by seed",[round(r[0],1) for r in R],"parataxis",[round(r[1],1) for r in R],flush=True)
