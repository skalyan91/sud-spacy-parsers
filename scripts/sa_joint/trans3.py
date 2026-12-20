import sys; sys.path.insert(0,"scripts")
import seg_code,spacy,train_arcfactored as tr
from spacy.tokens import Doc,DocBin
nlp=spacy.load(sys.argv[1]); chain=nlp.pipe_names[:nlp.pipe_names.index("parser")+1]; print(chain)
for f in("corpus_sa_mwt_rl4_norm/sa_vedic-sud-dev.csl_mwt.spacy","corpus_sa_mwt_rl4_norm/sa_vedic-sud-test.csl_mwt.spacy","corpus_sa_ufal_holdout_rl4_norm/sa_ufal_test.csl_mwt.spacy"):
    G=tr.explode_sentences(list(DocBin().from_disk(f).get_docs(nlp.vocab))); n=sum(map(len,G))
    for nm,on in(("NORM+Compound",1),):
        u=l=0
        for g in G:
            d=Doc(nlp.vocab,words=[x.text for x in g])
            if on:
                for a,b in zip(d,g):
                    a.norm_=b.norm_
                    if b.morph.get("Compound")==["Yes"]: a.set_morph("Compound=Yes")
            for c in chain: nlp.get_pipe(c)(d)
            for a,b in zip(d,g):
                if a.head.i==b.head.i: u+=1; l+=a.dep_==b.dep_
        print(sys.argv[1],f.split("/")[1][:20],nm,"UAS %.2f LAS %.2f"%(100*u/n,100*l/n))
