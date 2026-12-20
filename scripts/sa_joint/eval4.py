"""eval4.py SPLIT[,SPLIT] PIPELINE...   gold-token LAS on the iti-over-the-quotation labels, single sentences and joined pairs.
A pipeline prefixed with 'rule:' was trained on the treebank's iti; its output goes through sa_iti.raise_iti first."""
import sys,collections; sys.path.insert(0,"scripts"); import seg_code,spacy,sa_iti,train_arcfactored as tr; from spacy.tokens import Doc
F=dict(dev="corpus_sa_mwt_rl4_norm/sa_vedic-sud-dev.csl_mwt.spacy",test="corpus_sa_mwt_rl4_norm/sa_vedic-sud-test.csl_mwt.spacy",ufal="corpus_sa_ufal_holdout_rl4_norm/sa_ufal_test.csl_mwt.spacy")
from spacy.tokens import DocBin
b=lambda l:l.split("@")[0]
for m in sys.argv[2:]:
    rule=m.startswith("rule:"); nlp=spacy.load(m.split("rule:")[-1])
    chain=nlp.pipe_names[:nlp.pipe_names.index("parser")+1]
    for sp in sys.argv[1].split(","):
        docs=list(DocBin().from_disk(F[sp]).get_docs(nlp.vocab)); G=tr.explode_sentences(docs)
        for nm,I in(("single",G),("pairs",[d for _,d in tr.joined_chunks(docs,0,(2,))])):
            if nm=="pairs" and sp=="ufal": continue
            c=collections.Counter()
            for g in I:
                d=tr.input_doc(nlp,g,("NORM","Compound"))
                for q in chain: d=nlp.get_pipe(q)(d)
                H,L=[t.head.i for t in d],[t.dep_ for t in d]
                if rule: H,L,_=sa_iti.raise_iti([t.lemma_ for t in d],H,L)
                gr={t.i for t in g if t.head.i==t.i}; pr={i for i,h in enumerate(H) if h==i}; c["sents"]+=1; c["roots ok"]+=gr==pr
                for t in g:
                    u=H[t.i]==t.head.i; l=u and L[t.i]==t.dep_; c["n"]+=1; c["u"]+=u; c["l"]+=l
                    if t.lemma_=="iti": c["in"]+=1; c["iu"]+=u; c["il"]+=l
                    if t.head.lemma_=="iti" and t.dep_=="comp:obj": c["qn"]+=1; c["ql"]+=l
            print(f"{m} {sp} {nm} UAS {100*c['u']/c['n']:.2f} LAS {100*c['l']/c['n']:.2f} | roots {100*c['roots ok']/c['sents']:.1f} | iti UAS {100*c['iu']/max(c['in'],1):.1f} LAS {100*c['il']/max(c['in'],1):.1f} | quotation head {100*c['ql']/max(c['qn'],1):.1f}",flush=True)
