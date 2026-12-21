"""eval_sealed.py SPLIT MODEL... : a sealed sa pipeline on its own (its sa_tagger, sa_clause_bounds and parser; no research
attachments), gold tokens with NORM and the tokeniser's Compound flags, single sentences and runs of 5 with and without marks.
Should reproduce eval8.py for the same parser seed."""
import sys,json; sys.path[:0]=["scripts","scripts/sa_joint"]; import spacy,seg_code,sa_tokenizer,sa_tagger,train_arcfactored as tr; from collections import Counter; from spacy.tokens import DocBin,Doc
sp=sys.argv[1]; path="corpus_sa_ufal_holdout_rl4_norm/sa_ufal_test.csl_mwt.spacy" if sp=="ufal" else tr.corpus_path("sa",sp); M=json.load(open(path.replace(".spacy",".marks.json")))
for mod in sys.argv[2:]:
    nlp=spacy.load(mod); D=list(DocBin().from_disk(path).get_docs(nlp.vocab)); I=[("single",d[s.start:s.end].as_doc(),M[k][s.start:s.end]) for k,d in enumerate(D) for s in d.sents]
    for _,g in tr.joined_chunks(D,0,(5,)):
        k,x,y=g.user_data["span"]; I.append(("runs of 5",g,M[k][x:y])); I.append(("runs, no marks",g,[0]*len(g)))
    names=nlp.pipe_names[:nlp.pipe_names.index("parser")+1]; c=Counter()
    for nm,g,m in I:
        p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=m; p._.compound_flags=["Compound=Yes" in str(t.morph) for t in g]
        for q in names: p=nlp.get_pipe(q)(p)
        for x,z in zip(p,g): h=x.head.i==z.head.i; c[nm,"n"]+=1; c[nm,"u"]+=h; c[nm,"l"]+=h and x.dep_==z.dep_
    print(mod,sp," | ".join(f"{nm} UAS {100*c[nm,'u']/c[nm,'n']:.2f} LAS {100*c[nm,'l']/c[nm,'n']:.2f}" for nm in("single","runs of 5","runs, no marks")),flush=True)
