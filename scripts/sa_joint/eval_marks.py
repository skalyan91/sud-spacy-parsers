"""eval_marks.py SPLIT PENALTIES PIPELINE...   LAS in four input conditions, with the editorial marks available:
single sentences, pairs, runs of 5 sentences, and runs of 5 with every mark removed.
A parser that cannot read marks is ALSO scored as deployed until now ('split:' rows): cut at every full stop, pieces parsed apart."""
import sys,json,collections; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr,sud_arcfactored_parser as ap; from spacy.tokens import Doc
sp,pens=sys.argv[1],[float(x) for x in sys.argv[2].split(",")]; M=json.load(open(tr.corpus_path("sa",sp).replace(".spacy",".marks.json")))
def run(nlp,g,m,split):
    cuts=[0]+([i+1 for i,x in enumerate(m[:-1]) if x==2] if split else [])+[len(g)]; H=[];L=[]
    for a,b in zip(cuts,cuts[1:]):
        key=(id(g),a,b)
        if key not in C:
            d=tr.input_doc(nlp,g[a:b],("NORM","Compound"))
            for q in nlp.pipe_names[:nlp.pipe_names.index("parser")]: d=nlp.get_pipe(q)(d)
            C[key]=d
        d=C[key].copy(); d.user_data["sa_marks"]=m[a:b]; d=nlp.get_pipe("parser")(d); H+=[t.head.i+a for t in d]; L+=[t.dep_ for t in d]
    return H,L
for mod in sys.argv[3:]:
    nlp=spacy.load(mod); P=nlp.get_pipe("parser"); C={}; D=tr.load("sa",sp,nlp); items={"single":[]}
    for k,d in enumerate(D): items["single"]+=[(d[s.start:s.end].as_doc(),M[k][s.start:s.end]) for s in d.sents]
    for nm,z in(("pairs",2),("runs of 5",5)):
        items[nm]=[]
        for _,g in tr.joined_chunks(D,0,(z,)): k,x,y=g.user_data["span"]; items[nm].append((g,M[k][x:y]))
    items["runs of 5, no marks"]=[(g,[0]*len(g)) for g,_ in items["runs of 5"]]
    reads=bool(P.meta.get("marks"))
    for pen in(pens if reads else [P.meta.get("root_penalty",0)]):
        P.meta["root_penalty"]=pen
        for split in((False,) if reads else (False,True)):
            for nm,I in items.items():
                if split and "no marks" in nm: continue
                c=collections.Counter()
                for g,m in I:
                    H,L=run(nlp,g,m,split); off=0; gr={t.i for t in g if t.head.i==t.i}; pr={i for i,h in enumerate(H) if h==i}; c["tp"]+=len(gr&pr); c["g"]+=len(gr); c["p"]+=len(pr)
                    for t in g:
                        u=H[t.i]==t.head.i; l=u and L[t.i]==t.dep_; c["n"]+=1; c["u"]+=u; c["l"]+=l; b=t.dep_.split("@")[0]; c["gl",b]+=1; c["pl",L[t.i].split("@")[0]]+=1; c["ok",b]+=l
                f=lambda b:200*c["ok",b]/max(c["gl",b]+c["pl",b],1)
                print(f"{'split:' if split else ''}{mod} pen {pen} | {nm:20s} UAS {100*c['u']/c['n']:.2f} LAS {100*c['l']/c['n']:.2f} root F {200*c['tp']/(c['g']+c['p']):.1f} parataxis {f('parataxis'):.1f} orphan {f('orphan'):.1f} coord {f('conj:coord'):.1f} subj {f('subj'):.1f}",flush=True)
