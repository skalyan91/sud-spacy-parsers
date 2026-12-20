"""eval_marks_raw.py MODEL...   the assembled pipeline on raw IAST with its dandas: the CSLiser's predicted words, test set,
single sentences and runs of up to 5 consecutive ones, with marks and without. Tokens are matched by their span of input characters
(eval_sa_raw.py). A mark is put back wherever the treebank records one and the input has a space there."""
import sys,json,itertools; sys.path.insert(0,"scripts"); import spacy,seg_code,sa_tokenizer,clause_parser,sud_unsandhi,sa_devanagari,train_arcfactored as tr
from gold_tok_corpus import NormCorpus; from sa_presegment import Presegmenter,apply_labels; import eval_sa_raw as E
sp=tr.corpus_path("sa","test"); D="assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-test.relabeled_ext.csl_mwt.conllu"
sids=[l.split("=",1)[1].strip() for l in open(D) if l.startswith("# sent_id")]; rows={r["sent_id"]:r for r in map(json.loads,open("data_samhita/test_iast_spaced.jsonl"))}
flat=list(itertools.chain(*json.load(open(sp.replace(".spacy",".marks.json"))))); seg=Presegmenter.from_disk("models/sa_presegment_ortho")
pred=dict(zip(rows,seg.predict([r["samhita"] for r in rows.values()])))
for mod in sys.argv[1:]:
    nlp=spacy.load(mod); nlp.tokenizer.cslise=False; nlp.tokenizer.csliser=None; gp=[e.reference for e in NormCorpus(sp,gold_preproc=True)(nlp)]; assert len(gp)==len(sids); at=0; items=[]; lost=kept=0
    for sid,ref in zip(sids,gp):
        m=flat[at:at+len(ref)]; at+=len(ref)
        if sid not in rows: items.append(None); continue
        s=rows[sid]["samhita"]; g=E.token_spans(rows[sid]["labels"],s)
        if len(g)!=len(ref): items.append(None); continue
        cuts=[]
        for (a,b),x in zip(g,m):
            if x and (b==len(s) or s[b].isspace()): cuts.append((b,x)); kept+=1
            elif x: lost+=1
        items.append((s,pred[sid],E.ref_tuples(ref,g),cuts))
    print(mod,"marks placed",kept,"not placeable",lost)
    for size in(1,5):
        runs=[]; cur=[]
        for it in items+[None]:
            if it is None or len(cur)==size:
                if cur: runs.append(cur)
                cur=[]
            if it: cur.append(it)
        for on in(True,False):
            acc=E.Acc(); bad=0
            for r in runs:
                text=[];spans=[];gold=[];off=0
                for s,lab,g,cuts in r:
                    sh=lambda x:None if x is None else(x[0]+off,x[1]+off)
                    gold+=[(sh(t[0]),sh(t[1]),*t[2:]) for t in g]; a=0
                    for b,x in (cuts if on else [])+([] if on and cuts and cuts[-1][0]==len(s) else [(len(s),0)]):
                        if s[a:b].strip():
                            while s[a].isspace(): a+=1
                            text.append(apply_labels(s[a:b],lab[a:b])+({0:"",1:" |",2:" ‖"}[x])); spans+=[(p+a+off,q+a+off) for p,q in E.token_spans(lab[a:b],s[a:b])]
                        a=b
                    off+=len(s)+1
                d=nlp(" ".join(text)); c=[t for t in d if t.text not in("|","‖")]
                if len(c)!=len(spans):
                    bad+=1
                    for v in(acc.tok,acc.uas,acc.las): v[1]+=len(c); v[2]+=len(gold)
                    continue
                ix={t.i:z for t,z in zip(c,spans)}; assert all(t.head.i in ix for t in c)
                acc.add(gold,[(ix[t.i],None if t.head.i==t.i else ix[t.head.i],t.dep_,t.pos_,t.lemma_) for t in c])
            f=lambda v:100*E.prf(*v)[2]; print(f"  runs of {size} {'marks' if on else 'no marks'}: token F {f(acc.tok):.2f} UAS {f(acc.uas):.2f} LAS {f(acc.las):.2f} (unaligned {bad}/{len(runs)})",flush=True)
