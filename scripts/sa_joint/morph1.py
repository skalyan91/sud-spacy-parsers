"""dev: POS / feature accuracy of the tagger alone and after the joint reading, by feature, seen/unseen form, and confusion"""
import sys,json; sys.path[:0]=["scripts"]; import spacy,seg_code,train_arcfactored as tr; from collections import Counter,defaultdict
M=json.load(open(tr.corpus_path("sa","dev").replace(".spacy",".marks.json"))); F=("Case","Number","Gender","Person","Tense","Mood","VerbForm","Voice")
nlp=spacy.load("training_sa_rl4m_ev_s0_graft"); known=Counter(); forms=defaultdict(Counter)
for d in tr.load("sa","train",nlp):
    for t in d: known[t.text]+=1; forms[t.norm_][t.pos_+"|"+str(t.morph)]+=1
R=defaultdict(Counter); C=defaultdict(Counter); g1=lambda t,f:(t.morph.get(f) or ["-"])[0]
for k,d in enumerate(tr.load("sa","dev",nlp)):
    for g in d.sents:
        p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=M[k][g.start:g.end]
        for n,c in nlp.pipeline:
            if n=="parser": q=p.copy()
            p=c(p)
        for nm,P in(("tagger",q),("joint",p)):
            for a,b in zip(P,g):
                if b.text=="_": continue
                sl="seen" if known[b.text] else "unseen"; ok=str(a.morph)==str(b.morph) and a.pos_==b.pos_
                for s in("all",sl): R[nm,s]["n"]+=1; R[nm,s]["pos"]+=a.pos_==b.pos_; R[nm,s]["morph"]+=str(a.morph)==str(b.morph); R[nm,s]["both"]+=ok; R[nm,s]["lemma"]+=a.lemma_==b.lemma_
                for f in F:
                    if g1(b,f)!="-" or g1(a,f)!="-": R[nm,f]["n"]+=1; R[nm,f]["ok"]+=g1(a,f)==g1(b,f)
                if nm=="joint":
                    if a.pos_!=b.pos_: C["POS"][b.pos_,a.pos_]+=1
                    for f in("Case","Number","Gender"):
                        if a.pos_!=b.pos_ and f=="Case" and "-" in(g1(a,f),g1(b,f)): continue
                        if g1(a,f)!=g1(b,f): C[f][g1(b,f),g1(a,f)]+=1
                    if not ok: kk=b.pos_+"|"+str(b.morph); C["the right reading was"]["seen for this form in training" if forms[b.norm_][kk] else "form seen, reading not" if forms[b.norm_] else "form unseen"]+=1
for k,c in R.items():
    print(k,{a:(v if a=="n" else round(100*v/c["n"],1)) for a,v in c.items()})
for k,c in C.items(): print(k,sum(c.values()),c.most_common(12))
