"""dev sentences with no verb at all: root accuracy by what the gold tree looks like (three seeds)"""
import sys,json; sys.path[:0]=["scripts","scripts/sa_joint"]; import given as G,spacy,seg_code,train_arcfactored as tr; from collections import Counter,defaultdict
M=json.load(open(tr.corpus_path("sa","dev").replace(".spacy",".marks.json"))); V=("VERB","AUX"); T=defaultdict(lambda:[0,0,0]); W=defaultdict(Counter)
lab=lambda t:t.dep_.split("@")[0]
def kind(g):
    r=g.root; subj=[c for c in r.children if lab(c)=="subj"]
    if r.lemma_=="iti": return "iti (quotation)"
    if subj and r.pos_ in G.NOM and G.case(r)=="Nom": return "nominative predicate + subject"
    if subj: return "other predicate + subject ("+(G.case(r) or r.pos_)+")"
    if r.pos_ not in G.NOM: return "no subject, root "+r.pos_
    if any(lab(c).startswith("conj") or lab(c)=="flat" for c in r.children): return "no subject: list or coordination"
    return "no subject: single "+(G.case(r) or "uncased")+" nominal"
for s in range(3):
    nlp=spacy.load(f"training_sa_rl4m_ev_s{s}_graft")
    for k,d in enumerate(tr.load("sa","dev",nlp)):
        for g in d.sents:
            if any(t.pos_ in V for t in g): continue
            p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=M[k][g.start:g.end]
            for _,c in nlp.pipeline: p=c(p)
            K=kind(g); R=[t.i for t in p if t.head.i==t.i]; ok=R==[g.root.i-g.start]; T[K][0]+=1; T[K][1]+=ok; T[K][2]+=any(t.pos_ in V for t in p)
            if not ok: x=g[R[0]]; W[K][("two roots" if len(R)>1 else "its "+lab(x) if x.head.i==g.root.i else "deeper "+lab(x))+(" [tagged verb]" if p[R[0]].pos_ in V else "")]+=1
n=sum(v[0] for v in T.values()); e=sum(v[0]-v[1] for v in T.values()); print("all",n//3,f"{100*(1-e/n):.1f}")
for k,(a,b,v) in sorted(T.items(),key=lambda z:z[1][1]-z[1][0]): print(f"{k:44s} n={a/3:5.0f} root right {100*b/a:5.1f}% share of errors {100*(a-b)/e:4.1f}% | a verb tagged {100*v/a:.0f}% | chosen instead: {W[k].most_common(4)}")
