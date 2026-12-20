"""(1) predication or attribution? nominative demonstrative+noun and noun+adjective pairs linked in gold, by cue;
(2) the parser on dev: what the non-reversal errors are; (3) oracles and the subject classifier as a post-edit."""
import sys,json; sys.path[:0]=["scripts","scripts/sa_joint"]; import given as G,given2 as H,numpy as np,spacy,seg_code,train_arcfactored as tr; from collections import Counter,defaultdict
V=("VERB","AUX"); PW={"vai","ha","hi","u","khalu","eva","tu","nu","ca","vā","api","sma"}
lab=lambda t:t.dep_.split("@")[0]
marks={s:json.load(open(tr.corpus_path("sa",s).replace(".spacy",".marks.json"))) for s in("train","dev")}
def seg(m,i):
    a=i
    while a>0 and not m[a-1]: a-=1
    b=i
    while b<len(m)-1 and not m[b]: b+=1
    return a,b+1
def cues(s,m,x,n):
    """x = demonstrative or adjective, n = noun, sentence-relative marks m"""
    i,j=sorted((x.i-s.start,n.i-s.start)); a,b=seg(m,i); fin=any(t.pos_ in V and not t.morph.get("VerbForm") for t in s[a:b])
    btw=[t.lemma_ for t in s[i+1:j]]; gen=x.morph.get("Gender")==n.morph.get("Gender")
    return ("finite verb" if fin else "no finite verb"),("first" if x.i<n.i else "second"),("particle between" if any(w in PW for w in btw) else "adjacent" if not btw else "other between"),("" if gen else "gender differs")
def pairs(split):
    from spacy.tokens import DocBin
    for d,M in zip(DocBin().from_disk(tr.corpus_path("sa",split)).get_docs(G.nlp.vocab),marks[split]):
        for s in d.sents:
            m=M[s.start:s.end]
            for x in s:
                for n in s:
                    if x.i==n.i or (x.head.i!=n.i and n.head.i!=x.i) or G.case(x)!="Nom" or G.case(n)!="Nom" or n.pos_ not in("NOUN","PROPN"): continue
                    k="dem" if x.lemma_ in G.DEM else "adj" if x.pos_=="ADJ" else None
                    if not k: continue
                    r=lab(x) if x.head.i==n.i else lab(n)
                    if r in("subj","det","mod"): yield k,r=="subj",cues(s,m,x,n)
T=defaultdict(lambda:[0,0])
for k,y,c in pairs("train"): T[k,c][0]+=1; T[k,c][1]+=y
print("share PREDICATION (subj) among linked nominative pairs, train")
for (k,c),(n,y) in sorted(T.items(),key=lambda z:(z[0][0],-z[1][0])):
    if n>=25: print(f"  {k} {' | '.join(x for x in c if x):62s} n={n:5d} {100*y/n:5.1f}%")
ok=n=0
for k,y,c in pairs("dev"): a,b=T[k,c]; ok+=((b/a>.5) if a else False)==y; n+=1
print(f"majority rule per cell on dev: {100*ok/n:.1f}% of {n}")
def flip(p,x,h):
    """h's clause-level dependents and its place pass to x"""
    hd,dp,up=p[0],p[1],p[0][h]
    for c in range(len(hd)):
        if hd[c]==h and c not in(x,h) and dp[c].split("@")[0] in("mod","discourse","cc","punct","conj:coord","parataxis","orphan","dislocated","vocative"):
            if not(dp[c].split("@")[0]=="mod" and p[2][c] in("ADJ","NUM","NOUN","PRON","DET","PROPN")): hd[c]=x
    hd[x]=x if up==h else up; dp[x]=dp[h]; hd[h]=x; dp[h]="subj"
trn=H.collect("train"); on=["type","pos","given","lex"]; L=H.lex(trn); KW=H.fit(trn,on,L); on0=["type","pos","lex"]; KW0=H.fit(trn,on0,L)
Mt=H.meta("dev"); R=defaultdict(Counter); E=Counter(); out=Counter()
TH=(0.5,1,1.5,2,3)
for s in range(3):
    nlp=spacy.load(f"training_sa_rl4m_ev_s{s}_graft"); hist=[]; text=None; q=-1
    for k,d in enumerate(tr.load("sa","dev",nlp)):
        for g in d.sents:
            q+=1; t=Mt[q].get("citation_text"); hist=hist if t==text else []; text=t
            p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=marks["dev"][k][g.start:g.end]
            for _,c in nlp.pipeline: p=c(p)
            gh=[u.head.i-g.start for u in g]; gl=[u.dep_ for u in g]
            def score(name,P): R[name]["n"]+=len(g); R[name]["u"]+=sum(a==b for a,b in zip(P[0],gh)); R[name]["l"]+=sum(a==b and x==y for a,b,x,y in zip(P[0],gh,P[1],gl))
            st=lambda:([u.head.i for u in p],[u.dep_ for u in p],[u.pos_ for u in p])
            score("parser",st()); ora=st(); W={(nm,th):st() for nm in("with givenness","without") for th in TH}
            class Sp:
                start,end=0,len(p)
                def __iter__(self): return iter(p)
            for x in p:
                h=x.head
                if lab(x)!="subj" or h.pos_ not in G.NOM or G.case(x)!="Nom" or G.case(h)!="Nom" or any(c.dep_.startswith("comp:pred") for c in h.children): continue
                rev=gh[h.i]==x.i and gl[h.i].startswith("subj"); good=gh[x.i]==h.i and gl[x.i].startswith("subj"); out["right" if good else "reversed" if rev else "other"]+=1
                if rev: flip(ora,x.i,h.i)
                for nm,o,(K,w) in(("with givenness",on,KW),("without",on0,KW0)):
                    f=H.feats(x,h,hist[-20:],L,Sp(),o); v=sum(w[i]*float(f[z]) for i,z in enumerate(K))
                    if good or rev: E[nm,"n"]+=1; E[nm,"clf"]+=(v>0)==good
                    for th in TH:
                        if v<-th: flip(W[nm,th],x.i,h.i)
            score("oracle: every reversal undone",ora)
            for key,P in W.items(): score(f"flip if log-odds>{key[1]} {key[0]}",P)
            r={}
            for u in p:
                if u.pos_ in G.NOM: r[u.lemma_]="P" if u.dep_=="ROOT" else "S" if u.dep_.startswith("subj") else "o"
            hist.append(r)
            for u in g:                                   # missed predications
                h=u.head
                if lab(u)=="subj" and h.pos_ in G.NOM and G.case(h)==G.case(u)=="Nom":
                    a,b=p[u.i-g.start],p[h.i-g.start]
                    if a.head.i==b.i and lab(a)!="subj": out["missed: subject read as",lab(a)]+=1
                    elif b.head.i==a.i and lab(b)!="subj": out["missed: predicate read as",lab(b)]+=1
                    elif a.head.i!=b.i and b.head.i!=a.i: out["missed: not linked; predicate read as",lab(b)]+=1
print("\nparser's nominal clauses and misses:",out.most_common(26)); print("classifier on the pairs the parser linked:",dict(E))
for k,c in R.items(): print(f"  {k:46s} UAS {100*c['u']/c['n']:.2f} LAS {100*c['l']/c['n']:.2f}")
