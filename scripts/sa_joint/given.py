"""Which nominal is the subject of a verbless clause? Gold train+dev, every clause whose predicate is a nominative nominal
with a nominative `subj`. Each cue is scored as a rule: how often it applies (tells the two apart) and how often it then names the subject."""
import sys,json; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr; from collections import Counter,defaultdict
NOM=("NOUN","PROPN","PRON","ADJ","NUM","DET"); DEM={"tad","etad","idam","adas"}; PERS={"mad","tvad","asmad","yuṣmad"}; REL={"yad"}; WH={"ka","kim","katama","katara","kad"}
def case(t): return (t.morph.get("Case") or [""])[0]
def rank(t):
    l=t.lemma_
    return 0 if l in WH else 5 if l in PERS else 4 if l in DEM or l in REL else 3 if t.pos_=="PRON" else 2 if t.pos_ in("NOUN","PROPN") else 1
nlp=spacy.blank("xx")
def sents(split):
    from spacy.tokens import DocBin
    for d in DocBin().from_disk(tr.corpus_path("sa",split)).get_docs(nlp.vocab): yield from d.sents
def main():
  for split in("train","dev"):
    S=list(sents(split)); C=defaultdict(Counter); n=0; ex=defaultdict(list); typ=Counter(); hist=[]
    for k,s in enumerate(S):
        prev=Counter(l for h in hist[-5:] for l in h); hist.append({t.lemma_ for t in s if t.pos_ in NOM})
        for t in s:
            if t.dep_.split("@")[0]!="subj": continue
            h=t.head
            if h.pos_ not in NOM or case(h)!="Nom" or case(t)!="Nom" or any(c.dep_.startswith("comp:pred") for c in h.children): continue
            n+=1; R=lambda x:"pers" if x.lemma_ in PERS else "dem" if x.lemma_ in DEM else "rel" if x.lemma_ in REL else "wh" if x.lemma_ in WH else x.pos_
            typ[R(t),R(h)]+=1
            def vote(name,a,b):
                if a!=b: C[name][a>b]+=1; ex[name,a>b].append(s)
            nom2=R(t) in("NOUN","PROPN") and R(h) in("NOUN","PROPN")
            g=lambda x:prev[x.lemma_]>0
            vote("pronoun over noun over adjective",rank(t),rank(h))
            vote("mentioned in the last 5 sentences",g(t),g(h)); vote("comes first",h.i,t.i)
            if nom2:
                vote("two nouns: mentioned",g(t),g(h)); vote("two nouns: comes first",h.i,t.i)
                d=lambda x:any(c.lemma_ in DEM for c in x.children); vote("two nouns: has a demonstrative",d(t),d(h))
                vote("two nouns: has own modifier",len(list(h.children))-1,len(list(t.children)))
                p=lambda x:x.i+1<s.end and x.nbor(1).lemma_ in("vai","ha","u") if x.i+1<len(x.doc) else False
                vote("two nouns: before vai/ha/u",p(t),p(h)); vote("two nouns: not before eva",not(x:=(t.i+1<s.end and t.nbor(1).lemma_=="eva")),not(h.i+1<s.end and h.nbor(1).lemma_=="eva"))
                if g(t)!=g(h): vote("two nouns: mentioned | subject first" if t.i<h.i else "two nouns: mentioned | predicate first",g(t),g(h))
            if R(t)=="dem" and R(h)=="NOUN" or R(h)=="dem" and R(t)=="NOUN": vote("demonstrative against noun",R(t)=="dem",R(h)=="dem")
            elif {R(t),R(h)}&{"dem"} and {R(t),R(h)}&{"rel","wh"}: vote("demonstrative against relative/wh",R(t)=="dem",R(h)=="dem")
    print("\n==",split,"clauses",n); print("subject, predicate:",typ.most_common(16))
    for a,c in C.items(): print(f"  {a:44s} applies {100*(c[0]+c[1])/n:5.1f}% ({c[0]+c[1]})  right {100*c[1]/(c[0]+c[1]):.1f}%")
    if split=="train":
        import random; random.seed(3)
        for nm in("demonstrative against noun","two nouns: mentioned","two nouns: comes first"):
            print("\n-- exceptions:",nm)
            for s in random.sample(ex[nm,False],min(10,len(ex[nm,False]))): print("  "," ".join(f"{t.text}{'*' if t.dep_=='ROOT' else '°' if t.dep_.startswith('subj') else ''}" for t in s)[:170])
if __name__=="__main__": main()
