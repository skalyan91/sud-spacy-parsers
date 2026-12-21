"""agreepairs2.py D7DIR : a nominal d agreeing fully with a nearby noun n that depends on a verb v, and d attached to n or to v:
how often the treebank picks n, by configuration, against the parser's choices on dev"""
import sys,pickle; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr; from collections import Counter,defaultdict
NOM=("NOUN","PROPN","PRON","ADJ","DET","NUM"); V=("VERB","AUX"); b=lambda l:l.split("@")[0]; nlp=spacy.blank("xx")
def cng(t): return tuple(",".join(t.morph.get(f)) for f in("Case","Number","Gender"))
def items(s):
    for d in s:
        if d.pos_ not in NOM or not all(cng(d)) or d.head==d: continue
        for n in s:
            if n is d or abs(n.i-d.i)>3 or n.pos_ not in NOM or cng(n)!=cng(d) or n.head==n or n.head.pos_ not in V: continue
            v=n.head
            if d.head not in(n,v) or v is d: continue
            key=(b(n.dep_),"Nom" if cng(d)[0]=="Nom" else "oblique case","before" if d.i<n.i else "after","adjacent" if abs(n.i-d.i)==1 else "gap")
            yield d,n,v,key,"noun" if d.head==n else "verb",b(d.dep_)
T=Counter(); TR=defaultdict(Counter); REL=defaultdict(Counter)
for s in tr.explode_sentences(tr.load("sa","train",nlp)):
    for d,n,v,key,w,rel in items(s): T[key,w]+=1; TR[w][rel]+=1
R=[pickle.load(open(f"{sys.argv[1]}/d7_{x}.pkl","rb")) for x in range(3)]; P=Counter()
for k,s in enumerate(tr.explode_sentences(tr.load("sa","dev",nlp))):
    for d,n,v,key,w,rel in items(s):
        for x in range(3):
            ph=R[x][k]["p"][d.i][0]-1; c="noun" if ph==n.i else "verb" if ph==v.i else "elsewhere"
            P[key,w,c]+=1/3; P[key,w,"n"]+=1/3
keys=sorted({k for k,_ in T},key=lambda k:-(T[k,"noun"]+T[k,"verb"]))
print(f"{'noun relation, case of d, d before/after noun, distance':58s} {'train n':>7s} {'% to noun':>9s} | dev: gold noun -> parser noun/verb/else | gold verb -> parser noun/verb/else")
for k in keys[:14]:
    m=T[k,"noun"]+T[k,"verb"]
    f=lambda w:"%3.0f/%3.0f/%3.0f of %3.0f"%tuple([P[k,w,c] for c in("noun","verb","elsewhere")]+[P[k,w,"n"]])
    print(f"{' '.join(k):58s} {m:7d} {100*T[k,'noun']/m:9.1f} | {f('noun'):>22s} | {f('verb'):>22s}")
print("\ntrain: relation of d when on the noun",TR["noun"].most_common(6),"\n       when on the verb",TR["verb"].most_common(8))
