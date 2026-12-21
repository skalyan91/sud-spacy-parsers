"""agreepairs.py D7DIR : how the treebank annotates two nearby nominals that agree fully in Case, Number and Gender,
how consistently (by kind of pair, and for the same lemma pair seen again), and where the parser's errors fall"""
import sys,pickle; sys.path.insert(0,"scripts"); import seg_code,spacy,train_arcfactored as tr; from collections import Counter,defaultdict
NOM=("NOUN","PROPN","PRON","ADJ","DET","NUM"); V=("VERB","AUX"); b=lambda l:l.split("@")[0]; nlp=spacy.blank("xx")
def cng(t): return tuple(",".join(t.morph.get(f)) for f in("Case","Number","Gender"))
def pairs(s):
    """(a, b, kind, outcome) for a < b"""
    for a in s:
        if a.pos_ not in NOM or not all(cng(a)): continue
        for c in s[a.i-s.start+1:a.i-s.start+4] if hasattr(s,"start") else s[a.i+1:a.i+4]:
            if c.pos_ not in NOM or cng(c)!=cng(a): continue
            if a.head==c and a!=c: o="left depends on right ("+b(a.dep_)+")"
            elif c.head==a: o="right depends on left ("+b(c.dep_)+")"
            elif a.head==c.head and a.head!=a: o="both on one head ("+("verb" if a.head.pos_ in V else "nominal" if a.head.pos_ in NOM else "other")+")"
            elif a.head.head==c.head or c.head.head==a.head: o="other (one level apart)"
            else: o="other"
            coarse="one on the other" if "depends" in o else "both on a verb" if "verb)" in o else "both on a nominal" if "nominal)" in o else "other"
            gap=c.i-a.i
            kind=f"{a.pos_}+{c.pos_}"+(" adjacent" if gap==1 else " gap")
            yield a,c,kind,o,coarse,(a.lemma_,c.lemma_,cng(a)[0])
TR=tr.explode_sentences(tr.load("sa","train",nlp)); K=defaultdict(Counter); O=Counter(); L=defaultdict(Counter); n=0
for s in TR:
    for a,c,kind,o,coarse,lp in pairs(s): n+=1; O[o]+=1; K[kind][coarse]+=1; L[lp][coarse]+=1
print(n,"agreeing nominal pairs within 3 words in train"); print([(k,v,round(100*v/n,1)) for k,v in O.most_common(12)])
print("\nby kind of pair (share of each annotation):")
for k,c in sorted(K.items(),key=lambda z:-sum(z[1].values()))[:12]:
    m=sum(c.values()); print(f"  {k:26s} {m:5d}",{x:round(100*v/m) for x,v in c.most_common()})
rep=[c for c in L.values() if sum(c.values())>=2]; tot=sum(sum(c.values()) for c in rep); maj=sum(max(c.values()) for c in rep)
mixed=sum(1 for c in rep if len(c)>1)
print(f"\nsame lemma pair, same case, same order, seen 2+ times: {len(rep)} pairs, {tot} tokens; annotated as the majority {100*maj/tot:.1f} %; pairs with more than one annotation {100*mixed/len(rep):.1f} %")
for lp,c in sorted(L.items(),key=lambda z:-sum(z[1].values())):
    if len(c)>1 and sum(c.values())>=6: print("  ",lp,dict(c))
    if sum(c.values())<6: break
# where the parser's errors fall (dev, three seeds): nominal hung on the verb above its noun
R=[pickle.load(open(f"{sys.argv[1]}/d7_{s}.pkl","rb")) for s in range(3)]; DV=tr.explode_sentences(tr.load("sa","dev",nlp)); E=Counter(); EL=Counter(); seen=0; ex=[]
pos=lambda l:l.split("|")[0]
for k,s in enumerate(DV):
    H=[t.head.i if t.head.i!=t.i else -1 for t in s]
    for t in s:
        i=t.i; h=H[i]
        if h<0 or t.pos_ not in NOM or s[h].pos_ not in NOM or H[h]<0 or s[H[h]].pos_ not in V: continue
        if not(all(cng(t)) and cng(t)==cng(s[h])): continue
        wrong=sum(R[x][k]["p"][i][0]==H[h]+1 for x in range(3))
        if not wrong: continue
        a,c=(t,s[h]) if i<h else (s[h],t); kind=f"{a.pos_}+{c.pos_}"+(" adjacent" if c.i-a.i==1 else " gap") if c.i-a.i<=3 else "farther than 3"
        E[kind]+=wrong/3; lp=(a.lemma_,c.lemma_,cng(a)[0])
        if lp in L: seen+=wrong/3; EL[max(L[lp],key=L[lp].get)]+=wrong/3
        if len(ex)<12 and wrong==3: ex.append(" ".join(f"[{w.text}]" if w.i==i else f"<{w.text}>" if w.i==h else w.text for w in s)+" | "+b(t.dep_))
tot=sum(E.values()); print(f"\ndev: agreeing nominal hung on the verb above its noun, per seed: {tot:.0f}",{k:round(v) for k,v in sorted(E.items(),key=lambda z:-z[1])})
print(f"lemma pair seen in train for {seen:.0f}; train majority there:",{k:round(v) for k,v in EL.items()})
print("examples, wrong on all three seeds: [dependent] <gold noun head>"); print("\n".join(ex))
