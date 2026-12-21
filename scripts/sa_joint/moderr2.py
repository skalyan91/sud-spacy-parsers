"""moderr2.py D9DIR : `mod` dependents on dev single sentences by kind of dependent, with head accuracy and where the wrong head goes (tokens per seed)"""
import sys,pickle; from collections import Counter,defaultdict
R=[[o for o in pickle.load(open(f"{sys.argv[1]}/d9_{s}.pkl","rb")) if o["kind"]=="single"] for s in range(3)]
b=lambda l:l.split("@")[0]; pos=lambda l:l.split("|")[0]; V=("VERB","AUX")
def feat(l,f):
    for x in l.split("|")[1:]:
        if x.startswith(f+"="): return x.split("=")[1]
    return ""
def agree(a,c): return all(feat(a,f) and feat(a,f)==feat(c,f) for f in("Case","Number","Gender"))
def dkind(o,i):
    l=o["hl"][i][1]; d=o["gl"][i]; p=pos(d); sub=l.split("@")[1] if "@" in l else ""
    if sub in("relcl","tcl","ccomp","cond","lcl","crel","concess","cl","dpct","tcl"): return "clause: @"+sub
    if p in("ADV","PART","SCONJ","CCONJ","ADP","INTJ") or (p in("ADV",) ): return "adverb/particle"
    if feat(d,"VerbForm")=="Conv": return "absolutive"
    if feat(d,"VerbForm")=="Part": return "participle, agrees w/ gold head" if agree(d,o["gl"][o["hl"][i][0]-1]) else "participle, other"
    if feat(d,"Case")=="Gen": return "genitive"
    if p in("ADJ","DET","NUM","PRON","NOUN","PROPN") and feat(d,"Case") and agree(d,o["gl"][o["hl"][i][0]-1]): return "agreeing nominal"
    if feat(d,"Case"): return "case nominal: "+feat(d,"Case")
    return "other ("+p+")"
def hk(o,j): 
    if j==0: return "ROOT"
    l=o["gl"][j-1]; return "verb" if pos(l) in V else "nominal" if pos(l) in("NOUN","PROPN","PRON","ADJ","DET","NUM") else "other"
T=defaultdict(Counter)
for s in range(3):
    for o in R[s]:
        for i,(h,l) in enumerate(o["hl"]):
            if b(l)!="mod" or not h: continue
            k=dkind(o,i); ph,pl=o["p"][i]; t=T[k]; t["n"]+=1; t["head right"]+=ph==h; t["LAS"]+=ph==h and pl==l
            if ph!=h:
                H=[x for x,_ in o["hl"]]
                rel="gold grandparent" if H[h-1]==ph else "sister" if ph and H[ph-1]==h else "own dependent" if ph and H[ph-1]==i+1 else "elsewhere"
                t[f"{hk(o,h)}->{hk(o,ph)}"]+=1; t["w:"+rel]+=1
tot=sum(t["n"]-t["LAS"] for t in T.values())
for k,t in sorted(T.items(),key=lambda z:-(z[1]["n"]-z[1]["LAS"])):
    e=t["n"]-t["head right"]
    tops=sorted(((x,v) for x,v in t.items() if "->" in x),key=lambda z:-z[1])[:3]; w=sorted(((x[2:],v) for x,v in t.items() if x.startswith("w:")),key=lambda z:-z[1])
    print(f"{k:34s} n {t['n']//3:5d}  UAS {100*t['head right']/t['n']:5.1f}  LAS {100*t['LAS']/t['n']:5.1f}  % of mod errors {100*(t['n']-t['LAS'])/tot:5.1f} | wrong head: "+", ".join(f"{x} {100*v/max(e,1):.0f}%" for x,v in tops)+" | "+", ".join(f"{x} {100*v/max(e,1):.0f}%" for x,v in w))
