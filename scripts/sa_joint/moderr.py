"""moderr.py D9DIR : `mod` attachment errors of the current best setup on dev single sentences, three seeds: kinds, and examples wrong the same way on every seed"""
import sys,pickle,random; from collections import Counter,defaultdict
R=[[o for o in pickle.load(open(f"{sys.argv[1]}/d9_{s}.pkl","rb")) if o["kind"]=="single"] for s in range(3)]
b=lambda l:l.split("@")[0]; pos=lambda l:l.split("|")[0]; V=("VERB","AUX")
def feat(l,f):
    for x in l.split("|")[1:]:
        if x.startswith(f+"="): return x.split("=")[1]
    return ""
def cls(l):
    p=pos(l)
    if p in V: return "verb/participle" if feat(l,"VerbForm") in("Part",) else "verb"
    if p in("NOUN","PROPN","PRON","ADJ","DET","NUM"): return "nominal"
    return "other"
def agree(a,c): return all(feat(a,f) and feat(a,f)==feat(c,f) for f in("Case","Number","Gender"))
K=Counter(); n=0; ex=defaultdict(list)
for k,o in enumerate(R[0]):
    for i,(h,l) in enumerate(o["hl"]):
        if b(l)!="mod" or not h: continue
        n+=1; P=[R[s][k]["p"][i] for s in range(3)]
        if all(p[0]==h for p in P): continue
        if not(P[0]==P[1]==P[2]): K["head wrong, seeds differ"]+=1; continue
        ph=P[0][0]; g=o["gl"]; d=g[i]; gh=g[h-1]; pp=g[ph-1] if ph else "ROOT"
        kind=f"{cls(gh)} -> {'ROOT' if not ph else cls(pp)}"
        dk=("agreeing " if pos(d) in("ADJ","DET","NOUN","PRON","NUM") and agree(d,gh) else "")+(pos(d)+" "+feat(d,"Case")).strip()
        K[kind]+=1; ex[kind].append((k,i,h,ph,dk))
print("mod tokens with a head:",n); print([(x,v,f"{100*v/n:.1f}%") for x,v in K.most_common()])
for kind in ("nominal -> verb","verb -> nominal","nominal -> nominal","verb -> verb"):
    print(f"\n#### {kind}  (dependent kinds:",Counter(e[4] for e in ex[kind]).most_common(6),")")
    random.seed(1)
    for k,i,h,ph,dk in random.sample(ex[kind],min(6,len(ex[kind]))):
        o=R[0][k]; w=o["words"]
        def tag(j): return f"{w[j]}/{pos(o['gl'][j])}{'.'+feat(o['gl'][j],'Case') if feat(o['gl'][j],'Case') else ''}"
        s=" ".join(("[["+w[j]+"]]" if j==i else "<"+w[j]+">" if j==h-1 else "{"+w[j]+"}" if j==ph-1 else w[j]) for j in range(len(w)))
        print(f"- {s}\n    {tag(i)} {o['hl'][i][1]}: gold head {tag(h-1)}, parser {tag(ph-1) if ph else 'ROOT'} ({o['p'][i][1]})   [{o['pr'][i]}]")
