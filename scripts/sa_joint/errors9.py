"""errors9.py D9DIR CONLLU : dev errors of the current best setup (dump9.py, three seeds) by text and layer, and what joining sentences into runs costs"""
import sys,pickle; from collections import Counter,defaultdict
R=[pickle.load(open(f"{sys.argv[1]}/d9_{s}.pkl","rb")) for s in range(3)]; S=range(3)
meta=[];cur={};seen=False
for l in open(sys.argv[2]):
    l=l.rstrip("\n")
    if l.startswith("# ") and "=" in l: k,v=l[2:].split("=",1); cur.setdefault(k.strip(),v.strip())
    elif not l and cur: meta.append(cur); cur={}
if cur: meta.append(cur)
sing=[o for o in R[0] if o["kind"]=="single"]; assert len(sing)==len(meta),(len(sing),len(meta))
assert all(len(o["words"])>0 for o in sing)
sid={}  # (doc, doc token) -> (sentence no, position)
for n,o in enumerate(sing):
    for i in range(len(o["words"])): sid[o["doc"],o["off"]+i]=(n,i)
b=lambda l:l.split("@")[0]; pos=lambda l:l.split("|")[0]; P=lambda x,n:f"{100*x/max(n,1e-9):.1f}"
def src(n):
    m=meta[n]; return m.get("citation_text","?"), m.get("layer","?")
# per (seed, kind): token key -> right?, head right?, predicted head key
res=defaultdict(dict)
for s in S:
    for o in R[s]:
        for i,((h,l),(ph,pl)) in enumerate(zip(o["hl"],o["p"])):
            key=sid[o["doc"],o["off"]+i]; pk=None if ph==0 else sid[o["doc"],o["off"]+ph-1]
            res[s,o["kind"]][key]=(ph==h and pl==l, ph==h, pk, h==0, pl)
K=("single","runs","runs, no marks"); keys=sorted(set.intersection(*[set(res[s,k]) for s in S for k in K]))
print("== LAS (three-seed mean):",{k:P(sum(v[0] for s in S for v in res[s,k].values()),3*len(keys)) for k in K}, "tokens",len(keys),"sentences",len(sing))
print("\n== by text (citation_text), dev")
T=defaultdict(lambda:Counter())
for (n,i) in keys:
    t=T[src(n)[0]]; t["n"]+=1
    for k in K: t[k]+=sum(res[s,k][n,i][0] for s in S)/3
errs={k:sum(len(keys)-T_ for T_ in [sum(t[k] for t in T.values())]) for k in K}
print(f"{'text':18s} {'tokens':>7s} {'sent':>5s} {'LAS single':>10s} {'LAS runs':>9s} {'no marks':>9s} {'% of errors (single)':>21s} {'% of errors (runs)':>19s}")
ns=Counter(src(n)[0] for n in {k[0] for k in keys})
for x,t in sorted(T.items(),key=lambda z:-(z[1]["n"]-z[1]["single"])):
    print(f"{x:18s} {t['n']:7d} {ns[x]:5d} {P(t['single'],t['n']):>10s} {P(t['runs'],t['n']):>9s} {P(t['runs, no marks'],t['n']):>9s} {P(t['n']-t['single'],errs['single']):>21s} {P(t['n']-t['runs'],errs['runs']):>19s}")
print("\n== by layer")
T=defaultdict(lambda:Counter())
for (n,i) in keys:
    t=T[src(n)[1]]; t["n"]+=1
    for k in K: t[k]+=sum(res[s,k][n,i][0] for s in S)/3
for x,t in sorted(T.items(),key=lambda z:-z[1]["n"]):
    print(f"{x:18s} {t['n']:7d} {P(t['single'],t['n']):>10s} {P(t['runs'],t['n']):>9s} {P(t['runs, no marks'],t['n']):>9s} {P(t['n']-t['single'],errs['single']):>21s}")
for k in ("runs","runs, no marks"):
    print(f"\n== what joining costs: {k} against single sentences (tokens per seed)")
    C=Counter()
    for s in S:
        for key in keys:
            a=res[s,"single"][key]; r=res[s,k][key]
            if a[0]==r[0]: C["same"]+=1; continue
            if r[0]: C["right only in runs"]+=1; continue
            C["wrong only in runs"]+=1; n=key[0]; pk=r[2]
            if pk is None: C["  made a root"]+=1
            elif pk[0]!=n: C["  head in ANOTHER sentence"]+=1
            elif a[3]: C["  gold root given a head in its own sentence"]+=1
            elif not r[1]: C["  other head in its own sentence"]+=1
            else: C["  label only"]+=1
    print({x:round(v/3) for x,v in C.items()})
    # sentence boundaries: per gold sentence, how many predicted roots, and arcs out of the sentence
    B=Counter()
    for s in S:
        by=defaultdict(list)
        for key in keys: by[key[0]].append(res[s,k][key])
        for n,v in by.items():
            roots=sum(x[2] is None for x in v); out=sum(x[2] is not None and x[2][0]!=n for x in v)
            B["one root, nothing leaves" if roots==1 and out==0 else "no root (attached to a neighbour)" if roots==0 else "two or more roots" if out==0 else "a root and arcs leaving"]+=1
    print("gold sentences:",{x:P(v,3*len(sing)) for x,v in B.most_common()})
    # which words carry arcs into another sentence, by gold relation
    X=Counter()
    for s in S:
        for key in keys:
            r=res[s,k][key]
            if r[2] is not None and r[2][0]!=key[0]: o=sing[key[0]]; X["gold root" if o["hl"][key[1]][0]==0 else b(o["hl"][key[1]][1])]+=1
    print("words given a head in another sentence, by gold relation:",[(x,round(v/3)) for x,v in X.most_common(10)])
print("\n== errors by gold relation, runs with marks (subtype dropped)")
T=defaultdict(lambda:[0,0,0,0])
for key in keys:
    o=sing[key[0]]; l="ROOT" if o["hl"][key[1]][0]==0 else b(o["hl"][key[1]][1]); t=T[l]; t[0]+=1
    for j,k in enumerate(K): t[j+1]+=sum(res[s,k][key][0] for s in S)/3
print(f"{'':14s} {'n':>6s} {'single':>7s} {'runs':>6s} {'no marks':>8s} {'% of errors, runs':>18s}")
for l,t in sorted(T.items(),key=lambda z:-(z[1][0]-z[1][2])):
    if t[0]>=40: print(f"{l:14s} {t[0]:6d} {P(t[1],t[0]):>7s} {P(t[2],t[0]):>6s} {P(t[3],t[0]):>8s} {P(t[0]-t[2],errs['runs']):>18s}")
