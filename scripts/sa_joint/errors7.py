"""errors7.py D7DIR : dev error analysis of the new setup (dump7.py, three seeds); 'p' = predicted readings, 'g' = gold readings given"""
import sys,pickle; from collections import Counter,defaultdict
R=[pickle.load(open(f"{sys.argv[1]}/d7_{s}.pkl","rb")) for s in range(3)]; S=range(3); n_tok=sum(len(o["words"]) for o in R[0])
b=lambda l:l.split("@")[0]; V=("VERB","AUX")
def feat(l,f):
    for x in l.split("|")[1:]:
        if x.startswith(f+"="): return x.split("=")[1]
    return ""
pos=lambda l:l.split("|")[0]
def P(x,n): return f"{100*x/n:.1f}"
print("== overall"); c=Counter()
for s in S:
    for o in R[s]:
        for i,(h,l) in enumerate(o["hl"]):
            for a in"pg":
                ph,pl=o[a][i]; c[a,"head wrong" if ph!=h else "label only" if pl!=l else "right"]+=1
                c[a,"subtype only"]+= ph==h and pl!=l and b(pl)==b(l)
            pr=o["p"][i]==(h,l); gr=o["g"][i]==(h,l); c["fixed by gold readings"]+=gr and not pr; c["broken by gold readings"]+=pr and not gr
N=3*n_tok
for a in"pg": print("predicted readings" if a=="p" else "gold readings     ",{k:P(c[a,k],N) for k in("right","label only","head wrong","subtype only")})
print("fixed by gold readings",P(c["fixed by gold readings"],N),"broken",P(c["broken by gold readings"],N))
# per token over seeds
def tokens():
    for k,o in enumerate(R[0]):
        for i in range(len(o["words"])): yield k,i,o
def acc(k,i,a): o=R[0][k]; return sum(R[s][k][a][i]==o["hl"][i] for s in S)/3
def uacc(k,i,a): o=R[0][k]; return sum(R[s][k][a][i][0]==o["hl"][i][0] for s in S)/3
err_total=sum(1-acc(k,i,"p") for k,i,o in tokens())
def table(title,key):
    print("\n== "+title); T=defaultdict(lambda:[0,0,0,0])
    for k,i,o in tokens():
        for kk in key(k,i,o) or ():
            t=T[kk]; t[0]+=1; t[1]+=uacc(k,i,"p"); t[2]+=acc(k,i,"p"); t[3]+=acc(k,i,"g")
    print(f"{'':34s} {'n':>6s} {'UAS':>5s} {'LAS':>5s} {'LAS gold rd':>11s} {'% of errors':>11s} {'of which morph':>14s}")
    for kk,t in sorted(T.items(),key=lambda z:-(z[1][0]-z[1][2])):
        if t[0]<40: continue
        e=t[0]-t[2]; print(f"{kk:34s} {t[0]:6d} {P(t[1],t[0]):>5s} {P(t[2],t[0]):>5s} {P(t[3],t[0]):>11s} {P(e,err_total):>11s} {P(t[3]-t[2],max(e,1e-9)):>14s}")
table("by gold relation (subtype dropped; iti apart)",lambda k,i,o:["(iti)" if o["lem"][i]=="iti" else b(o["hl"][i][1])])
def constr(k,i,o):
    h,l=o["hl"][i]; g=o["gl"]; hp=pos(g[h-1]) if h else ""; out=[]
    if b(l)=="subj": out.append("subject of a verb" if hp in V else "subject of a nominal predicate")
    if h==0: out.append("root, verb" if pos(g[i]) in V else "root, not a verb")
    if feat(g[i],"VerbForm")=="Part": out.append("participle")
    if l.startswith("conj"):
        out.append("conj, with a conjunction" if any(hh==i+1 and b(ll)=="cc" for hh,ll in o["hl"]) or any(hh==h and b(ll)=="cc" for hh,ll in o["hl"]) else "conj, no conjunction")
    if b(l)=="mod" and feat(g[i],"Case"): out.append(f"mod, {feat(g[i],'Case')}")
    if b(l)=="mod" and pos(g[i]) in("ADJ","NOUN","PROPN","PRON","DET") and not feat(g[i],"Case"): out.append("mod, nominal without case")
    if b(l) in("comp:obj","comp:obl") and feat(g[i],"Case"): out.append(f"{b(l)}, {feat(g[i],'Case')}")
    if pos(g[i]) in("ADV","PART","SCONJ","CCONJ") and o["lem"][i]!="iti": out.append("adverbs and particles")
    if o["lem"][i]=="iti": out.append("iti")
    if b(l)=="parataxis": out.append("parataxis")
    if b(l) in ("comp:pred",): out.append("comp:pred")
    return out
table("by construction",constr)
table("by sentence length",lambda k,i,o:[("1-5" if len(o["words"])<=5 else "6-10" if len(o["words"])<=10 else "11-20" if len(o["words"])<=20 else "21+")+" words"])
print("\n== head errors: where the wrong head is, relative to the gold tree")
def ch(o,x):
    # clause head in the gold tree: nearest verb/aux or root at or above x (1-based)
    seen=0
    while x and pos(o["gl"][x-1]) not in V and o["hl"][x-1][0] and seen<99: x=o["hl"][x-1][0]; seen+=1
    return x
W=Counter(); D=defaultdict(lambda:[0,0]); n=0; Wg=Counter()
for s in S:
    for k,o in enumerate(R[s]):
        H=[h for h,_ in o["hl"]]
        for i,h in enumerate(H):
            dist="1" if abs(h-i-1)==1 else "2-3" if abs(h-i-1)<=3 else "4-7" if abs(h-i-1)<=7 else "8+"
            if h: t=D["gold arc length "+dist]; t[0]+=1; t[1]+=o["p"][i][0]==h
            for a,C in(("p",W),("g",Wg)):
                ph=o[a][i][0]
                if ph==h: continue
                if a=="p": n+=1
                if ph==0: C["made a root"]+=1
                elif h==0: C["gold root, given a head"]+=1
                elif h and H[h-1]==ph: C["gold grandparent"]+=1
                elif H[ph-1]==h: C["a sister of it (a child of the gold head)"]+=1
                elif H[ph-1]==i+1: C["its own dependent (arc reversed)"]+=1
                elif ch(o,ph)==ch(o,h): C["elsewhere in the same clause"]+=1
                else: C["in another clause"]+=1
print("predicted readings:",{k:P(v,n) for k,v in W.most_common()}); m=sum(Wg.values()); print("gold readings:     ",{k:P(v,m) for k,v in Wg.most_common()}, "head errors left",P(m,n))
print("UAS by gold arc length:",{k:(v[0]//3,P(v[1],v[0])) for k,v in sorted(D.items())})
print("\n== roots"); RT=defaultdict(lambda:[0,0,0]); RW=Counter()
for s in S:
    for o in R[s]:
        g={i for i,(h,_) in enumerate(o["hl"]) if h==0}; r={i for i,(h,_) in enumerate(o["p"]) if h==0}
        k="right" if r==g else "too many" if g<r else "too few" if r<g else "wrong word"
        t=RT[k]; t[0]+=1; t[1]+=len(o["words"]); t[2]+=sum(a==b_ for a,b_ in zip(o["p"],o["hl"]))
        if k=="wrong word":
            for i in g-r: RW["gold root "+pos(o["gl"][i])+" -> "+",".join(sorted(pos(o["gl"][j]) for j in r-g))]+=1
ns=sum(t[0] for t in RT.values()); print({k:(P(t[0],ns)+"% of sentences",P(t[1],3*n_tok)+"% of tokens","LAS "+P(t[2],t[1])) for k,t in RT.items()}); print("wrong root:",[(k,round(v/3)) for k,v in RW.most_common(8)])
print("\n== right head, wrong relation (base relation; tokens per seed)"); L=Counter(); Lg=Counter()
for s in S:
    for o in R[s]:
        for i,(h,l) in enumerate(o["hl"]):
            for a,C in(("p",L),("g",Lg)):
                ph,pl=o[a][i]
                if ph==h and b(pl)!=b(l): C[b(l)+" -> "+b(pl)]+=1
print([(k,round(v/3),round(Lg[k]/3)) for k,v in L.most_common(16)],"(pred readings, gold readings)")
print("\n== which reading error goes with an attachment error that gold readings fix (own token / its gold head)"); F=Counter(); nf=0
for s in S:
    for o in R[s]:
        for i,(h,l) in enumerate(o["hl"]):
            if o["p"][i]==(h,l) or o["g"][i]!=(h,l): continue
            nf+=1; own=o["pr"][i]; gl=o["gl"][i]; hd=o["pr"][h-1] if h else None; ghd=o["gl"][h-1] if h else None
            bad=[f for f in("POS","Case","Number","Gender","VerbForm","Tense","Person") if (pos(own) if f=="POS" else feat(own,f))!=(pos(gl) if f=="POS" else feat(gl,f))]
            F["own reading right" if not bad else "own: "+"+".join(bad[:2])]+=1
            if h: F["  (gold head's reading also wrong)"]+= hd!=ghd
print({k:P(v,nf) for k,v in F.most_common(14)},"of",nf//3,"tokens per seed")
print("\n== agreement of the three seeds"); c=Counter()
for k,i,o in tokens():
    P3=[R[s][k]["p"][i] for s in S]; g=o["hl"][i]; w=sum(p!=g for p in P3)
    c[w]+=1
    if w==3: c["same mistake"]+= len(set(P3))==1
print({f"wrong in {w} of 3":P(c[w],n_tok) for w in range(4)},"same mistake in all three:",P(c["same mistake"],c[3]),"% of those")
