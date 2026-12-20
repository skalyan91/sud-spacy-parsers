import sys,pickle; sys.path.insert(0,"scripts"); from collections import Counter,defaultdict; import seg_code,spacy; from spacy.tokens import DocBin
O=pickle.load(open(sys.argv[1]+"/pred_dev.pkl","rb")); S=range(3); b=lambda l:l.split("@")[0]; nlp=spacy.blank("xx")
A={f:[s for d in DocBin().from_disk(f"corpus_sa_mwt_rl4_norm/{f}.spacy").get_docs(nlp.vocab) for s in d.sents] for f in("train.csl_mwt","sa_vedic-sud-dev.csl_mwt")}; T,D=A.values()
print("== the same text annotated twice")
tree=lambda s:[(t.head.i-s.start,t.dep_) for t in s]; pos=lambda s:[(t.pos_,str(t.morph)) for t in s]
g=defaultdict(list); [g[tuple(t.norm_ for t in s)].append(("T",s)) for s in T]; [g[tuple(t.norm_ for t in s)].append(("D",k)) for k,s in enumerate(D)]
for lo,hi in((3,5),(6,99)):
    c=Counter()
    for w,v in g.items():
        if not lo<=len(w)<=hi: continue
        tr=[x for k,x in v if k=="T"]
        for k,x in v:
            if k!="D" or not tr: continue
            c["s"]+=1; o=O[x]; G=tree(D[x]); M=[tree(t) for t in tr]
            for i in range(len(w)):
                c["n"]+=1; c["h"]+=sum(m[i][0]==G[i][0] for m in M)/len(M); c["l"]+=sum(m[i]==G[i] for m in M)/len(M)
                c["p"]+=sum(pos(t)[i]==pos(D[x])[i] for t in tr)/len(tr); c["pl"]+=sum(o["jo"][s][0][i]==o["hl"][i][0] and o["jo"][s][1][i]==o["hl"][i][1] for s in S)/3
    print(f"len {lo}-{hi}: {c['s']} dev sentences also in train, {c['n']} tokens: annotators agree head {100*c['h']/c['n']:.1f} head+label {100*c['l']/c['n']:.1f} morph {100*c['p']/c['n']:.1f} | parser LAS {100*c['pl']/c['n']:.1f}")
c=Counter()
for w,v in g.items():
    tr=[x for k,x in v if k=="T"]
    if len(w)<6 or len(tr)<2: continue
    c["groups"]+=1
    for x in tr[1:6]:
        for a,e in zip(tree(tr[0]),tree(x)): c["n"]+=1; c["h"]+=a[0]==e[0]; c["l"]+=a==e
print("within train, len 6+:",c["groups"],"groups; agree head %.1f head+label %.1f"%(100*c["h"]/c["n"],100*c["l"]/c["n"]))
print("\n== particles: is the particle wrong, or the clause around it?")
for w in("vai","ca","atha","hi","eva","ha","na","yat"):
    c=Counter()
    for o in O:
        H=[h for h,_ in o["hl"]]
        for i,x in enumerate(o["lem"]):
            if x!=w: continue
            for s in S:
                P=o["jo"][s][0]; c["n"]+=1
                if P[i]==H[i]: c["head right"]+=1; continue
                h=H[i]
                # same attachment rule (same RELATIVE position: clause head of the predicted tree that covers the gold head)?
                if h and P[i] and (P[h-1]==P[i] or P[P[i]-1]==h): c["particle goes to the predicted/gold head of the other word (clause head mistaken)"]+=1
                elif abs(P[i]-i-1)==1 or (h and abs(h-i-1)==1): c["next to it vs clause"]+=1
                else: c["other"]+=1
    n=c.pop("n"); print(w,n//3,{k:round(100*v/n) for k,v in c.most_common()})
tc=Counter((("prev" if t.head.i==t.i-1 else "next" if t.head.i==t.i+1 else "far"),t.head.pos_ in("VERB","AUX")) for s in T for t in s if t.lemma_=="vai"); print("train vai head:",tc.most_common())
print("\n== yat: label by gold, and what its clause looks like"); print(Counter(l for o in O for w,(h,l) in zip(o["lem"],o["hl"]) if w=="yat").most_common(12)); y=Counter(); M=Counter()
for s in T:
    for t in s:
        if t.lemma_=="yat": y[t.dep_]+=1
print("train",y.most_common(14))
print("\n== mantras: chained by flat or parsed?")
def quotes(sents):
    for k,s in enumerate(sents):
        for q in s:
            if q.lemma_!="iti": continue
            cs=[x for x in q.lefts if x.dep_=="comp:obj"]
            if cs:
                sub=[t for t in cs[-1].subtree]
                if len(sub)>=3: yield k,q,cs[-1],sub
meta=[];cur={}
def metas(f):
    out=[];cur={}
    for line in open(f):
        if line.startswith("# "): k,_,v=line[2:].strip().partition(" = "); cur[k]=v
        elif not line.strip() and cur: out.append(cur);cur={}
    return out
MT=metas("assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-train.relabeled_rules.conllu"); MD=metas("assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-dev.relabeled_rules.conllu")
F=defaultdict(Counter); wh=Counter()
for k,q,c,sub in quotes(T):
    if k<len(MT): F[MT[k].get("citation_text")]["flat" if sum(t.dep_=="flat" for t in sub)>=.5*(len(sub)-1) else "parsed"]+=1
tot=Counter(); [tot.update(v) for v in F.values()]; print("train quotations of 3+ words",dict(tot)); print([(k,v["flat"],v["parsed"]) for k,v in sorted(F.items(),key=lambda z:-sum(z[1].values()))[:16]])
c=Counter(); lc=defaultdict(lambda:[0,0])
for k,q,h,sub in quotes(D):
    off=D[k].start; I=[t.i-off for t in sub if t.i!=h.i]; G="flat" if sum(t.dep_=="flat" for t in sub)>=.5*len(I) else "parsed"
    maj=F[MD[k]["citation_text"]]; c["majority of the text right"]+=(G=="flat")==(maj["flat"]>maj["parsed"]); c["q"]+=1
    for s in S:
        Pn=sum(O[k]["jo"][s][1][i]=="flat" for i in I); p="flat" if Pn>=.5*len(I) else "parsed" if Pn==0 else "mixed"; c[G+" -> "+p]+=1
        ok=sum(O[k]["jo"][s][0][i]==O[k]["hl"][i][0] and O[k]["jo"][s][1][i]==O[k]["hl"][i][1] for i in I); t=lc[G+" -> "+p]; t[0]+=len(I); t[1]+=ok
print(dict(c)); print({k:(v[0]//3,round(100*v[1]/v[0],1)) for k,v in lc.items()})
