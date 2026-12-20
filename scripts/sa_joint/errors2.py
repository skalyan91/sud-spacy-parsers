import pickle,sys,random,re; sys.path.insert(0,"scripts"); from collections import Counter,defaultdict
import seg_code,spacy; from spacy.tokens import DocBin; import sud_morph_pair as mp
J=sys.argv[1]; O=pickle.load(open(J+"/pred_dev.pkl","rb")); S=range(3); nlp=spacy.blank("xx"); CI=mp.FEATS.index("Case")
tr=[d for d in DocBin().from_disk("corpus_sa_mwt_rl3_norm/train.csl_mwt.spacy").get_docs(nlp.vocab)]; T=[t for d in tr for t in d]; print("train tokens",len(T))
b=lambda l:l.split("@")[0]
# annotation consistency: ADJ/NOUN by lemma
L=defaultdict(Counter)
for t in T: L[t.lemma_][t.pos_]+=1
an={l:c for l,c in L.items() if c["ADJ"]+c["NOUN"]>=5}; mixed={l for l,c in an.items() if min(c["ADJ"],c["NOUN"])>=.1*(c["ADJ"]+c["NOUN"])}
print("lemmas >=5 ADJ+NOUN",len(an),"mixed >=10%",len(mixed)); q=Counter(); ex=Counter()
for o in O:
    for i,g in enumerate(o["gv"]):
        p=o["rd"][0][i]
        if {g[0],p[0]}=={"ADJ","NOUN"}:
            l=o["lem"][i]; k="mixed lemma" if l in mixed else "consistent lemma" if l in an else "rare/unseen lemma"; q[k]+=1; 
            if k=="mixed lemma": ex[l,L[l]["ADJ"],L[l]["NOUN"]]+=1
            if k=="consistent lemma": q["  consistent, gold = majority" if L[l][g[0]]>=L[l][p[0]] else "  consistent, gold = minority"]+=1
print(q,ex.most_common(15))
# obliques: gold label by case, bare udep vs subtype
tab=defaultdict(Counter)
for t in T:
    if b(t.dep_) in("udep","mod","comp:obl") and t.pos_ in("NOUN","PRON","PROPN","ADJ") and t.morph.get("Case"): tab[t.morph.get("Case")[0]][t.dep_]+=1
for c in("Ins","Loc","Abl","Dat","Gen","Acc"): n=sum(tab[c].values()); print(c,n,[(l,round(100*v/n)) for l,v in tab[c].most_common(6)])
# ins: same lemma+head lemma, both labels?
P=defaultdict(Counter)
for t in T:
    if t.dep_ in("udep","mod@instr") and t.morph.get("Case")==["Ins"]: P[t.lemma_,t.head.lemma_][t.dep_]+=1
R=[c for c in P.values() if sum(c.values())>1]; print("Ins (dep,head) lemma pairs seen 2+",len(R),"with both labels",sum(len(c)==2 for c in R))
# dev errors udep/mod@instr pos of head
V=Counter()
for o in O:
    for i,(h,l) in enumerate(o["hl"]):
        if b(l)=="udep" :
            p=o["jo"][0]; V[l,"head ok" if p[0][i]==h else "head bad",p[1][i]]+=1
print("gold udep ->",V.most_common(14))
# by text
meta=[];cur={}
for line in open("assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-dev.relabeled_rules.conllu"):
    if line.startswith("# "): k,_,v=line[2:].strip().partition(" = "); cur[k]=v
    elif not line.strip() and cur: meta.append(cur);cur={}
print(len(meta),len(O))
if len(meta)==len(O):
  for key in("citation_text","layer"):
    W=defaultdict(lambda:[0,0,0,0])
    for m,o in zip(meta,O):
        w=W[m.get(key)]; 
        for i,(h,l) in enumerate(o["hl"]):
            for s in S: w[0]+=1; w[1]+=o["sc"][s][0][i]==h and o["sc"][s][1][i]==l; w[2]+=o["jo"][s][0][i]==h and o["jo"][s][1][i]==l; w[3]+=o["rd"][s][i]==o["gv"][i]
    for k,w in sorted(W.items(),key=lambda z:-z[1][0])[:14]: print(key,k,w[0]//3,"sc %.1f joint %.1f morph %.1f"%tuple(100*x/w[0] for x in w[1:]))
# what wrong attachments are, by gold label and type; subject of which
def anc(H,i):
    r=[];x=i+1
    while H[x-1] and len(r)<200: x=H[x-1]; r.append(x)
    return r
W=Counter()
for o in O:
    H=[h for h,_ in o["hl"]]
    for i,(h,l) in enumerate(o["hl"]):
        for s in S:
            p=o["jo"][s][0][i]
            if p==h: continue
            k="gold root" if not h else "made root" if not p else "reversed/descendant" if i+1 in anc(H,p-1) else "higher" if p in anc(H,i) else "sibling" if H[p-1]==h else "other"
            W[k,b(l),o["jo"][s][1][i]]+=1
for k in("higher","sibling","reversed/descendant","made root"): print(k,[(a[1]+">"+a[2],v//3) for a,v in W.most_common(400) if a[0]==k][:9])
random.seed(4); A=[(o,m) for o,m in zip(O,meta) if 5<=len(o["hl"])<=10 and sum(a!=g[0] or l!=g[1] for a,l,g in zip(*o["jo"][0],o["hl"]))>=2]
for o,m in random.sample(A,16):
    print("\n",m.get("citation_text"),m.get("citation_chapter"),"|"," ".join(o["words"]))
    for i,(h,l) in enumerate(o["hl"]):
        ph,pl=o["jo"][0][0][i],o["jo"][0][1][i]
        if ph!=h or pl!=l:
            w=lambda x:o["words"][x-1] if x else "ROOT"; g,r=o["gv"][i],o["rd"][0][i]; print("   ",o["words"][i],"gold",w(h),l,"| pred",w(ph),pl,"" if g==r else "| MORPH "+"/".join(x for x in g if x)+" -> "+"/".join(x for x in r if x))
