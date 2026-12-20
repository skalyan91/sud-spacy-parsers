import sys; sys.path.insert(0,"scripts/sa_joint"); from verb_evidence import *
_,Lm=pickle.load(open(S+"/lexicon.pkl","rb")); P=Counter(); [P.update(c) for c in Lm.values()]; T_=sum(P.values()); LP={k:v/T_ for k,v in P.items()}
def pmi(l,pos):
    c=Lm.get(l); q=max(LP.get(pos,1e-6),1e-6); return 0. if c is None else math.log((c.get(pos,0)+3*q)/(sum(c.values())+3)/q)
for r,o in zip(D["sents"],lex): r["pm"]=np.array([[pmi(o["lem"][i],LV[j][0]) for j in r["idx"][i]] for i in range(len(r["idx"]))])
def lemma(items,K,lam):
    for x in items: k=x["lp"]>-1e3; x["lp"]=np.where(k,x["lp"]+2*lam*x["r"]["pm"][:,:K],x["lp"]).astype("float32")
    return items
for s in range(3):
    n,v=getnet(f"jn_jktrain_T3_s{s}"); go(n,prep(D,v,6,li,.01),5.,(0.,.5),f"narrow s{s}")
    n,v=getnet(f"jw_s{s}"); go(n,prep(D,v,10,li,.003),5.,(0.,.5),f"wide   s{s}"); go(n,lemma(prep(D,v,10,li,.003),10,.15),5.,(.5,),f"wide+lemma.15 s{s}")
