# verb x case -> label evidence PER DEPENDENT READING; nets x cut-offs x weights, dev (or test with a fixed setting)
import sys; sys.path.insert(0,"scripts/sa_joint"); from jm import *; from collections import Counter,defaultdict
import seg_code,spacy; from spacy.tokens import DocBin
torch.set_num_threads(4); sp="dev"; D=load(sp,"rl3_"); lab=D["labels"]; li={l:i for i,l in enumerate(lab)}; LV=D["LV"]; L=len(lab)
lex=pickle.load(open(S+f"/lex_{sp}.pkl","rb"))["s"]; nlp=spacy.blank("xx"); H=defaultdict(Counter);B=defaultdict(Counter)
def key(v): return ("N" if v[0] in("NOUN","PROPN","PRON","ADJ","NUM") else v[0],v[1])
for d in DocBin().from_disk("corpus_sa_mwt_rl3_norm/train.csl_mwt.spacy").get_docs(nlp.vocab):
    for t in d:
        if t.head.i==t.i or t.head.pos_ not in("VERB","ADJ","NOUN"): continue
        k=key((t.pos_,"".join(t.morph.get("Case")))); B[k][li.get(t.dep_,-1)]+=1; H[t.head.lemma_,k][li.get(t.dep_,-1)]+=1
BP={k:(np.array([c[i] for i in range(L)])+.1)/(sum(c.values())+.1*L) for k,c in B.items()}
def table(A): 
    rows=[np.zeros(L)]; ix={}
    for (l,k),c in H.items(): n=sum(c.values()); ix[l,k]=len(rows); rows.append(np.log((np.array([c[i] for i in range(L)])+A*BP[k])/(n+A)/BP[k]))
    return ix,torch.tensor(np.array(rows),dtype=torch.float32)
KV=[key(v) for v in LV]; lm={id(r):o["lem"] for r,o in zip(D["sents"],lex)}
def go(net,items,A,lams,tag,uws=(.5,),bs_=(.6,)):
    ix,tab=table(A); bs=batches(items,4000); ca0={}; eq=[]
    with torch.no_grad():
        for j,bt in enumerate(bs):
            c=collate(bt); ca0[j]=(c,net(c["ids"],c["hs"],c["ds"],c["geo"],c["pi"],c["qd"],c["qh"])); e=[]
            for x in bt:
                l=lm[id(x["r"])]; h=x["h"][x["pi"]]; d=x["d"][x["pi"]]; ids=x["r"]["idx"]
                e+=[0 if hh==0 else ix.get((l[hh-1],KV[ids[dd,q]]),0) for hh,dd,q in zip(h,d,x["qd"])]
            eq.append(torch.tensor(e))
        for lam in lams:
            for b in bs_:
                ca={j:(c,Z+lam/b*tab[eq[j]]) for j,(c,Z) in ca0.items()}
                for uw in uws:
                    r=evaluate(net,items,lab,3,uw,b,cache=ca); print(tag,"A",A,"lam",lam,"uw",uw,"b",b,np.mean(list(r.values()),0).round(2)[:3],[round(float(v[1]),2) for v in r.values()],flush=True)
def getnet(f):
    z=torch.load(f"{S}/{f}.pt",weights_only=False); n=Net(z["voc"],L); n.load_state_dict(z["sd"]); return n.eval(),z["voc"]
if __name__=="__main__":
    n,v=getnet("jn_jktrain_T3_s0"); it=prep(D,v,6,li,.01)
    for A in(5.,20.): go(n,it,A,(.4,.7),"narrow s0")
