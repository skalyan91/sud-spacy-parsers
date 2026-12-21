"""cbclf.py JOINTDIR OUT.pt [--epochs E --seed S --fold F --folds JSON] : clause-boundary classifier for sa. For each gap between two tokens of a run of
1-5 consecutive sentences: 0 none, 1 clause boundary inside a sentence, 2 sentence boundary. Inputs: hashed NORM and lemma,
the tagger's reading (held-out fold tags for train: nt.tags.pkl), Compound, marks (dropped on a share of training runs).
Scored on dev: single sentences, and runs of 5 with and without marks."""
import sys,pickle,argparse,random,zlib,numpy as np,torch,torch.nn as nn; sys.path[:0]=["scripts","scripts/sa_joint"]
import seg_code,spacy,train_arcfactored as tr,clauses as CL
a=argparse.ArgumentParser(); a.add_argument("J"); a.add_argument("out"); a.add_argument("--epochs",type=int,default=8); a.add_argument("--seed",type=int,default=0)
a.add_argument("--hidden",type=int,default=256); a.add_argument("--drop-marks",type=float,default=0.3); a.add_argument("--tags",default="nt.tags.pkl"); a.add_argument("--fold",type=int,default=-1); a.add_argument("--folds",default=""); a=a.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed); np.random.seed(a.seed)
D=pickle.load(open(f"{a.J}/tag.pkl","rb")); T=pickle.load(open(f"{a.J}/{a.tags}","rb")); nlp=spacy.blank("xx")
def gold(sp):
    S=tr.explode_sentences(tr.load("sa",sp,nlp)); assert len(S)==len(D[sp])
    out=[]
    for s,x,t in zip(S,D[sp],T[sp]):
        H=[0 if w.head.i==w.i else w.head.i+1 for w in s]; L=[w.dep_ for w in s]; R=x["lab"]; Lm=[w.lemma_ for w in s]
        out.append(dict(doc=x["doc"],norm=x["norm"],lem=[l for _,_,l in t],read=[p+"|"+f if f else p for p,f,_ in t],cpd=x["cpd"],marks=x["marks"],b=CL.boundaries(H,L,R,Lm)))
    return out
G={sp:gold(sp) for sp in("train","dev","test")}
if a.fold>=0:                                  # hold out the train documents of one fold (folds.json: fold per train doc)
    import json; F=json.load(open(a.folds)); n0=len(G["train"]); G["train"]=[s for s in G["train"] if F[s["doc"]]!=a.fold]; print("fold",a.fold,"train sentences",len(G["train"]),"of",n0,flush=True)
from cbmodel import NB,hid,Net
RV={r:i+1 for i,r in enumerate(sorted({r for s in G["train"] for r in s["read"]}))}
def run(sents,marks=True):
    """tensor inputs and gap labels for consecutive sentences"""
    w=[x for s in sents for x in s["norm"]]; l=[x for s in sents for x in s["lem"]]; r=[x for s in sents for x in s["read"]]; c=[x for s in sents for x in s["cpd"]]
    m=[x for s in sents for x in s["marks"]] if marks else [0]*len(w); y=[]
    for k,s in enumerate(sents):
        y+= [1 if b else 0 for b in s["b"]]
        if k<len(sents)-1: y.append(2)
    return dict(h=np.array([[hid(x,0),hid(x,1),hid(x[-3:],2),hid(z,3)] for x,z in zip(w,l)]),r=np.array([RV.get(x,0) for x in r]),c=np.array(c,int),m=np.array(m),y=np.array(y))
def runs(sp,sizes,seed):
    rng=random.Random(seed); by={}
    for s in G[sp]: by.setdefault(s["doc"],[]).append(s)
    out=[]
    for d,ss in by.items():
        i=0
        while i<len(ss):
            z=rng.choice(sizes); out.append(ss[i:i+z]); i+=z
    return out
def T_(x): return {k:torch.tensor(v)[None] for k,v in x.items() if k!="y"}
net=Net(a.hidden,len(RV)); opt=torch.optim.Adam(net.parameters(),1e-3); w=torch.tensor([1.,2.,2.])
def score(items):
    net.eval(); c=np.zeros((3,3))
    with torch.no_grad():
        for x in items:
            if len(x["y"])==0: continue
            p=net(T_(x))[0].argmax(-1).numpy()
            for g,q in zip(x["y"],p): c[g,q]+=1
    net.train(); f=lambda k:(c[k,k]/max(c[:,k].sum(),1),c[k,k]/max(c[k].sum(),1))
    return {nm:tuple(round(100*v,1) for v in (*f(k),2*f(k)[0]*f(k)[1]/max(f(k)[0]+f(k)[1],1e-9))) for k,nm in((1,"clause P/R/F"),(2,"sentence P/R/F")) if c[k].sum()}
dev1=[run([s]) for s in G["dev"]]; dev5=runs("dev",[5],0); dev5m=[run(r) for r in dev5]; dev5n=[run(r,False) for r in dev5]
best=-1
for ep in range(a.epochs):
    items=runs("train",[1,1,2,3,4,5],a.seed*100+ep); random.shuffle(items); tot=0
    for k,r in enumerate(items):
        x=run(r,random.random()>a.drop_marks)
        if len(x["y"])==0: continue
        loss=nn.functional.cross_entropy(net(T_(x))[0],torch.tensor(x["y"]),weight=w); opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item()
    s1,s5,s5n=score(dev1),score(dev5m),score(dev5n); key=s1["clause P/R/F"][2]+s5n["sentence P/R/F"][2]
    print(f"ep{ep} loss {tot/len(items):.4f} | single {s1} | runs of 5 {s5} | runs, no marks {s5n}",flush=True)
    if key>best: best=key; torch.save(dict(sd=net.state_dict(),RV=RV,H=a.hidden),a.out)
print("best",best)
