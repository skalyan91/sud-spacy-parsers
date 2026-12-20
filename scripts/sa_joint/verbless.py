# which word is the predicate of a verbless sentence? conditional logit/MLP on jackknifed tags; then as a root bonus in the parser
import sys,pickle; sys.path.insert(0,"scripts"); import numpy as np,torch,torch.nn as nn; from collections import Counter
J=sys.argv[1]; torch.set_num_threads(4); T=pickle.load(open(J+"/jktrain.pkl","rb")); LV=T["LV"]
PART={w:k for k,v in dict(hi=("hi","hy"),vai=("vai","vāy","vā"),eva=("eva","evā"),ha=("ha","hā"),ca=("ca","cā"),u=("u","v"),tu=("tu","tv"),na=("na","nā"),atha=("atha","athā"),iti=("iti","ity","itī"),iva=("iva","ivā"),khalu=("khalu",)).items() for w in v}; PI={k:i+2 for i,k in enumerate(sorted(set(PART.values())))}
CV={"":0}; 
def cls(v,grow=True):
    k=(v[0] if v else "")+"|"+(v[1] if v else ""); 
    if grow: CV.setdefault(k,len(CV))
    return CV.get(k,0)
def feats(words,vals,grow=False):
    n=len(words); c=[cls(v,grow) for v in vals]; p=[PI.get(PART.get(w.lower(),""),1) for w in words]; nom=[v[1]=="Nom" for v in vals]; X=[]
    for i in range(n):
        g=lambda a,j,z=0:a[j] if 0<=j<n else z
        agree=sum(nom[j] and j!=i and vals[j][2:4]==vals[i][2:4] for j in range(n))
        X.append([g(c,i+o) for o in(-2,-1,0,1,2,3)]+[g(p,i+o) for o in(-2,-1,0,1,2)]+[min(i,5),min(n-1-i,5),min(sum(nom[:i]),3),min(sum(nom[i+1:]),3),min(agree,2)])
    return X
V=("VERB","AUX"); noverb=lambda vals:not any(v[0] in V for v in vals)
tr=[]
for r in T["sents"]:
    vals=[LV[j] for j in r["idx"][:,0]]
    if noverb(vals) and len(vals)>1: root=[i for i,(h,_) in enumerate(r["hl"]) if h==0]; tr.append((feats(r["words"],vals,True),root[0]))
print("train verbless sentences (as tagged)",len(tr))
class M(nn.Module):
    def __init__(s,nc): super().__init__(); s.c=nn.ModuleList([nn.Embedding(nc,12) for _ in range(6)]); s.p=nn.ModuleList([nn.Embedding(len(PI)+2,6) for _ in range(5)]); s.o=nn.ModuleList([nn.Embedding(6,4) for _ in range(5)]); s.f=nn.Sequential(nn.Dropout(.2),nn.Linear(72+30+20,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
    def forward(s,X): E=[e(X[:,i]) for i,e in enumerate(list(s.c)+list(s.p)+list(s.o))]; return s.f(torch.cat(E,1))[:,0]
def fit(seed=0,ep=12):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); m=M(len(CV)); o=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3); m.train()
    for e in range(ep):
        idx=rng.permutation(len(tr))
        for k in range(0,len(idx),32):
            L=0
            for j in idx[k:k+32]: X,y=tr[j]; L=L-torch.log_softmax(m(torch.tensor(X)),0)[y]
            o.zero_grad(); (L/32).backward(); o.step()
    return m.eval()
ms=[fit(s) for s in range(3)]
def logp(words,vals):
    with torch.no_grad(): return torch.stack([torch.log_softmax(m(torch.tensor(feats(words,vals))),0) for m in ms]).mean(0).numpy()
import seg_code,spacy,train_arcfactored as tra,sud_morph_pair as mp,sud_arcfactored_parser as ap; from sud_cle import mst as m0
add=[None]
def mst1(S):
    if add[0] is not None: S=S.copy(); S[0,1:]+=add[0]
    return m0(S)
ap.mst=mst1; R={}; B={}
for s in range(3):
    nlp=spacy.load(f"training_sa_joint_ev_s{s}_graft"); P=nlp.get_pipe("parser"); G=tra.explode_sentences(tra.load("sa","dev",nlp)); D=[]
    for g in G:
        d=tra.input_doc(nlp,g,["NORM","Compound"])
        for q in("tok2vec","tagger","morphologizer","lemmatizer"): d=nlp.get_pipe(q)(d)
        vals=[tuple(v) for v in mp.token_values(d)]; D.append((d,logp([t.text for t in d],vals) if len(d)>1 and noverb(vals) else None))
    acc=[int(lp.argmax()==g[:].root.i) for g,(d,lp) in zip(G,D) if lp is not None]; 
    for w in(0,.25,.5,1.,1.5,2.):
        n=u=l=0; c=Counter()
        for g,(d0,lp) in zip(G,D):
            add[0]=None if lp is None or not w else w*(lp-lp.max()); d=P(d0.copy())
            for a,t in zip(d,g): n+=1; h=a.head.i==t.head.i; u+=h; l+=h and a.dep_==t.dep_
            if lp is not None: k="hi/vai" if any(PART.get(t.text.lower()) in("hi","vai") for t in g) else "other"; c[k,"n"]+=1; c[k,"ok"]+=[t.i for t in d if t.head.i==t.i]==[g[:].root.i]
        R.setdefault(w,[]).append((100*u/n,100*l/n,100*c["hi/vai","ok"]/c["hi/vai","n"],100*c["other","ok"]/c["other","n"]))
    if s==0: print("dev verbless (as tagged)",len(acc),"small model alone picks the gold root %.1f%%"%(100*np.mean(acc)),dict(c))
for w,v in R.items(): print("w",w,"UAS %.2f LAS %.2f | root right: hi/vai %.1f%%, other verbless %.1f%%"%tuple(np.mean(v,0)),[round(x[1],2) for x in v])
