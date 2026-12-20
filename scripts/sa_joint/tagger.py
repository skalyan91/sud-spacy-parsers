"""tagger.py DATA.pkl OUT.pt [--seed --epochs --hidden --no-dcs --single-head --fold F --limit N]
A sentence-level tagger for sa: hashed padapatha + character convolution over FORM and NORM + vidyut's candidate sets + Compound + marks
-> two-layer BiLSTM -> one softmax over readings and one over lemma scripts. A reading's score is its own vector plus the sum of its
feature values', so rare combinations share strength. The treebank and DCS each have their own output layer over the shared encoder."""
import sys,pickle,argparse,json,time,zlib; sys.path.insert(0,"scripts"); import numpy as np,torch,torch.nn as nn,torch.nn.functional as Fn; from collections import Counter
from sud_analyser_embed import analyse,DEFAULT_VALUES
AF=["Case","Number","Gender","Person"]; NB=sum(len(DEFAULT_VALUES[f])+1 for f in AF); CL=14
ROWS=40000; SPEC=[("n",0,3),("f",0,2),("n",5,2),("f",4,1),("n",3,1)]      # which string, how many final letters (0 = all), how many hashes
dev_="mps" if torch.backends.mps.is_available() else "cpu"
def script(n,l):
    k=0
    while k<min(len(n),len(l)) and n[k]==l[k]: k+=1
    return (len(n)-k,l[k:])
def apply_script(n,s): return (n[:len(n)-s[0]] if s[0] else n)+s[1]
def parts(lab): p,*f=lab.split("|"); return ["POS="+p]+[x for x in f if x]
def bits(w):
    v=np.zeros(NB,"float32"); g=analyse(w,DEFAULT_VALUES,AF); o=0
    for f in AF:
        n=len(DEFAULT_VALUES[f])
        if g.get(f): v[[o+i for i in g[f]]]=1
        else: v[o+n]=1
        o+=n+1
    return v
def hsh(f,n): return [1+zlib.crc32(f"{i}{c}{k}:{(n if c=='n' else f)[-k:]}".encode())%(ROWS-1) for c,k,m in SPEC for i in range(m)]
class Words:
    """per distinct (form, norm): character ids, hashed row, analyser bits"""
    def __init__(s,chars): s.c={c:i+2 for i,c in enumerate(chars)}; s.ix={}; s.ch=[]; s.h=[]; s.b=[]
    def enc(s,w): x=[s.c.get(c,1) for c in w[-CL:]]; return [0]*(CL-len(x))+x
    def get(s,f,n):
        k=(f,n)
        if k not in s.ix: s.ix[k]=len(s.ix); s.ch.append(s.enc(f)+s.enc(n)); s.h.append(hsh(f,n)); s.b.append(bits(n))
        return s.ix[k]
    def tensors(s): return torch.tensor(np.array(s.ch)),torch.tensor(np.array(s.h)),torch.tensor(np.array(s.b))
class Net(nn.Module):
    def __init__(s,nch,F,nscr,hid=256,wd=96,cd=32,ncf=96,two=True,drop=.33):
        super().__init__(); s.two=two; s.cfg=dict(nch=nch,nscr=nscr,hid=hid,wd=wd,cd=cd,ncf=ncf,two=two,drop=drop); s.w=nn.Embedding(ROWS,wd); s.c=nn.Embedding(nch+2,cd,padding_idx=0); s.pos=nn.Parameter(torch.zeros(1,cd,CL))
        s.conv=nn.ModuleList([nn.Conv1d(cd,ncf,k,padding=k//2) for k in(3,5)]); s.end=nn.Linear(cd*5,ncf); s.cp=nn.Embedding(2,8); s.mk=nn.Embedding(16,8)
        s.inp=nn.Linear(wd*len(SPEC)+2*3*ncf+NB+16,hid); s.lstm=nn.LSTM(hid,hid,2,bidirectional=True,batch_first=True,dropout=drop); s.drop=nn.Dropout(drop); s.pre=nn.Linear(2*hid,hid)
        s.register_buffer("F",F); nh=2 if two else 1; s.fv=nn.ModuleList([nn.Linear(hid,F.shape[1]) for _ in range(nh)]); s.own=nn.ModuleList([nn.Linear(hid,F.shape[0]) for _ in range(nh)]); s.lem=nn.ModuleList([nn.Linear(hid,nscr) for _ in range(nh)])
    def word(s,ch):
        out=[]
        for z in(ch[:,:CL],ch[:,CL:]):
            e=s.c(z).transpose(1,2)+s.pos; out+=[torch.relu(c(e)).amax(2) for c in s.conv]+[torch.relu(s.end(e[:,:,-5:].flatten(1)))]
        return torch.cat(out,1)
    def forward(s,ch,h,b,inv,cp,mk,lens,src,wdrop=0.):
        e=s.w(h); g=[]; i=0                        # one summed vector per string; whole-word strings are sometimes hidden in training
        for c,k,m in SPEC:
            z=e[:,i:i+m].sum(1); i+=m
            if wdrop and s.training and not k: z=z*(torch.rand(len(z),1,device=z.device)>wdrop)
            g.append(z)
        x=torch.cat(g+[s.word(ch),b],1).view(*cp.shape,-1); x=torch.cat([x,s.cp(cp),s.mk(mk)],-1); x=s.drop(torch.relu(s.inp(x)))
        x=nn.utils.rnn.pack_padded_sequence(x,lens,batch_first=True,enforce_sorted=False) if dev_=="cpu" else x
        x,_=s.lstm(x); x=nn.utils.rnn.pad_packed_sequence(x,batch_first=True)[0] if dev_=="cpu" else x
        y=s.drop(torch.relu(s.pre(s.drop(x)))); k=src if s.two else 0; return s.fv[k](y)@s.F.T+s.own[k](y),s.lem[k](y)
def mkid(m): p=[3]+list(m[:-1]); return [4*a+(b if i<len(m)-1 else (3 if not b else b)) for i,(a,b) in enumerate(zip(p,m))]
class Data:
    """padded on the right: an LSTM without packing reads the padding in the backward pass, so sentences of equal length are batched."""
    def __init__(s,S,W,li,si,rng=None,join=0.,drop=0.):
        s.items=[]; i=0
        while i<len(S):
            n=1
            if rng is not None and rng.random()<join: n=int(rng.integers(2,6))
            G=S[i:i+n]; G=[g for g in G if g.get("doc")==G[0].get("doc")]; i+=len(G); cat=lambda k:[x for g in G for x in g[k]]
            m=cat("marks") if "marks" in G[0] else [0]*sum(len(g["form"]) for g in G)
            if drop and rng.random()<drop: m=[0]*len(m)
            s.items.append(([W.get(f,n_) for f,n_ in zip(cat("form"),cat("norm"))],[int(x) for x in cat("cpd")],mkid(m),[li.get(x,-100) for x in cat("lab")],[si.get(script(a,b),-100) if a!="_" else -100 for a,b in zip(cat("norm"),cat("lemma"))]))
    def batches(s,tok,rng=None):
        o=np.arange(len(s.items)); L=np.array([len(x[0]) for x in s.items])
        if rng is not None: rng.shuffle(o)
        o=o[np.argsort(L[o],kind="stable")]; B=[]; c=[]
        for i in o:
            if c and (L[i]!=L[c[0]] or len(c)>=max(1,tok//L[i])): B.append(c); c=[]
            c.append(i)
        if c: B.append(c)
        if rng is not None: rng.shuffle(B)
        return B
def run(net,d,b,T,src,wdrop=0.):
    I=[d.items[i] for i in b]; w=np.array([x[0] for x in I]); u=w.ravel(); t=lambda k:torch.tensor(np.array([x[k] for x in I])).to(dev_)
    u=torch.tensor(u); r,l=net(T[0][u].to(dev_),T[1][u].to(dev_),T[2][u].to(dev_),None,t(1),t(2),torch.full((len(I),),w.shape[1]),src,wdrop); return r,l,t(3),t(4)
def evaluate(net,d,T,labs,S=None,bs=3000):
    net.eval(); c=Counter(); P=[parts(l) for l in labs]; D=[dict(x.split("=",1) for x in p) for p in P]
    with torch.no_grad():
        for b in d.batches(bs):
            r,l,y,z=run(net,d,b,T,0); a=r.argmax(-1).cpu().numpy().ravel(); y=y.cpu().numpy().ravel(); q=l.argmax(-1).cpu().numpy().ravel(); z=z.cpu().numpy().ravel()
            c["ln"]+=(z>=0).sum(); c["lem"]+=((q==z)&(z>=0)).sum()
            for i,j in zip(a,y):
                c["n"]+=1
                if j<0: continue
                A,B=D[i],D[j]; c["both"]+=i==j; c["pos"]+=A["POS"]==B["POS"]; c["morph"]+={k:v for k,v in A.items() if k!="POS"}=={k:v for k,v in B.items() if k!="POS"}
                for f in("Case","Gender","Number","Tense"):
                    if f in A or f in B: c[f+"n"]+=1; c[f]+=A.get(f)==B.get(f)
    return {k:round(100*c[k]/max(1,c["n"]),2) for k in("pos","morph","both")}|{"lemma":round(100*c["lem"]/max(1,c["ln"]),2)}|{f:round(100*c[f]/max(1,c[f+"n"]),1) for f in("Case","Gender","Number","Tense")}
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--seed",type=int,default=0); ap.add_argument("--epochs",type=int,default=8); ap.add_argument("--hidden",type=int,default=256); ap.add_argument("--no-dcs",action="store_true"); ap.add_argument("--single-head",action="store_true"); ap.add_argument("--fold",type=int,default=-1); ap.add_argument("--folds",default=""); ap.add_argument("--limit",type=int,default=0); ap.add_argument("--tb-weight",type=float,default=2.); ap.add_argument("--tune-epochs",type=int,default=3); ap.add_argument("--tok",type=int,default=1000); ap.add_argument("--drop",type=float,default=.25)
    a=ap.parse_args(); torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed); D=pickle.load(open(a.data,"rb")); TB,DC=D["train"],[] if a.no_dcs else D["dcs"]
    if a.limit: DC=DC[:a.limit]
    if a.fold>=0:
        F_=json.load(open(a.folds)); g5=lambda s:{tuple(s["norm"][i:i+5]) for i in range(len(s["norm"])-4)}; out_=set().union(*[g5(s) for s in TB if F_[s["doc"]]==a.fold]); TB=[s for s in TB if F_[s["doc"]]!=a.fold]; n=len(DC); DC=[s for s in DC if not g5(s)&out_]; print("fold",a.fold,"treebank",len(TB),"DCS dropped",n-len(DC),flush=True)
    cl=Counter(l for s in TB+DC for l in s["lab"]); tb=Counter(l for s in TB for l in s["lab"]); labs=sorted(l for l,c in cl.items() if c>=2 or l in tb); li={l:i for i,l in enumerate(labs)}
    cs=Counter(script(x,y) for s in TB+DC for x,y in zip(s["norm"],s["lemma"])); ct=Counter(script(x,y) for s in TB for x,y in zip(s["norm"],s["lemma"])); scr=sorted(k for k,c in cs.items() if c>=5 or ct[k]>=2); si={k:i for i,k in enumerate(scr)}
    fv=sorted({x for l in labs for x in parts(l)}); F=torch.zeros(len(labs),len(fv))
    for i,l in enumerate(labs):
        for x in parts(l): F[i,fv.index(x)]=1
    chars=sorted({c for s in TB+DC for w in s["form"]+s["norm"] for c in w}); W=Words(chars); net=Net(len(chars),F,len(scr),a.hidden,drop=a.drop,two=not a.single_head).to(dev_); print(dev_,"readings",len(labs),"feature values",len(fv),"lemma scripts",len(scr),"params",sum(p.numel() for p in net.parameters()),flush=True)
    dv=Data(D["dev"],W,li,si); dj=Data(D["dev"],W,li,si,np.random.default_rng(0),1.); opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4,fused=True); ce=nn.CrossEntropyLoss(ignore_index=-100,reduction="sum",label_smoothing=.03)
    best=(-1,None); tot=a.epochs+a.tune_epochs; 
    for e in range(tot):
        tune=e>=a.epochs; t0=time.time(); dt=Data(TB,W,li,si,rng,.5,.25); B=[(0,b) for b in dt.batches(a.tok//2,rng)]; ds=[dt]
        if DC and not tune: dd=Data(DC,W,li,si,rng,.5); ds.append(dd); B+=[(1,b) for b in dd.batches(a.tok,rng)]
        T=W.tensors(); rng.shuffle(B); net.train(); Ls=n=0; lr0=5e-4 if tune else 2e-3; N=len(B)
        for k,(src,b) in enumerate(B):
            fr=((e-a.epochs+k/N)/max(1,a.tune_epochs)) if tune else (e+k/N)/a.epochs; lr=lr0*(1-.95*fr)*(min(1,k/500+.02) if e==0 else 1)
            for g in opt.param_groups: g["lr"]=lr
            r,l,y,z=run(net,ds[src],b,T,src,.1); L=ce(r.flatten(0,1),y.flatten())+.4*ce(l.flatten(0,1),z.flatten()); m=y.numel(); w=a.tb_weight if src==0 and not tune else 1.
            opt.zero_grad(); (w*L/a.tok).backward(); nn.utils.clip_grad_norm_(net.parameters(),2.); opt.step(); 
            if k%50==0: Ls+=L.item()/m; n+=1
        T=W.tensors(); ev=evaluate(net,dv,T,labs); print(f"epoch {e+1}{' tune' if tune else ''} loss {Ls/n:.3f} ({time.time()-t0:.0f}s) dev {ev} | runs {evaluate(net,dj,T,labs)['both']}",flush=True)
        if ev["both"]>best[0]: best=(ev["both"],{k:v.cpu().clone() for k,v in net.state_dict().items()}); torch.save(dict(sd=best[1],cfg=net.cfg,labs=labs,scr=scr,chars=chars,fv=fv,dev=ev),a.out)
    print("best",best[0])
