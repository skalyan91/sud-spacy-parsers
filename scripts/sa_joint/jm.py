import sys,pickle,json,time,math,numpy as np,torch,torch.nn as nn
sys.path.insert(0,"scripts"); import sud_morph_pair as mp
from sud_cle import mst
S=sys.argv[1]+"/joint"  # working directory: pickles, fold taggers, fitted nets
F=len(mp.FEATS); AG=list(mp.AGREE); MOOD=mp.FEATS.index("Mood")
def load(sp,pre=""): return pickle.load(open(f"{S}/{pre}{sp}.pkl","rb"))
def prep(D,voc,K,li,th=.01):
    R=mp.encode([list(v) for v in D["LV"]],voc); out=[]
    key={}
    for j,v in enumerate(D["LV"]): key.setdefault(v,[]).append(j)
    for r in D["sents"]:
        n=len(r["idx"]); idx=r["idx"][:,:K]; ids=R[idx]            # n,K,F
        lp=r["lp"][:,:K].astype("float32"); keep=lp>=math.log(th); keep[:,0]=True; lp=np.where(keep,lp,-1e4).astype("float32")
        gold=np.array([[D["LV"][j]==r["gv"][i] for j in idx[i]] for i in range(n)])&keep
        # geometry from the top-1 reading, shared by every candidate
        h,d=mp.pairs(n,50); full=mp.pair_ids(ids[:,0],h,d)
        kr=np.vstack([[True]+[False]*(K-1),keep]); pi,qd,qh=np.nonzero(keep[d][:,:,None]&kr[h][:,None]); out.append(dict(n=n,pi=pi,qd=qd,qh=qh,ids=ids,lp=lp,gold=gold,h=h,d=d,geo=full[:,-2:],gh=np.array([x for x,_ in r["hl"]]),gl=np.array([li.get(y,-1) for _,y in r["hl"]]),r=r))
    return out
class Net(nn.Module):
    def __init__(s,voc,nl,dim=24,h1=192,h2=128,p=.1):
        super().__init__(); card=mp.cardinalities(voc); s.card=card; s.dim=dim
        s.register_buffer("off",torch.tensor(np.concatenate([[0],np.cumsum(card)[:-1]])))
        s.emb=nn.Embedding(sum(card),dim); s.w1=nn.Linear(dim*len(card),h1); s.f2=nn.Linear(h1,h2); s.f3=nn.Linear(h2,nl); s.drop=nn.Dropout(p)
    def part(s,ids,c0):                                     # ids (...,m) occupying columns c0..c0+m
        m=ids.shape[-1]; e=s.emb(ids+s.off[c0:c0+m]).flatten(-2); return e@s.w1.weight[:,c0*s.dim:(c0+m)*s.dim].T
    def forward(s,ids,h,d,geo,pi,qd,qh):
        """(Q,L) logits for the surviving (arc, dep reading, head reading) triples"""
        Dp=s.part(ids,0); Hp=s.part(ids,F); G=s.part(geo,2*F+4); qdn,qhn=d[pi],h[pi]
        a=ids[qdn,qd][:,AG]; b=ids[qhn,qh][:,AG]
        ag=torch.where((a<=1)|(b<=1),0,torch.where(a==b,1,2))
        x=Dp[qdn,qd]+Hp[qhn,qh]+s.part(ag,2*F)+G[pi]+s.w1.bias
        return s.f3(torch.relu(s.f2(s.drop(torch.relu(x)))))
def collate(items,base=None):
    """flat -> dense (B,H,D) layout"""
    B=len(items); N=max(x["n"] for x in items); K=items[0]["ids"].shape[1]
    toks=[np.zeros((1,K,F),"int64")]; hs=[];ds=[];geo=[];bi=[];hi=[];di=[]; o=1; pi=[];qd=[];qh=[]; po=0
    for b,x in enumerate(items):
        toks.append(x["ids"]); hs.append(np.where(x["h"]==0,0,x["h"]-1+o)); ds.append(x["d"]+o); geo.append(x["geo"]); bi.append(np.full(len(x["h"]),b)); hi.append(x["h"]); di.append(x["d"]); o+=x["n"]; pi.append(x["pi"]+po); qd.append(x["qd"]); qh.append(x["qh"]); po+=len(x["h"])
    c=lambda l:torch.tensor(np.concatenate(l))
    u=torch.full((B,N+1,K),0.); u[:,0,1:]=-1e4
    tm=torch.zeros(B,N,dtype=torch.bool); gh=torch.zeros(B,N,dtype=torch.long); gl=torch.full((B,N),-1); gr=torch.zeros(B,N,K,dtype=torch.bool)
    for b,x in enumerate(items):
        n=x["n"]; u[b,1:n+1]=torch.tensor(x["lp"]); tm[b,:n]=True; gh[b,:n]=torch.tensor(x["gh"]); gl[b,:n]=torch.tensor(x["gl"]); gr[b,:n]=torch.tensor(x["gold"])
    return dict(pi=c(pi),qd=c(qd),qh=c(qh),B=B,N=N,K=K,ids=c(toks),hs=c(hs),ds=c(ds),geo=c(geo),bi=c(bi),hi=c(hi),di=c(di),u=u,tm=tm,gh=gh,gl=gl,gr=gr,items=items)
NEG=-1e4
def bp(Z,c,uw,T,base=None):
    """Z (Q,L) pair+label potentials. returns logp(h,l) per pair (P,L) normalised per dep, reading beliefs (B,N,K)"""
    B,N,K=c["B"],c["N"],c["K"]; bi,hi,di,pi,qd,qh=(c[k] for k in("bi","hi","di","pi","qd","qh")); b4,h4,d4=bi[pi],hi[pi],di[pi]
    if base is not None: Z=Z+base[pi]
    Ap=torch.logsumexp(Z,-1)                                # Q
    A=torch.full((B,N+1,N,K,K),NEG).index_put((b4,h4,d4,qd,qh),Ap)
    u=torch.log_softmax(c["u"]*uw,-1)                       # B,H,K  (root: only k=0)
    own=torch.zeros(B,N,K)                                  # factor d -> r_d
    dn=torch.zeros(B,N+1,N,K)                               # factor d -> r_h   (h=0 stays 0)
    def msgs():
        tot=u+dn.sum(2); tot=torch.cat([tot[:,:1],tot[:,1:]+own],1)
        mu_h=torch.log_softmax(tot[:,:,None]-dn,-1)         # B,H,D,K : var h -> factor d
        mu_d=torch.log_softmax(tot[:,1:]-own,-1)            # B,D,K
        return tot,mu_h,mu_d
    for _ in range(T):
        tot,mu_h,mu_d=msgs()
        G=torch.logsumexp(A+mu_d[:,None,:,:,None],3)        # B,H,D,Kh
        t=torch.logsumexp(G+mu_h,-1)                        # B,H,D
        p=torch.softmax(t,1)
        Q=torch.log((1-p).clamp(min=0)[...,None]+p[...,None]*torch.exp((G-t[...,None]).clamp(max=20))+1e-9)
        Q=torch.where((torch.arange(N+1)==0)[None,:,None,None],torch.zeros(()),Q)
        Q=Q*c["tm"][:,None,:,None]
        own=torch.logsumexp(A+mu_h[:,:,:,None],(1,4)); own=(own-own.logsumexp(-1,keepdim=True))
        own=own*c["tm"][...,None]; dn=Q
    tot,mu_h,mu_d=msgs()
    V=Z+(mu_d[b4,d4,qd]+mu_h[b4,h4,d4,qh])[:,None]; mx=torch.full((len(bi),V.shape[1]),-1e9).scatter_reduce(0,pi[:,None].expand_as(V),V.detach(),"amax"); J=torch.zeros_like(mx).index_add(0,pi,torch.exp(V-mx[pi])).clamp(min=1e-30).log()+mx   # P,L
    full=torch.full((B,N+1,N),NEG).index_put((bi,hi,di),J.logsumexp(-1)).logsumexp(1)
    return J-full[bi,di][:,None],torch.log_softmax(tot[:,1:],-1)
def loss_fn(lp,rb,c,wr=1.):
    g=(c["gh"][c["bi"],c["di"]]==c["hi"]); gl=c["gl"][c["bi"],c["di"]][g]; ok=gl>=0
    arc=-lp[g][torch.arange(len(gl)),gl.clamp(min=0)][ok].sum()
    has=c["gr"].any(-1); rd=-torch.logsumexp(rb.masked_fill(~c["gr"],NEG),-1)[has].sum()
    return arc,rd
def batches(items,budget,rng=None):
    o=np.argsort([x["n"]+(rng.random()*2 if rng is not None else 0) for x in items]); out=[];cur=[];
    for i in o:
        n=items[i]["n"]
        if cur and (len(cur)+1)*n*(n+1)>budget: out.append(cur);cur=[]
        cur.append(items[i])
    out.append(cur)
    if rng is not None: rng.shuffle(out)
    return out
def train(items,voc,nl,T,epochs=6,seed=0,wr=1.,budget=3000,uw=1.,lr=3e-3,log=True,maxn=45):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); net=Net(voc,nl); items=[x for x in items if 1<x["n"]<=maxn]
    nb=len(batches(items,budget,np.random.default_rng(0))); opt=torch.optim.Adam(net.parameters(),lr); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=int(epochs*nb*1.1)+20)
    for ep in range(epochs):
        t0=time.time(); net.train(); s=[0,0,0]
        for b in batches(items,budget,rng):
            c=collate(b); lp,rb=bp(net(c["ids"],c["hs"],c["ds"],c["geo"],c["pi"],c["qd"],c["qh"]),c,uw,T); a,r=loss_fn(lp,rb,c); m=int(c["tm"].sum())
            opt.zero_grad(); ((a+wr*r)/m).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5.); opt.step(); sch.step(); s[0]+=a.item();s[1]+=r.item();s[2]+=m
        if log: print(f"  ep{ep} arc {s[0]/s[2]:.4f} read {s[1]/s[2]:.4f} {time.time()-t0:.0f}s",flush=True)
    return net.eval()
@torch.no_grad()
def evaluate(net,items,labels,T,uw,b,seeds=(0,1,2),a=1.,budget=4000,cache=None):
    """returns per base seed (UAS,LAS,read acc,read acc of top1)"""
    res={s:np.zeros(5) for s in seeds}; bs=batches(items,budget)
    for bi_,bt in enumerate(bs):
        if cache is not None and bi_ in cache: c,Z=cache[bi_]
        else:
            c=collate(bt); Z=net(c["ids"],c["hs"],c["ds"],c["geo"],c["pi"],c["qd"],c["qh"]); 
            if cache is not None: cache[bi_]=(c,Z)
        for s in seeds:
            base=None
            if s is not None: base=a*torch.tensor(np.concatenate([x["r"]["base"][s][x["h"],x["d"]] for x in bt]))
            lp,rb=bp(b*Z,c,uw,T,base); lp=lp.numpy(); o=0
            for k,x in enumerate(bt):
                n=x["n"]; m=len(x["h"]); C=lp[o:o+m]; o+=m; q=np.full((n+1,n+1),NEG*1.); q[x["h"],x["d"]+1]=C.max(-1); L=np.zeros((n+1,n),int); L[x["h"],x["d"]]=C.argmax(-1)
                h=mst(q)[1:]; ok=h==x["gh"]; l=L[h,np.arange(n)]==x["gl"]; pick=rb[k,:n].argmax(-1).numpy()
                res[s]+=[n,ok.sum(),(ok&l).sum(),x["gold"][np.arange(n),pick].sum(),x["gold"][:,0].sum()]
    return {s:100*v[1:]/v[0] for s,v in res.items()}
