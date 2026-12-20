import sys; from jm import *
net_,base_,T=sys.argv[2],sys.argv[3],int(sys.argv[4]); torch.set_num_threads(3); K=6
z=torch.load(f"{S}/{net_}.pt",weights_only=False); Dv,Te=load("dev",base_),load("test",base_); lab=Dv["labels"]; li={l:i for i,l in enumerate(lab)}
net=Net(z["voc"],len(lab)); net.load_state_dict(z["sd"]); net.eval(); dv,te=prep(Dv,z["voc"],K,li),prep(Te,z["voc"],K,li); ca={}; best=(-1,)
print(net_,"base",base_ or "old","alone",evaluate(net,te,lab,T,1.,1.,seeds=(None,))[None].round(2))
for uw in(.3,.5,.75,1.):
    for b in(.3,.45,.6,.8,1.):
        r=np.mean(list(evaluate(net,dv,lab,T,uw,b,cache=ca).values()),0); best=max(best,(r[1]+.25*r[2],uw,b,tuple(r.round(2))))
_,uw,b,d=best; r=evaluate(net,te,lab,T,uw,b); print("RESULT",net_,"base",base_ or "old","T",T,"uw",uw,"b",b,"dev",d,"test",{s:v.round(2).tolist() for s,v in r.items()},"mean",np.mean(list(r.values()),0).round(2),flush=True)
