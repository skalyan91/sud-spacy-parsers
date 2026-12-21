"""the clause-boundary classifier of cbclf.py: input features and network (shared with cbcmp.py)"""
import zlib,numpy as np,torch,torch.nn as nn
NB=60000
def hid(s,k): return zlib.crc32(f"{k}:{s}".encode())%NB
def featurise(norm,lem,read,cpd,marks,RV):
    return dict(h=np.array([[hid(x,0),hid(x,1),hid(x[-3:],2),hid(z,3)] for x,z in zip(norm,lem)]),r=np.array([RV.get(x,0) for x in read]),c=np.array(cpd,int),m=np.array(marks))
class Net(nn.Module):
    def __init__(s,H,nread):
        super().__init__(); s.e=nn.Embedding(NB,96); s.r=nn.Embedding(nread+1,64); s.c=nn.Embedding(2,8); s.m=nn.Embedding(3,8)
        s.l=nn.LSTM(96*4+64+16,H,2,bidirectional=True,batch_first=True,dropout=.3); s.o=nn.Sequential(nn.Linear(6*H,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,3)); s.d=nn.Dropout(.3)
    def forward(s,x):
        z=torch.cat([s.e(x["h"]).flatten(2),s.r(x["r"]),s.c(x["c"]),s.m(x["m"])],-1); h,_=s.l(s.d(z)); a,b=h[:,:-1],h[:,1:]
        return s.o(torch.cat([a,b,a*b],-1))
def load(path):
    z=torch.load(path,weights_only=False); n=Net(z["H"],len(z["RV"])); n.load_state_dict(z["sd"]); n.eval(); return n,z["RV"]
def predict(net,RV,norm,lem,read,cpd,marks):
    x={k:torch.tensor(v)[None] for k,v in featurise(norm,lem,read,cpd,marks,RV).items()}
    with torch.no_grad(): return net(x)[0].softmax(-1).numpy()
