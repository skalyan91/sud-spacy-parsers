"""cbpred.py JOINTDIR FULL.pt OUT.pkl : per corpus doc, the classifier's (P(clause), P(sentence)) for every gap of the WHOLE doc, run
with its marks and without: {split: [(with_marks, without) arrays of shape (doc length - 1, 2)]}. Train docs use the fold net
(cbf{F}.pt, folds_tag.json) that never saw them; dev/test/ufal use FULL. For train_arcfactored.py --cbp."""
import sys,json,pickle,numpy as np,torch; sys.path[:0]=["scripts","scripts/sa_joint"]; import cbmodel
J,full,out=sys.argv[1:4]; D=pickle.load(open(f"{J}/tag.pkl","rb")); T=pickle.load(open(f"{J}/nt.tags.pkl","rb")); F=json.load(open(f"{J}/folds_tag.json"))
nets={"full":cbmodel.load(full)}; nets.update({f:cbmodel.load(f"{J}/cbf{f}.pt") for f in range(5)}); torch.set_num_threads(4); R={}
for sp in("train","dev","test","ufal"):
    by={}
    for s,t in zip(D[sp],T[sp]): by.setdefault(s["doc"],[]).append((s,t))
    assert sorted(by)==list(range(len(by))),sp
    R[sp]=[]
    for k in range(len(by)):
        ss=by[k]; norm=[x for s,_ in ss for x in s["norm"]]; lem=[l for _,t in ss for _,_,l in t]; read=[p+"|"+f if f else p for _,t in ss for p,f,_ in t]
        cpd=[x for s,_ in ss for x in s["cpd"]]; mk=[x for s,_ in ss for x in s["marks"]]; net,RV=nets[F[k] if sp=="train" else "full"]
        if len(norm)<2: R[sp].append((np.zeros((0,2),np.float16),)*2); continue
        a=cbmodel.predict(net,RV,norm,lem,read,cpd,mk)[:,1:].astype(np.float16); b=cbmodel.predict(net,RV,norm,lem,read,cpd,[0]*len(mk))[:,1:].astype(np.float16)
        R[sp].append((a,b))
    print(sp,len(R[sp]),"docs",flush=True)
pickle.dump(R,open(out,"wb"))
