"""candtags.py JOINTDIR NET.pt TAGS.pkl THR OUT.pkl : TAGS (foldtag.py) with a fourth field per token, the (Case, Number, Gender)
triples of every reading with probability >= THR (held-out fold nets for train, from nt.pkl; NET for the rest), for
train_arcfactored.py --tags and its syncretism-aware agreement bias"""
import sys,pickle,numpy as np; sys.path[:0]=["scripts","scripts/sa_joint"]; import newtag as N
J,net,tags,thr,out=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),sys.argv[5]; T=pickle.load(open(tags,"rb")); D=pickle.load(open(f"{J}/tag.pkl","rb")); O=pickle.load(open(tags.replace(".tags.pkl",".pkl"),"rb"))
full=N.Tagger(net); n=c=0
def stamp(rows,cs):
    global n,c
    for r,x in zip(rows,cs): n+=1; c+=len(x)>1
    return [tuple(r[:3])+(x,) for r,x in zip(rows,cs)]
for sp in("dev","test","ufal"):
    T[sp]=[stamp(rows,N.cands(full.labs,full.probs(s["form"],s["norm"],s["cpd"],s["marks"])[0],thr)) for rows,s in zip(T[sp],D[sp])]; full.c.clear()
L=O["L"]
for k,(rows,r) in enumerate(zip(T["train"],O["sents"])):
    cs=[]
    for idx,lp in zip(r["idx"],r["lp"]):
        seen=[]
        for j,(i,l) in enumerate(zip(idx,lp)):
            if j==0 or np.exp(l)>=thr:
                t=N.triple(L[i])
                if t not in seen: seen.append(t)
        cs.append(seen)
    T["train"][k]=stamp(rows,cs)
pickle.dump(T,open(out,"wb")); print(f"threshold {thr}: {100*c/n:.1f} % of tokens have more than one (Case, Number, Gender)")
