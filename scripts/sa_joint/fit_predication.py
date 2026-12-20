"""fit sud_predication on gold train clauses, then choose w_dir, w_two on dev (single + runs of 5), three seeds.
Writes models/sa_joint/predication.json.  --given adds givenness from the sentences before (single sentences only)."""
import sys,json,re; sys.path[:0]=["scripts","scripts/sa_joint"]; import given as G,given2 as H,numpy as np,spacy,seg_code,train_arcfactored as tr,sud_predication as S; from sud_cle import mst; from collections import defaultdict
lab=lambda x:x.split("@")[0]
P=H.collect("train"); lex=defaultdict(lambda:[0,0])
for x,h,*_ in P: lex[x.lemma_][0]+=1; lex[h.lemma_][1]+=1
lex={k:tuple(v) for k,v in lex.items()}
MT=json.load(open(tr.corpus_path("sa","train").replace(".spacy",".marks.json")))
def fit(given):
    A=[]
    for x,h,hi,t,s in P:
        W=list(s); A.append(S.features(W,x.i-s.start,h.i-s.start,lex,1,hi if given else None))
    A=np.array(A,float); w=np.zeros(A.shape[1])
    for _ in range(4000): w+=.5*(A.T@(1/(1+np.exp(A@w)))/len(A)-1e-4*w)
    return w
W0,W1=fit(False),fit(True); print({k:round(v,2) for k,v in zip(S.FEATS+S.GIVEN,W1)})
M=json.load(open(tr.corpus_path("sa","dev").replace(".spacy",".marks.json"))); meta=H.meta("dev")
import sud_arcfactored_parser as ap
class Spy:                                   # capture the joint scores once, decode many times
    def __init__(s,j): s.j=j
    def __getattr__(s,k): return getattr(s.j,k)
    def decode(s,*a): s.out=s.j.decode(*a); return s.out
R=defaultdict(lambda:np.zeros(5)); grid=[(0,0)]+[(a,b) for a in(0,.5,1,1.5,2) for b in(0,1,2,3) if a or b]
for sd in range(3):
    nlp=spacy.load(f"training_sa_rl4m_ev_s{sd}_graft"); ps=nlp.get_pipe("parser"); ps.joint=Spy(ps.joint); L=ps.meta["labels"]; sub=[i for i,l in enumerate(L) if lab(l)=="subj"]; D=tr.load("sa","dev",nlp)
    I=[("single",d[s.start:s.end],M[k][s.start:s.end]) for k,d in enumerate(D) for s in d.sents]
    I+=[("runs",g[:],M[g.user_data["span"][0]][g.user_data["span"][1]:g.user_data["span"][2]]) for _,g in tr.joined_chunks(D,0,(5,))]
    hist=[]; text=None; q=-1
    for nm,g,m in I:
        p=tr.input_doc(nlp,g,("NORM","Compound")); p.user_data["sa_marks"]=m
        for _,c in nlp.pipeline[:nlp.pipe_names.index("parser")]: p=c(p)
        tagged=p.copy(); p=ps(p); C=ps.joint.out[0] if len(p)<=ap.MAX_SPAN else None
        if C is None: continue
        n=len(p); gh=np.array([t.head.i-g.start+1 if t.head.i!=t.i else 0 for t in g]); gl=np.array([L.index(t.dep_) if t.dep_ in L else -1 for t in g])
        if nm=="single":
            q+=1; t=meta[q].get("citation_text"); hist=hist if t==text else []; text=t
        for arm in(["plain","given"] if nm=="single" else["plain"]):
            pr=S.Predication(W1 if arm=="given" else W0,lex); parts=pr.parts(tagged,m,hist[-20:] if arm=="given" else None)
            nov=nm=="single" and not any(t.pos_ in("VERB","AUX") for t in g)
            last=None
            for a,b in grid:
                if not parts and last is not None: pass
                else:
                    Z=C.copy() if parts else C
                    for d,h,v,two in parts: Z[h+1,d,sub]+=a*np.clip(v,-4,4)+b*two
                    X=np.full((n+1,n+1),ap.NEG,"float64"); X[:,1:]=Z.max(-1); X[0,1:]-=ps.meta["root_penalty"]; hd=mst(X)[1:]; ll=Z.argmax(-1)[hd,np.arange(n)]
                    last=(hd,ll)
                hd,ll=last; u=hd==gh; r=np.array([n,u.sum(),(u&(ll==gl)).sum(),1,set(np.flatnonzero(hd==0))==set(np.flatnonzero(gh==0))],float)
                R[nm,arm,a,b]+=r; R["seed%d"%sd,nm,arm,a,b]+=r
                if nov: R["no verb",arm,a,b]+=r
        if nm=="single":
            z={}
            for t in p:
                if t.pos_ in G.NOM: z[t.lemma_]="P" if t.dep_=="ROOT" else "S" if lab(t.dep_)=="subj" else "o"
            hist.append(z)
f=lambda r:f"UAS {100*r[1]/r[0]:.2f} LAS {100*r[2]/r[0]:.2f} root {100*r[4]/r[3]:.1f}"
for a,b in grid: print(f"dir {a} two {b} | single {f(R['single','plain',a,b])} | no verb {f(R['no verb','plain',a,b])} | runs {f(R['runs','plain',a,b])} || +given single {f(R['single','given',a,b])} no verb {f(R['no verb','given',a,b])}")
best=max(grid,key=lambda g:sum(R[k,"plain",*g][2]/R[k,"plain",*g][0] for k in("single","runs"))); print("best",best)
for sd in range(3): print("seed",sd,"single",f(R["seed%d"%sd,"single","plain",0,0]),"->",f(R["seed%d"%sd,"single","plain",*best]),"| runs",f(R["seed%d"%sd,"runs","plain",0,0]),"->",f(R["seed%d"%sd,"runs","plain",*best]))
S.Predication(W0,lex,*map(float,best)).to_disk("models/sa_joint/predication.json")
