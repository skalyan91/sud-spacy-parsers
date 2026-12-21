"""Put a tagger.py net into a loaded sa pipeline: install(nlp, NET.pt) replaces the readings the parser sees and the candidates the
joint reading model chooses from. The net runs on the CPU here; the sentence is tagged whole, with its marks."""
import sys; sys.path[:0]=["scripts","scripts/sa_joint"]; import tagger as G,torch,numpy as np
from sud_joint_reading import JointReading
class Tagger:
    def __init__(s,paths):
        s.nets=[]; G.dev_="cpu"
        for p in paths if isinstance(paths,(list,tuple)) else [paths]:
            z=torch.load(p,map_location="cpu",weights_only=False); sd=z["sd"]; n=G.Net(z["cfg"]["nch"],sd["F"],**{k:v for k,v in z["cfg"].items() if k!="nch"}); n.load_state_dict(sd); n.eval(); s.nets.append((n,G.Words(z["chars"]),z))
        s.cand_p=0.0; s.labs,s.scr=s.nets[0][2]["labs"],s.nets[0][2]["scr"]; assert all(x[2]["labs"]==s.labs and x[2]["scr"]==s.scr for x in s.nets)
    def probs(s,form,norm,cpd,marks):
        k=(tuple(form),tuple(norm),tuple(cpd),tuple(marks)); s.c=getattr(s,"c",{})
        if k not in s.c: s.c[k]=s._probs(form,norm,cpd,marks)
        return s.c[k]
    def _probs(s,form,norm,cpd,marks):
        out=[]
        for n,W,z in s.nets:
            ix=[W.get(a,b) for a,b in zip(form,norm)]; T=[torch.tensor(np.array([x[i] for i in ix])) for x in (W.ch,W.h,W.b)]; L=len(form)
            with torch.no_grad(): r,l=n(*T,None,torch.tensor([[int(c) for c in cpd]]),torch.tensor([G.mkid(marks)]),torch.tensor([L]),0)
            out.append((r[0].softmax(-1).numpy(),l[0].softmax(-1).numpy()))
        return np.mean([o[0] for o in out],0),np.mean([o[1] for o in out],0)
CAND_FEATS=("Case","Number","Gender")
def triple(l): d=dict(x.split("=",1) for x in l.split("|")[1:] if "=" in x); return tuple(d.get(f,"") for f in CAND_FEATS)
def cands(labs,p,thr):
    """per token: the distinct (Case, Number, Gender) of the best reading and of every reading with probability >= thr"""
    out=[]
    for r in p:
        ks=[int(r.argmax())]+[int(k) for k in (r>=thr).nonzero()[0]]; seen=[]
        for k in ks:
            t=triple(labs[k])
            if t not in seen: seen.append(t)
        out.append(seen)
    return out
def spell(l): p,*f=l.split("|"); return "|".join(["POS="+p]+[x for x in f if x])      # as a spaCy morphologizer spells a label
class FakeMorph:
    """what JointReading and the parser read off a morphologizer"""
    def __init__(s,labs):
        s.labels=[spell(l) for l in labs]; s.cfg=dict(labels_pos={},labels_morph={}); from spacy.symbols import IDS
        for k,l in zip(s.labels,labs): p,*f=l.split("|"); s.cfg["labels_pos"][k]=IDS[p]; s.cfg["labels_morph"][k]="|".join(x for x in f if x)
        s.model=s
    def predict(s,docs): return [docs[0].user_data["sa_probs"].astype("float64")]
def set_tags(doc,T,lemma=True):
    """overwrite UPOS, FEATS (and lemma) with the net's"""
    cpd=["Compound=Yes" in str(t.morph) for t in doc] if "cpd" not in doc.user_data else doc.user_data["cpd"]; m=doc.user_data.get("sa_marks",[0]*len(doc)); p,q=T.probs([t.text for t in doc],[t.norm_ for t in doc],cpd,m); doc.user_data["sa_probs"]=p
    if T.cand_p: doc.user_data["agree_cands"]=cands(T.labs,p,T.cand_p)
    for t,i,j in zip(doc,p.argmax(1),q.argmax(1)):
        a,*f=T.labs[i].split("|"); t.pos_=a; t.set_morph("|".join(x for x in f if x))
        if lemma: t.lemma_=G.apply_script(t.norm_,T.scr[j]) or t.norm_
    return doc
def install(nlp,T):
    ps=nlp.get_pipe("parser"); j=ps.joint; ps.joint=JointReading(j.pair,[spell(l) for l in T.labs],j.K,j.rounds,j.unary,j.scale,evidence=j.evidence); f=FakeMorph(T.labs); old=nlp.get_pipe
    class N:
        def get_pipe(s,n): return f if n=="morphologizer" else old(n)
        def __getattr__(s,n): return getattr(nlp,n)
    ps.nlp=N(); return nlp
