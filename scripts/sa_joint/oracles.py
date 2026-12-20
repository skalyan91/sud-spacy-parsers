"""what a perfect root / morphology / iti / quotation head would be worth on dev (the parser decodes again around the fixed part)"""
import sys; sys.path.insert(0,"scripts"); import seg_code,spacy,numpy as np,train_arcfactored as tr,sud_arcfactored_parser as ap; from sud_cle import mst as m0
FIX=[{}]
def mst1(S):
    if FIX[0]:
        S=S.copy()
        for d,h in FIX[0].items():
            if h=="notroot": S[0,d]=-1e6
            else: v=S[h,d]; S[:,d]=-1e6; S[h,d]=max(v,-50)
    return m0(S)
ap.mst=mst1; R={}
K=dict(nothing=lambda t:False,root=lambda t:t.head.i==t.i,iti=lambda t:t.lemma_=="iti",iti_and_quote=lambda t:t.lemma_=="iti" or (t.head.lemma_=="iti" and t.dep_=="comp:obj"),particles=lambda t:t.pos_ in("PART","ADV","CCONJ","SCONJ") and t.lemma_!="iti")
for s in range(3):
    nlp=spacy.load(f"training_sa_rl4j_ev_s{s}_graft"); P=nlp.get_pipe("parser"); G=tr.explode_sentences(tr.load("sa","dev",nlp)); D=[]
    for g in G:
        d=tr.input_doc(nlp,g,("NORM","Compound"))
        for q in("tok2vec","tagger","morphologizer","lemmatizer"): d=nlp.get_pipe(q)(d)
        D.append(d)
    for nm in list(K)+["gold reading"]:
        n=u=l=on=ol=0
        for g,d0 in zip(G,D):
            d=d0.copy(); f=K.get(nm,K["nothing"]); fx={t.i+1:(0 if t.head.i==t.i else t.head.i+1) for t in g if f(t)}
            if nm=="root": fx.update({t.i+1:"notroot" for t in g if t.head.i!=t.i})
            FIX[0]=fx
            if nm=="gold reading":
                for a,t in zip(d,g): a.pos_=t.pos_; a.set_morph(str(t.morph)) if str(t.morph) else None
            d=P(d)
            for a,t in zip(d,g):
                h=a.head.i==t.head.i; ok=h and a.dep_==t.dep_; n+=1; u+=h; l+=ok
                if not(f(t)): on+=1; ol+=ok
        R.setdefault(nm,[]).append((100*u/n,100*l/n,100*ol/on))
for k,v in R.items(): print("%-14s UAS %.2f LAS %.2f | LAS on the tokens NOT given %.2f"%(k,*np.mean(v,0)))
