"""tagdata.py OUT.pkl : treebank + DCS sentences for the sa tagger, DCS labels brought to the treebank's conventions where the
difference is mechanical, and every DCS sentence that repeats a held-out one (4+ words, by padapatha) removed."""
import sys,json,pickle; sys.path.insert(0,"scripts"); import spacy,seg_code; from spacy.tokens import DocBin; from collections import Counter
import train_arcfactored as tr
DROP={"Shared","Idiom","InIdiom","Reported","Subject"}
def label(t): return t.pos_+"|"+"|".join(f for f in str(t.morph).split("|") if f and f.split("=")[0] not in DROP)
def mapped(l,lemma):
    """DCS reading -> treebank convention"""
    p,*f=l.split("|"); d=dict(x.split("=") for x in f if x)
    if d.get("Tense")=="Impf": d["Tense"]="Past"
    if d.get("Mood")=="Prec": d["Mood"]="Opt"
    if d.get("VerbForm")=="Part" and "Tense" not in d: d["Tense"]="Past"
    return p+"|"+"|".join(f"{k}={d[k]}" for k in sorted(d))
def main():
    v=spacy.blank("xx").vocab; rd=lambda p:DocBin().from_disk(p).get_docs(v); out={}; key=lambda w:" ".join(w); held=set()
    for sp in("dev","test","ufal","train"):
        p="corpus_sa_ufal_holdout_rl4_norm/sa_ufal_test.csl_mwt.spacy" if sp=="ufal" else tr.corpus_path("sa",sp); M=json.load(open(p.replace(".spacy",".marks.json"))); S=[]
        for k,d in enumerate(rd(p)):
            for s in d.sents:
                S.append(dict(doc=k,form=[t.text for t in s],norm=[t.norm_ for t in s],lemma=[t.lemma_ for t in s],lab=[label(t) for t in s],cpd=["Compound=Yes" in str(t.morph) for t in s],marks=M[k][s.start:s.end]))
        out[sp]=S; print(sp,len(S),sum(len(s["form"]) for s in S))
        if sp!="train": held|={key(s["norm"]) for s in S if len(s["norm"])>=4}
    D=[x for d in rd("corpus_sa_dcs_split_norm/train.spacy") for x in d.sents]; R=Counter(key(s["norm"]) for s in out["train"]); E=[]; n=0    # it holds the treebank too, shuffled in
    for d in D:
        k=key([t.norm_ for t in d])
        if R[k]>0 : R[k]-=1; n+=1
        else: E.append(d)
    print("treebank sentences found and set aside",n,"of",len(out["train"])); assert n>.95*len(out["train"]); D=E; S=[]; dr=0; c=Counter()
    for d in D:
        w=[t.norm_ for t in d]
        if len(w)>=4 and key(w) in held: dr+=1; continue
        l=[]
        for t in d:
            a=label(t); b=mapped(a,t.lemma_); c[a!=b]+=1; l.append(b)
        S.append(dict(form=[t.text for t in d],norm=w,lemma=[t.lemma_ for t in d],lab=l,cpd=["Compound=Yes" in x for x in l]))
    out["dcs"]=S; print("dcs",len(S),sum(len(s["form"]) for s in S),"dropped as held out",dr,"labels changed",c)
    A,B=Counter(l for s in out["train"] for l in s["lab"]),Counter(l for s in S for l in s["lab"])
    print("readings",len(A),len(B)); print("treebank only",[(k,v) for k,v in A.most_common() if not B[k]][:25]); print("DCS only",[(k,v) for k,v in B.most_common() if not A[k]][:25])
    pickle.dump(out,open(sys.argv[1],"wb"))
if __name__=="__main__": main()
