import sys,pickle; sys.path.insert(0,"scripts"); from collections import Counter,defaultdict
import spacy; from spacy.tokens import DocBin
nlp=spacy.blank("xx"); b=lambda l:l.split("@")[0]
S=[s for d in DocBin().from_disk("corpus_sa_mwt_rl3_norm/train.csl_mwt.spacy").get_docs(nlp.vocab) for s in d.sents]; print("train sentences",len(S))
V=lambda t:t.pos_ in("VERB","AUX"); fin=lambda t:V(t) and bool(t.morph.get("Mood"))
CL=("ROOT","parataxis","conj:coord")
def pred(t): # head of the clause a particle sits in
    h=t.head
    return h
# 1. particles: is the head they attach to a nominal predicate?
tot=Counter();nv=Counter();pos2=Counter();prev=Counter();ex=defaultdict(list)
P=["hi","vai","ha","eva","u","tu","ca","khalu","nu","id","sma","atha","kila","api","iva"]
for s in S:
    for t in s:
        if t.lemma_ in P and t.head.i!=t.i:
            # climb to the clause predicate: first ancestor that is root/parataxis/coordinated clause/has a subject
            h=t.head
            while h.head.i!=h.i and b(h.dep_) not in("parataxis",) and not fin(h) and not any(b(c.dep_)=="subj" for c in h.children): h=h.head
            k=t.lemma_; tot[k]+=1; nom=not V(h); nv[k]+=nom; nv[k,"nofin"]+=not any(fin(x) for x in h.subtree if x.i==h.i) and not fin(h)
            sub=sorted(x.i for x in h.subtree); st=sub[0]; nv[k,"p2"]+=t.i-st==1
            nv[k,"head is prev"]+=t.head.i==t.i-1; nv[k,"prev is pred"]+= t.i>0 and h.i==t.i-1 
            if nom: nv[k,"nom&prev pred"]+=h.i==t.i-1; nv[k,"nom&prev subj"]+=t.i>s.start and b(s.doc[t.i-1].dep_)=="subj" and s.doc[t.i-1].head.i==h.i
            if k=="hi" and nom and len(s)<9 and len(ex[k])<25: ex[k].append((" ".join(x.text for x in s),"pred="+h.text,"prev="+s.doc[t.i-1].text+"/"+s.doc[t.i-1].dep_))
base=[(not fin(s.root) and not V(s.root)) for s in S]; print("baseline: root not a verb %.1f%% of sentences"%(100*sum(base)/len(base)))
for k in P:
    n=tot[k]; m=max(nv[k],1); print(f"{k:6s} n={n:5d} nominal predicate {100*nv[k]/n:.1f}%  second in clause {100*nv[k,'p2']/n:.0f}%  attached to previous word {100*nv[k,'head is prev']/n:.0f}% | if nominal: previous word is the predicate {100*nv[k,'nom&prev pred']/m:.0f}%, its subject {100*nv[k,'nom&prev subj']/m:.0f}%")
for e in ex["hi"]: print("  ",e)
# 2. iti
C=Counter();n=0;R=Counter();O=Counter();nx=Counter();E=defaultdict(list); SAY=Counter()
for s in S:
    for t in s:
        if t.lemma_!="iti": continue
        n+=1; kids=[c for c in t.children]; q=[c for c in kids if b(c.dep_)=="comp:obj"]; h=t.head
        side="root" if h.i==t.i else "head right" if h.i>t.i else "head left"; d=abs(h.i-t.i); r=t.dep_
        C[side]+=1; R[side,r]+=1; nxt=s.doc[t.i+1] if t.i+1<s.end else None
        O["quote left" if q and q[0].i<t.i else "quote right" if q else "no quote child"]+=1
        # window: words until next verb
        j=t.i+1; gap=0
        while j<s.end and s.doc[j].pos_ in("PART","ADV","PRON","CCONJ") : j+=1
        nv_=s.doc[j] if j<s.end else None
        key="end of sentence" if nxt is None else "then (particles/pronouns) verb" if nv_ is not None and V(nv_) else "then something else"
        nx[key]+=1; nx[key,side]+=1
        if key.startswith("then (") : nx["verb",("head is that verb" if h.i==nv_.i else "other: "+side)]+=1
        if side!="root" : SAY[h.lemma_,side]+=1
        E[key,side].append((" ".join(x.text for x in s)[:150],h.text,r))
print("\niti",n,dict(C),dict(O)); print(R.most_common(14)); print({k:v for k,v in nx.items()}); print(SAY.most_common(30))
import random; random.seed(3)
for k,v in E.items(): 
    print(k,len(v)); [print("    ",e) for e in random.sample(v,min(4,len(v)))]
# 3. parser on dev
D=pickle.load(open(sys.argv[1]+"/ev/pred_dev.pkl","rb"))
Q=Counter(); err=Counter(); A=defaultdict(lambda:[0,0,0])
for o in D:
    hl=o["hl"]; P0=[g[0] for g in o["gv"]]; W=o["lem"]; r=[i for i,(h,_) in enumerate(hl) if h==0]
    nomroot=P0[r[0]] not in("VERB","AUX"); hh="hi" in W
    for s in range(3):
        H,L=o["jo"][s]; pr=[i for i,h in enumerate(H) if h==0]; k=("hi" if hh else "no hi","nominal root" if nomroot else "verb root"); a=A[k]; a[0]+=1; a[1]+=set(pr)==set(r); a[2]+=(o["rd"][s][pr[0]][0] in("VERB","AUX"))==(not nomroot)
        for i,(h,l) in enumerate(hl):
            if W[i]=="iti":
                g="root" if h==0 else "right" if h>i+1 else "left"; p="root" if H[i]==0 else "right" if H[i]>i+1 else "left"
                err[g,p,"same head" if H[i]==h else "other head", "" if H[i]!=h or L[i]==l else "label"]+=1
                e=i==len(W)-1; Q["final" if e else "medial","n"]+=1; Q["final" if e else "medial","ok"]+=H[i]==h
for k,a in sorted(A.items()): print(k,"sentences",a[0]/3,"root right %.1f%% root type right %.1f%%"%(100*a[1]/a[0],100*a[2]/a[0]))
print({k:round(v/3) for k,v in err.most_common()}); print({k:round(v/3) for k,v in Q.items()})
