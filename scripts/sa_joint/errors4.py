import pickle,sys; from collections import Counter,defaultdict
J=sys.argv[1]; O=pickle.load(open(J+"/ev/pred_dev.pkl","rb")); b=lambda l:l.split("@")[0]; N=sum(len(o["hl"]) for o in O)
T=defaultdict(lambda:[0,0,0,0]); E=3*N-sum(o["jo"][s][0][i]==h and o["jo"][s][1][i]==l for o in O for s in range(3) for i,(h,l) in enumerate(o["hl"]))
def add(k,o,i):
    h,l=o["hl"][i]
    for s in range(3): t=T[k]; H,L=o["jo"][s]; a=H[i]==h; t[0]+=1; t[1]+=a; t[2]+=a and L[i]==l
for o in O:
    P=[g[0] for g in o["gv"]]; hl=o["hl"]; n=len(hl); fin=any(g[0] in("VERB","AUX") and g[6] for g in o["gv"]); it=any(x=="iti" for x in o["lem"]); el="_" in o["words"]
    kids=defaultdict(list); [kids[h].append((i,l)) for i,(h,l) in enumerate(hl)]
    for i,(h,l) in enumerate(hl):
        w=o["lem"][i]
        add("sentence: has finite verb" if fin else "sentence: no finite verb",o,i); add("sentence: has iti" if it else "sentence: no iti",o,i); add("sentence: has elided _" if el else "sentence: no elided _",o,i)
        if h==0: add("root: "+("finite/other verb" if P[i] in("VERB","AUX") else "nominal or other"),o,i)
        if w=="iti": add("token iti",o,i)
        if l=="conj:coord": add("conj:coord, "+("with cc" if any(x=="cc" for _,x in kids[i+1]) or any(x=="cc" for _,x in kids[h]) else "asyndetic"),o,i)
        if b(l)=="mod" and P[i] in("NOUN","PRON","PROPN","ADJ") : add("mod, "+(o["gv"][i][1] or "caseless")+" nominal",o,i)
        if o["gv"][i][5]=="Conv": add("converb",o,i)
        if o["gv"][i][5]=="Part": add("participle",o,i)
        if w=="yad": add("relative yad",o,i)
        if l=="subj" : add("subj of "+("verb" if h and P[h-1] in("VERB","AUX") else "nominal predicate"),o,i)
        if P[i]=="ADV" or P[i]=="PART": add("adverbs and particles",o,i)
for k,t in sorted(T.items()): print(f"{k:34s} n={t[0]//3:5d} UAS {100*t[1]/t[0]:.1f} LAS {100*t[2]/t[0]:.1f} share of errors {100*(t[0]-t[2])/E:.1f}%")
