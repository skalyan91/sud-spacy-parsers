import pickle,sys,random; from collections import Counter,defaultdict
J=sys.argv[1]; O=pickle.load(open(J+"/ev/pred_dev.pkl","rb")); b=lambda l:l.split("@")[0]
meta=[];cur={}
for line in open("assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-dev.relabeled_rules.conllu"):
    if line.startswith("# "): k,_,v=line[2:].strip().partition(" = "); cur[k]=v
    elif not line.strip() and cur: meta.append(cur);cur={}
# whole-sentence outcome and error propagation: wrong root -> rest of sentence
c=defaultdict(lambda:[0,0,0]); ex=Counter()
for o in O:
    n=len(o["hl"]); R={i for i,(h,_) in enumerate(o["hl"]) if h==0}
    for s in range(3):
        H,L=o["jo"][s]; r={i for i,h in enumerate(H) if h==0}; ok=[H[i]==h for i,(h,l) in enumerate(o["hl"])]; k="root right" if r==R else "extra roots" if r>R else "root wrong"
        t=c[k]; t[0]+=1; t[1]+=n; t[2]+=sum(H[i]==h and L[i]==l for i,(h,l) in enumerate(o["hl"])); ex["sent"]+=1; ex["exact"]+=all(H[i]==h and L[i]==l for i,(h,l) in enumerate(o["hl"])); ex["uexact"]+=all(ok)
for k,t in c.items(): print(k,"sentences %.1f%% tokens %.1f%% LAS %.1f"%(100*t[0]/ex["sent"],100*t[1]/sum(x[1] for x in c.values()),100*t[2]/t[1]))
print("whole sentence right %.1f%%, all heads right %.1f%%"%(100*ex["exact"]/ex["sent"],100*ex["uexact"]/ex["sent"]))
# unanimous errors: do all three seeds make the SAME mistake?
u=Counter(); pool=[]
for o,m in zip(O,meta):
    for i,(h,l) in enumerate(o["hl"]):
        P=[(o["jo"][s][0][i],o["jo"][s][1][i]) for s in range(3)]
        if all(p!=(h,l) for p in P): u["all wrong"]+=1; u["identical"]+=len(set(P))==1; 
        if len(set(P))==1 and P[0]!=(h,l): pool.append((o,m,i,P[0]))
print(dict(u)); random.seed(11)
for o,m,i,(ph,pl) in random.sample(pool,60):
    W=lambda x:o["words"][x-1]+f"[{x}]" if x else "ROOT"; h,l=o["hl"][i]; g,r=o["gv"][i],o["rd"][0][i]
    print(m["citation_text"],m["sent_id"],"|"," ".join(f"{w}[{k+1}]" if k+1 in(i+1,h,ph) else w for k,w in enumerate(o["words"]))[:230],"\n     ",W(i+1),"GOLD",W(h),l,"PRED",W(ph),pl,"" if g==r else "MORPH "+"/".join(x for x in g if x)+" -> "+"/".join(x for x in r if x))
