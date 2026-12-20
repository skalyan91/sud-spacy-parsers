# dev predictions: scorer-only and joint, 3 parser seeds -> pred_dev.pkl
import sys; sys.path.insert(0,"scripts/sa_joint"); from jm import *
import seg_code,spacy,train_arcfactored as tr,train_morph_pair as tm
K,T,uw,b=6,3,.5,.6; torch.set_num_threads(4)
z=torch.load(f"{S}/jn_jktrain_T3_s0.pt",weights_only=False); D=load("dev","rl3_"); lab=D["labels"]; li={l:i for i,l in enumerate(lab)}; LV=D["LV"]
net=Net(z["voc"],len(lab)); net.load_state_dict(z["sd"]); net.eval(); items=prep(D,z["voc"],K,li)
R=sys.argv[1]; pre="training_sa_arcfactored_rl3"; meta=json.load(open(pre+"_s0/meta.json")); nlp=spacy.load(meta["src"]); cfg=tr.LANGS["sa"]
gold=tr.explode_sentences(tr.load("sa","dev",nlp)); docs=[]
for g in gold:
    d=tr.input_doc(nlp,g,cfg["tokeniser_inputs"])
    for x in meta["upstream"]: nlp.get_pipe(x)(d)
    docs.append(d)
out=[dict(words=x["r"]["words"],hl=x["r"]["hl"],gv=x["r"]["gv"],p0=[LV[j] for j in x["r"]["idx"][:,0]],cand=x["gold"].any(1),lem=[t.lemma_ for t in g],sc=[],jo=[],rd=[]) for x,g in zip(items,gold)]
for s in range(3):
    P=tm.load_parser(nlp,f"{pre}_s{s}"); P.morph_pair=mp.MorphPair.from_disk(f"{R}/mp3/rl3_s{s}_tuned.npz")
    for o,d in zip(out,docs):
        h,l,_=P._decode(P.encoder.predict([d])[0],d); o["sc"].append((list(map(int,h)),list(l)))
with torch.no_grad():
  for x,o in zip(items,out):
    r=x["r"]; c=collate([x]); Z=net(c["ids"],c["hs"],c["ds"],c["geo"],c["pi"],c["qd"],c["qh"]); n=x["n"]
    for s in range(3):
        lp,rb=bp(b*Z,c,uw,T,torch.tensor(r["base"][s][x["h"],x["d"]])); C=lp.numpy(); q=np.full((n+1,n+1),NEG*1.); q[x["h"],x["d"]+1]=C.max(-1); L=np.zeros((n+1,n),int); L[x["h"],x["d"]]=C.argmax(-1); h=mst(q)[1:]
        o["jo"].append((h.tolist(),[lab[j] for j in L[h,np.arange(n)]])); pk=rb[0].argmax(-1).numpy(); o["rd"].append([LV[r["idx"][i,pk[i]]] for i in range(n)])
pickle.dump(out,open(f"{S}/pred_dev.pkl","wb"))
for k in("sc","jo"): print(k,[round(100*sum(a==g[0] and l==g[1] for o in out for a,l,g in zip(*o[k][s],o["hl"]))/sum(len(o["hl"]) for o in out),2) for s in range(3)])
