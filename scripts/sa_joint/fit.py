import sys; from jm import *
tr_,T,seed=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); K=6; torch.set_num_threads(3)
D=load(tr_); lab=load("dev","rl3_")["labels"]; li={l:i for i,l in enumerate(lab)}; voc=mp.build_vocab([list(v) for v in D["LV"]]+[list(v) for r in D["sents"] for v in r["gv"]])
it=prep(D,voc,K,li); net=train(it,voc,len(lab),T,seed=seed); torch.save(dict(sd=net.state_dict(),voc=voc),f"{S}/jn_{tr_}_T{T}_s{seed}.pt")
