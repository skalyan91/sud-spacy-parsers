import sys; sys.path.insert(0,"scripts/sa_joint"); from jm import *
T,K,th,seed=3,10,.003,int(sys.argv[2]); torch.set_num_threads(3)
trn=load("jktrain"); lab=load("dev","rl3_")["labels"]; li={l:i for i,l in enumerate(lab)}; voc=mp.build_vocab([list(v) for v in trn["LV"]]+[list(v) for r in trn["sents"] for v in r["gv"]])
net=train(prep(trn,voc,K,li,th),voc,len(lab),T,seed=seed); torch.save(dict(sd=net.state_dict(),voc=voc),f"{S}/jw_s{seed}.pt"); print("FITDONE",flush=True)
