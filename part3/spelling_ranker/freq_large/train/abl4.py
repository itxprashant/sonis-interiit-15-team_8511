"""lora64-style ranker that also sees a word-frequency table. python abl4.py <arm> <out> --data D --tagger T --models M --table T.json.gz [--k 6 --feat 1 --sort 1]
Frequency features are leave-one-out for training rows (the row's own gold is not counted) and dropped for 15% of training rows."""
import argparse, collections, gzip, json, os, random, time, torch, torch.nn as nn, types
import abl3
from abl3 import evaluate, write, build, print
from keys import eq1, eq2
CTX={"hi":["{w}","मुझे {w} चाहिए","आपका {w} ready है sir","एक {w} और दो"],"ta":["{w}","எனக்கு {w} வேணும்","உங்க {w} ready sir","ஒரு {w} order பண்ணுங்க"]}
WS={"hi":.2,"ta":.3}
memo={}
def k2(L,w):
    x=(L,w)
    if x not in memo: memo[x]=eq2(L,w)
    return memo[x]
def tables(p):
    import math
    T=json.load(gzip.open(p,"rt")); out={}
    for L in ("hi","ta"):
        bg,ch=collections.Counter(),collections.Counter()
        for s,c in T[L].items():
            for w,n in c.items(): (ch if s=="chat" else bg)[k2(L,w)]+=n
        out[L]=(bg,ch)
    return out
def prep(r,T,K,sort,train):
    import math
    L=r["lang"];bg,ch=T[L];cs=r["cands"][:16];ks=[k2(L,x) for x in cs];b=[bg.get(k,0) for k in ks];c=[ch.get(k,0) for k in ks]
    if train:
        g=k2(L,r["gold"])
        for i,k in enumerate(ks):
            if k==g: b[i]=max(0,b[i]-1);c[i]=max(0,c[i]-1)
    f=r["feat"][:16];lb=[math.log(x+.5) for x in b];lc=[math.log(x+.5) for x in c]
    sc=[f[i]+WS[L]*math.log(b[i]+5*c[i]+.5) for i in range(len(cs))]; o=sorted(range(len(cs)),key=lambda i:-sc[i]) if sort else list(range(len(cs))); o=o[:K]
    mb,mc,f0=max(lb),max(lc),f[0]
    r["cands"]=[cs[i] for i in o];r["feat"]=[f[i] for i in o];r["order"]=o
    r["xf"]=[[f[i]-f0,lb[i],lb[i]-mb,lc[i],lc[i]-mc,float(b[i]==0),float(c[i]==0),i/15.] for i in o]
def load(paths,T,K,sort,train,cap=0,langs=("hi","ta")):
    out=[]
    for p in paths:
        g=[]
        for l in open(p,encoding="utf-8"):
            r=json.loads(l);L=r["lang"]
            if L not in langs or len(r["cands"])<2: continue
            g.append(r)
        if cap and len(g)>cap: random.Random(0).shuffle(g);g=g[:cap]
        for r in g:
            L=r["lang"];near=set(r.get("near",[]));prep(r,T,K,sort,train);g1,g2=eq1(L,r["gold"]),k2(L,r["gold"])
            a2=[i for i,x in enumerate(r["cands"]) if k2(L,x)==g2]
            if train and not a2: continue
            q=dict(left=r["left"],right=r["right"],orig=r["orig"],cands=r["cands"],feat=r["feat"],xf=r["xf"],a2=a2,lang=L)
            if not train: q.update(id=r["id"],a1=[i for i,x in enumerate(r["cands"]) if eq1(L,x)==g1],near=[i for i,j in enumerate(r["order"]) if j in near] or a2,cap=r["orig"][:1].isupper(),order=r["order"])
            out.append(q)
    return out
class Coder4(abl3.Coder):
    def batch(s,rows,device):
        *xs,pos=super().batch(rows,device); K=max(len(r["cands"]) for r in rows); X=torch.zeros(len(rows),K,8)
        for i,r in enumerate(rows): X[i,:len(r["cands"])]=torch.tensor(r["xf"])
        return xs+[X.to(device),pos]
class Net4(nn.Module):
    def __init__(s,base,feat):
        super().__init__(); s.enc,s.kind,s.bert=base.enc,base.kind,base.bert; s.a,s.w=base.a,base.w; s.feat=feat
        if feat: s.mlp=nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,1)); nn.init.zeros_(s.mlp[2].weight); nn.init.zeros_(s.mlp[2].bias)
        s.drop=.15
    def forward(s,ids,att,tt,sp,last,slot,feat,xf,amp):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
            kw=dict(input_ids=ids,attention_mask=att); 
            if s.bert: kw["token_type_ids"]=tt
            h=s.enc(**kw).last_hidden_state
        h=h.float();c=torch.cat([h.new_zeros(h.size(0),1,h.size(2)),h.cumsum(1)],1);x=(c[sp[:,0],sp[:,2]]-c[sp[:,0],sp[:,1]])/(sp[:,2]-sp[:,1]).clamp(min=1).unsqueeze(-1)
        ok=slot>=0;sc=s.w(x[slot.clamp(min=0)]).squeeze(-1)+s.a*feat
        if s.feat:
            e=s.mlp(xf).squeeze(-1)
            if s.training: e=e*(torch.rand(e.size(0),1,device=e.device)>s.drop)
            sc=sc+e
        return sc.masked_fill(~ok,-1e4)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("arm");ap.add_argument("out")
    for n in ("data","tagger","models","table"): ap.add_argument("--"+n)
    ap.add_argument("--k",type=int,default=6);ap.add_argument("--feat",type=int,default=1);ap.add_argument("--sort",type=int,default=1);ap.add_argument("--steps",type=int,default=20000);ap.add_argument("--bs",type=int,default=32);ap.add_argument("--hours",type=float,default=2.5);ap.add_argument("--seed",type=int,default=1);ap.add_argument("--eval_every",type=int,default=2500);ap.add_argument("--limit",type=int,default=0);ap.add_argument("--train",default="train_nat.jsonl")
    a=ap.parse_args();os.makedirs(a.out,exist_ok=True);torch.manual_seed(a.seed);random.seed(a.seed);dev="cuda";D=a.data;T=tables(a.table);t00=time.time()
    rows=load([f"{D}/{a.train}"],T,a.k,a.sort,True);rows=rows[:a.limit] if a.limit else rows;print("rows",len(rows),"prep",round(time.time()-t00),"s",flush=True)
    devs={f"{n}:{L}":load([f"{D}/dev_{n}.jsonl"],T,a.k,a.sort,False,2500 if not a.limit else 64,(L,)) for n in ("eval","dakshina") for L in ("hi","ta")}
    base,c0,lr,mode=build(a.arm,a,"cpu"); net=Net4(base,a.feat).to(dev);coder=Coder4(c0.tok,c0.kind,c0.bert)
    P=[(n,p) for n,p in net.named_parameters() if p.requires_grad];head=[p for n,p in P if not n.startswith("enc.")];body=[p for n,p in P if n.startswith("enc.")]
    opt=torch.optim.AdamW([dict(params=body,lr=lr),dict(params=head,lr=5e-4)],weight_decay=.01);bl=[g["lr"] for g in opt.param_groups]
    print(a.arm,"k",a.k,"feat",a.feat,"sort",a.sort,"trainable M",round(sum(p.numel() for _,p in P)/1e6,2),{k:len(v) for k,v in devs.items()},flush=True)
    rng=random.Random(a.seed);order=list(range(len(rows)));rng.shuffle(order);at=0;run=0.;t0=time.time();best=-1;log=[];step=0;prog=0.;nxt=a.eval_every;net.train();sd=None
    while prog<1:
        step+=1;prog=max(step/a.steps,(time.time()-t0)/3600/a.hours);f=min(step/max(1,a.steps//20),max(0.,(1-prog)/.95))
        for g,b in zip(opt.param_groups,bl): g["lr"]=b*f
        if at+a.bs>len(order): rng.shuffle(order);at=0
        part=[rows[j] for j in order[at:at+a.bs]];at+=a.bs;*xs,pos=coder.batch(part,dev);t=net(*xs,True).float()
        loss=(torch.logsumexp(t,-1)-torch.logsumexp(t.masked_fill(~pos,-1e4),-1)).mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_([p for _,p in P],1.0);opt.step();run+=loss.item()
        if step%100==0: print(step,round(run/100,4),round(time.time()-t0),flush=True);run=0.
        if step>=nxt or prog>=1:
            nxt=step+a.eval_every;res={n:evaluate(net,coder,g,dev,True)[n.split(":")[1]] for n,g in devs.items()};net.train();sc=sum(x["ok"] for x in res.values())/4;log.append(dict(step=step,score=sc,res=res));print("dev",step,round(sc,2),{n:(x["ok"],x["reach"]) for n,x in res.items()},"a",round(float(net.a),2),flush=True)
            if sc>best: best=sc;sd={n:p.detach().cpu().clone() for n,p in P}
            write(lambda p:open(p,"w").write(json.dumps(dict(vars(a),log=log,best=best,seconds=time.time()-t0))),f"{a.out}/log.json")
    write(lambda p:torch.save(sd,p),f"{a.out}/best.pt");net.load_state_dict({n:p.to(dev) for n,p in sd.items()},strict=False);final={}
    if hasattr(net.enc,"save_pretrained") and hasattr(net.enc,"peft_config"):
        net.enc.save_pretrained(f"{a.out}/adapter"); torch.save({n:p.detach().cpu() for n,p in net.named_parameters() if p.requires_grad and "lora_" not in n},f"{a.out}/head.pt"); print("adapter saved",f"{a.out}/adapter",flush=True)
    for n in ("dev_eval","dev_dakshina","test_eval","test_dakshina"):
        g=load([f"{D}/{n}.jsonl"],T,a.k,a.sort,False,64 if a.limit else 0);d={};final[n]=evaluate(net,coder,g,dev,True,dump=d);print(n,json.dumps(final[n]),flush=True)
        write(lambda p:gzip.open(p,"wt").write(json.dumps({i:[r_o,d[i]] for i,r_o in ((r["id"],r["order"]) for r in g) if i in d})),f"{a.out}/scores_{n}.json.gz");write(lambda p:open(p,"w").write(json.dumps(final)),f"{a.out}/final.json")
    g=[]
    for i,r in enumerate(json.load(gzip.open("runs/conf/probe.json.gz","rt"))):
        t=CTX[r["L"]][r["ti"]].split();j=t.index("{w}");q=dict(id=i,lang=r["L"],orig=r["w"],left=t[:j],right=t[j+1:],cands=r["cands"],feat=r["feat"],gold="");prep(q,T,a.k,a.sort,False);q["a2"]=[];g.append(q)
    out={};net.eval()
    with torch.no_grad():
        for s in range(0,len(g),64):
            *xs,_=coder.batch(g[s:s+64],dev);t=net(*xs,True).float()
            for q,v in zip(g[s:s+64],t.tolist()): out[str(q["id"])]=[q["order"],[round(z,3) for z in v[:len(q["cands"])]]]
    write(lambda p:gzip.open(p,"wt").write(json.dumps(out)),f"{a.out}/scores_probe.json.gz");print("DONE",a.arm,flush=True)
if __name__=="__main__": main()
