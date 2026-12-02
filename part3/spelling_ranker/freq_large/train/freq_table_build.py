import sys,os,re,json,glob,collections,unicodedata,gzip
sys.path.insert(0,"/tmp/pa_spell")
import pyarrow.parquet as pq
H=os.path.expanduser("~/interiit"); RAW=H+"/translit_research/ranker_head/raw"; RX={"hi":re.compile(r"[ऀ-ॿ‌‍]+"),"ta":re.compile(r"[஀-௿‌‍]+")}
nfc=lambda s:unicodedata.normalize("NFC",s); key=lambda s:re.sub(r"[\W_]+","",nfc(s))
DIG=re.compile(r"^[।॥०-९௦-௯]+$")
block=set()
for L in ("hi","ta"):
    for p in glob.glob(f"{H}/dataset/dakshina/**/{L}/romanized/*native*",recursive=True)+glob.glob(f"{H}/dataset/dakshina/**/{L}*romanized*",recursive=True)+glob.glob(f"{H}/dataset/dakshina/**/{L}.romanized*",recursive=True):
        if os.path.isfile(p):
            for l in open(p,encoding="utf-8",errors="ignore"):
                for c in l.rstrip("\n").split("\t"):
                    if len(c.split())>=4: block.add(key(c))
for n in ("dev_dakshina","test_dakshina"):
    pass
print("blocked dakshina sentences",len(block),flush=True)
def col(p,c):
    f=pq.ParquetFile(p)
    for g in range(f.num_row_groups): yield from f.read_row_group(g,columns=[c]).column(0).to_pylist()
split=lambda t:re.split(r"(?<=[.!?।])\s+|\n+",t or "")
def raw(L):
    yield from (t[L] for t in col(f"{RAW}/opus-100/en-{L}/train-00000-of-00001.parquet","translation"))
def src(L):
    yield "opus",raw(L)
    yield "samanantar",col(glob.glob(f"{RAW}/samanantar/{L}/*.parquet")[0],"tgt")
    if L=="hi":
        for n in ("anudesh","oasst1","lm_sys","dolly"): yield "instruct",(s for ms in col(f"{RAW}/indic-instruct-data-v0.1/{n}/hi-00000-of-00001.parquet","messages") for m in ms for s in split(m["content"]))
    yield "sentiment",(s for sp in ("test","validation") for l in open(f"{RAW}/IndicSentiment/data/{sp}/{L}.json",encoding="utf-8") if l.strip() for s in split(json.loads(l).get("INDIC REVIEW")))
    def web():
        for f in (f"sents_{L}.jsonl",f"sents_{L}_web.jsonl"):
            for l in open(f"{H}/translit_research/ranker_head/{f}"):
                r=json.loads(l)
                if r.get("split")=="train" and not str(r["source"]).startswith("cucom"): yield " ".join(r["tokens"])
    yield "web",web()
for L in ("hi","ta"):
    out={}
    for name,it in src(L):
        c=out.setdefault(name,collections.Counter()); seen=out.setdefault(name+"_s",set()); n=0
        for s in it:
            if not s: continue
            k=hash(key(s))
            if k in seen or key(s) in block: continue
            seen.add(k); n+=1
            for w in RX[L].findall(nfc(s)):
                w=w.strip("‌‍")
                if w and not DIG.match(w) and "।" not in w and len(w)<=40: c[w]+=1
        print(L,name,"sentences",n,"tokens",sum(c.values()),"types",len(c),flush=True)
    c=collections.Counter()      # real chat golds (train only)
    for f in ("train_nat.jsonl",):
        for l in open(f"{H}/translit_final/data/final/{f}",encoding="utf-8"):
            r=json.loads(l)
            if r["lang"]==L and r.get("kind")=="real" and not str(r["source"]).startswith("cucom"): c[nfc(r["gold"])]+=1
    out["chat"]=c; print(L,"chat golds",sum(c.values()),len(c),flush=True)
    d={}
    for l in open(f"{H}/dataset/aksharantar/{'hin' if L=='hi' else 'tam'}/{'hin' if L=='hi' else 'tam'}_train.json",encoding="utf-8"):
        r=json.loads(l)
        if r.get("source")!="Dakshina": d[nfc(r["native word"])]=1
    print(L,"aksharantar types",len(d),flush=True)
    res={n:{w:m for w,m in x.items() if m>1 or n=="chat"} for n,x in out.items() if not n.endswith("_s")}
    json.dump(res,gzip.open(f"/tmp/ft_{L}.json.gz","wt"),ensure_ascii=False)
    with gzip.open(f"/tmp/aks_{L}.txt.gz","wt") as f: f.write("\n".join(d))
