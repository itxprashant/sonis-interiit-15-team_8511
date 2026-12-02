"""Fresh stem/case and explicit non-commitment stress examples, not natural test speech."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_generation.data.retrieval_research.build import digest
from dataset_generation.data.retrieval_research.supervision import read, write
from shared.rng import rng_for

from .role_constructions import sha

CLITICS = {"ID":["பதிவு எண்தான்","பொருளின் குறியீடுதான்","பயனர் அடையாளம்தான்","கோப்பு இலக்கம்தான்"],
           "Q":["பொருட்களின் எண்ணிக்கைதான்","சரக்கின் அளவுதான்","இன்றைய மொத்தம்தான்","வந்தவற்றின் எண்ணிக்கைதான்"]}
OBJECTS = {"ID":["பதிவு எண்ணை","பொருளின் குறியீட்டை","பயனர் அடையாளத்தை","கோப்பு இலக்கத்தை"],
           "Q":["பொருட்களின் எண்ணிக்கையை","சரக்கின் அளவை","இன்றைய மொத்தத்தை","வந்தவற்றின் எண்ணிக்கையை"]}
# On these clauses the narrow reader is not licensed to override the incumbent.
NEAR = ("எண்ணெய் விலை","அளவுகோல் விலை","எண்ணற்ற காரணங்கள்","மொத்தவிற்பனை விலை",
        "குறியீட்டியல் பாடம்","அடையாளமற்ற கோப்பு","மொத்தத்தில் நிலவரம்","அளவில்லாத செலவு")
REJECT = ("பதிவு எண் அல்ல","விற்பனை மொத்தம் அல்ல","அடையாளம் இல்லை","பொருட்களின் எண்ணிக்கை இல்லை",
          "குறியீடு அல்ல","கோப்பு இலக்கம் அல்ல","மீதமுள்ள அளவு அல்ல","சேவை எண் அல்ல")
CONFLICT = ("பதிவு எண் அல்லது எண்ணிக்கை","மொத்தம் அல்லது இலக்கம்","அளவு அல்லது குறியீடு","அடையாளம் அல்லது மொத்தம்")


def create(original, out):
    if out.exists():raise ValueError("fresh stress pack required")
    prior={"train":"650ad9c7fdf9b080e59fc6523fe0380f1785f00cdde7af49060e1714acf62fcd",
           "development":"080c7ed70681ec796ce35e667198e8b466eb9ea716606d72ff10e1fda80b6695"}
    used=set();old_sources=set()
    for s,h in prior.items():
        f=original/(s+".jsonl")
        if sha(f)!=h:raise ValueError("changed prior pack")
        for r in read(f):
            old_sources.add(r["id"]);used.update(int(t["digits"]) for t in r["targets"] if "digits" in t)
    rng=rng_for("fresh_tamil_reader_support_v1");rows=[]
    def add(fmt, cue, kind, role):
        for k in range(4):
            while (v:=rng.randrange(111,9999)) in used:pass
            used.add(v);n=str(v).zfill(5) if k%2==0 else str(v)
            before,after=fmt.replace("{cue}",cue).split("{n}");text=before+n+after
            rows.append({"id": digest(text),"text": text,"family": kind,"want": role,"digits": n,"span": [len(before),len(before)+len(n)]})
    for r in ("ID","Q"):
        for c in CLITICS[r]:
            add("உறுதிசெய்தபின் சொல்கிறேன்: {n} என்பது {cue}.",c,"clitic",r)
        for c in OBJECTS[r]:
            add("இப்போது {cue} {n} எனப் பதிவிட்டோம்.",c,"object_case",r)
    for kind,v,fmt in (("near_word",NEAR,"இங்கே {n} என்று இருப்பது {cue} பற்றிய பதிவு."),
                       ("negation",REJECT,"இந்த {n} என்பது {cue}."),
                       ("conflict",CONFLICT,"{n} என்பது {cue} எனத் தெளிவில்லை.")):
        for c in v:add(fmt,c,kind,"abstain")
    assert len(rows)==144 and len({r["id"] for r in rows})==144 and not old_sources&{r["id"] for r in rows}
    out.mkdir(parents=True);write(out/"stress.jsonl",rows)
    res={"rows": len(rows),"prior": prior,"stress_sha": sha(out/"stress.jsonl"),"used_natural_holdout": False}
    (out/"manifest.json").write_text(json.dumps(res,sort_keys=True,indent=2,ensure_ascii=False)+"\n",encoding="utf-8");return res


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--original",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();print(create(a.original,a.out))
