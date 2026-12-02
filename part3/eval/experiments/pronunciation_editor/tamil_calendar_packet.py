"""Generate and blind date-noun regressions and matched year-shaped Tamil role controls."""
from __future__ import annotations

import argparse
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import write
from frontend.experiments.pronunciation_editor.tamil_full_frontend import (
    fingerprint,
    sources,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_policy_actual import NAT


def build(natural, out):
    if out.exists():
        raise ValueError("new packet required")
    texts = {r["id"]:r["text"] for r in sources(natural,NAT)}
    targets = []
    def add(text, **fields):
        i = fingerprint(text)
        if i in texts:
            raise ValueError("duplicate raw reply")
        texts[i] = text
        targets.append(dict(id=i, **fields))
    for year in ("", "2016 "):
        for month in ("ஜனவரி", "அக்டோபர்"):
            for digits, day in (("5","ஐந்தாம்"), ("22","இருபத்திரண்டாம்")):
                for ordinal in ("ம்","ஆம்"):
                    for noun in ("தேதி","தேதியில்","தேதிக்கு"):
                        for trail in (", அடுத்த பதிவு.", ". பட்டியல் முடிந்தது."):
                            start = "அறிவிப்பு: "
                            raw = start + year + month + " " + digits + ordinal + " " + noun + trail
                            spoken = start + ("இரண்டாயிரத்துப் பதினாறு " if year else "") + month + " " + day + " " + noun + trail
                            add(raw, cohort="date", expected=spoken, noun=noun, spoken_day=day, month=month, written_year=year.strip(), trail=trail)
    for year in ("", "2016 "):
        for month in ("ஜனவரி", "அக்டோபர்"):
            for d, day in (("5","ஐந்தாம்"), ("22","இருபத்திரண்டாம்")):
                for sep in (". தேதி மாறியது.", " தேதி, தேதி மாறியது."):
                    text = year + month + " " + d + "ம்" + sep
                    pre = ("இரண்டாயிரத்துப் பதினாறு " if year else "") + month + " " + day
                    expected = pre + (" தேதி" if sep.startswith(".") else "") + sep
                    add(text, cohort="keep_repetition", expected=expected, explicit_sentence_boundary=sep.startswith("."))
    for k in (1904,1917,1936,1948,1962,1979,1987,1992,2008,2018,2031,2075):
        d = str(k)
        for role, pre, post in (("ID","இன்று கிடைத்த பதிவு எண்: ","."),
                                ("Q","சம்பந்தப்பட்ட பொருட்களின் எண்ணிக்கை: ","."),
                                ("year","இதனை "," அக்டோபர் மாதத்தில் பதிவு செய்தார்கள்.")):
            add(pre+d+post, cohort="year_role", role=role, digits=d, bounds=[len(pre),len(pre)+4])
    if (len(targets),len(texts))!=(148,217):
        raise ValueError("incorrect frozen matrix")
    out.mkdir(parents=True)
    write(out/"sources.jsonl",[{"id": k,"text": texts[k]} for k in sorted(texts)])
    write(out/"targets.jsonl",sorted(targets,key=lambda r:r["id"]))
    receipt = {"sources": sha(out/"sources.jsonl"),"targets": sha(out/"targets.jsonl"),"n": 217,"natural": 69,"date": 96,"repetition": 16,"matched_roles": 36}
    write_json(out/"manifest.json",receipt)
    return receipt


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--natural",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();print(build(a.natural,a.out))
