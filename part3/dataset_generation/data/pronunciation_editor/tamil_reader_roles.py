"""Authored Tamil support replies with two identical numerals and distinct factual roles."""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from dataset_generation.data.retrieval_research.build import digest
from dataset_generation.data.retrieval_research.supervision import write
from shared.rng import rng_for

from .role_constructions import sha

ID_TRAIN = ("பதிவு எண்", "விண்ணப்பக் குறியீடு", "கோப்பு இலக்கம்", "பயனர் அடையாளம்",
            "முன்பதிவுக் குறியெண்", "பொருளின் குறியீடு", "சேவை எண்", "ரசீது இலக்கம்")
Q_TRAIN = ("பொருட்களின் எண்ணிக்கை", "விற்பனை மொத்தம்", "மீதமுள்ள அளவு", "வந்தவை மொத்தம்",
           "விண்ணப்பங்களின் எண்ணிக்கை", "பதிவான அளவு", "வரிசைகளின் எண்ணிக்கை", "வழங்கிய அளவு")
ID_NEW_FORM = ("பதிவு எண்ணாக", "விண்ணப்பக் குறியீடாக", "கோப்பு இலக்கமாக", "பயனர் அடையாளமாக")
Q_NEW_FORM = ("பொருட்களின் எண்ணிக்கையாக", "விற்பனை மொத்தமாக", "மீதமுள்ள அளவாக", "வந்தவற்றின் மொத்தமாக")
ID_NEW_HEAD = ("வரிசை டோக்கன்", "ரகசிய பின்", "உள்நுழைவு ஓடிபி", "சேவை டிக்கெட்")
Q_NEW_HEAD = ("இன்றைய கையிருப்பு", "நாளின் வரவு", "மிச்சமிருக்கும் இருப்பு", "கிடைத்த பிரதிகள்")
TRAIN_FRAMES = (
    ("பதிவில் உள்ள விவரங்கள்: ", "{c}: {n}", "; ", "{c}: {n}", "."),
    ("இரு விவரங்கள் தரப்பட்டுள்ளன. ", "{n} என்பது {c}", "; ", "{n} என்பது {c}", "."),
    ("நேற்றைய அறிக்கையில் ", "{c} {n} என உள்ளது", "; ", "{n} என்பது {c}", "."),
    ("கவனிக்கவும்: ", "{n} என்பது {c}", ". அடுத்து ", "{c} {n} என உள்ளது", "."),
)
DEV_FRAMES = (
    ("பட்டியலைச் சரிபார்த்தேன். ", "{c}: {n}", "; அடுத்த பதிவு: ", "{c}: {n}", "."),
    ("திரையில் ", "{n} என்று காட்டப்படுவது {c}", "; அதன் கீழே ", "{n} என்று காட்டப்படுவது {c}", "."),
    ("இன்றைய தகவல்: ", "{c} {n} எனக் காட்டப்படுகிறது", "; ", "{n} என்று இருப்பது {c}", "."),
    ("குறித்துக் கொள்ளுங்கள்: ", "{n} என்று இருப்பது {c}", ". மேலும் ", "{c} {n} எனக் காட்டப்படுகிறது", "."),
)
FORM_FRAMES = (
    ("திரையில் ", "{c} {n} குறிப்பிடப்பட்டுள்ளது", "; அடுத்த வரியில் ", "{c} {n} குறிப்பிடப்பட்டுள்ளது", "."),
    ("விவரங்கள் வந்தன. ", "{n} என்பது {c} உள்ளது", "; ", "{n} என்பது {c} உள்ளது", "."),
    ("அறிக்கையில் ", "{c} {n} உள்ளது", "; மேலும் ", "{n} என்பது {c} உள்ளது", "."),
    ("சரிபார்ப்பில் ", "{n} என்பது {c} இருக்கிறது", "; அடுத்ததாக ", "{c} {n} இருக்கிறது", "."),
)
GUARDS = (
    "தேதி 12/05/2026; நேரம் 08:30.", "தேதி 2026-11-18 அன்று முடிவாகும்.", "காலம் 09:04 முதல் 11:30 வரை.",
    "தொடர்பு: +91 98765 43210.", "தொலைபேசி 044-23456789.", "PIN 600001, முகவரியைச் சரிபார்க்கவும்.",
    "பொருள் AB-00804 இன்று வந்தது.", "ஆர்டர் TXN8042 பதிவு செய்யப்பட்டது.", "கணக்கு 1234/5678 என உள்ளது.",
    "எடை 804 kg; நீளம் 537 mm.", "அளவு 804% அல்ல.", "வெப்பநிலை -804 டிகிரி.",
    "கட்டணம் ரூ. 200–400 வரை.", "விலை ரூ. 200 கோடி முதல் ரூ. 300 கோடி வரை.", "கடன் −ரூ. 804 கோடி.",
    "வாடகை ₹804/kg வசூலிக்கப்பட்டது.", "விகிதம் 804:537.", "ஓட்டம் 804.537 கிமீ.",
    "அஞ்சல் குறியீடு 600042.", "தொகை USD 804.50 எனத் தெரிகிறது.", "இருப்பிடம் A804B இன்று மாறியது.",
    "பதிவு 00804-537 என உள்ளது.", "கட்டணம் ரூ.2 கோடியை எட்டியது.", "விலை ரூ. 2 கோடி 50 லட்சம்.",
)


def clause(fmt, cue, value):
    left, right = fmt.replace("{c}", cue).split("{n}")
    return left + value + right, [len(left), len(left)+len(value)]


def create(out):
    if out.exists():
        raise ValueError("fresh pack required")
    out.mkdir(parents=True)
    rng = rng_for("tamil_reader_roles_v1")
    used = set()

    def number(i):
        width = (3, 4, 5)[i % 3]
        padded = i % 2 == 0
        places = width - int(padded)
        while True:
            val = rng.randrange(10**(places-1), 10**places)
            if val not in used:
                used.add(val)
                return str(val).zfill(width)

    def build(split, strata, reps):
        rows = []
        for stratum, ids, qs, frames in strata:
            for f, (intro, left, joiner, right, tail) in enumerate(frames):
                for k, ic in enumerate(ids):
                    for u in range(reps):
                        j = len(rows)//2
                        n = number(j)
                        qc = qs[(k + u + f) % len(qs)]
                        for swap in (False, True):
                            text, targets = intro, []
                            for fmt, cue, role, end in ((left, qc if swap else ic, "Q" if swap else "ID", joiner),
                                                        (right, ic if swap else qc, "ID" if swap else "Q", tail)):
                                phrase, (a,b) = clause(fmt,cue,n)
                                targets.append({"role": role, "bounds": [len(text)+a,len(text)+b], "digits": n})
                                text += phrase + end
                            if (u+k+f) % 2 == 0:
                                val = ("2.5","7.25","8","14.5")[(j//2+f) % 4]
                                marker = ("ரூ. ","₹", "ரூ", "₹ ")[(u+2*f+k) % 4]
                                sc = ("கோடி","லட்சம்")[(k+f) % 2]
                                seg = marker + val + " " + sc
                                text += " கட்டணம் "
                                amt = Fraction(val) * (10_000_000 if sc == "கோடி" else 100_000)
                                targets.append({"role": "MONEY", "bounds": [len(text),len(text)+len(seg)], "mantissa": val,
                                                    "scale": sc, "currency": "INR", "numerator": amt.numerator, "denominator": amt.denominator})
                                text += seg + "."
                            rows.append({"id": digest(text), "text": text, "split": split, "stratum": stratum,
                                             "family": f, "cell": f"{split}:{stratum}:{f}:{k}", "group": f"{split}:{stratum}:{j}",
                                             "swap": swap, "targets": targets})
        return rows

    train = build("train", [("train",ID_TRAIN,Q_TRAIN,TRAIN_FRAMES)], 4)
    valid = build("development", [("familiar",ID_TRAIN[:4],Q_TRAIN[:4],DEV_FRAMES),
                                  ("inflected",ID_NEW_FORM,Q_NEW_FORM,FORM_FRAMES),
                                  ("new_head",ID_NEW_HEAD,Q_NEW_HEAD,DEV_FRAMES)], 3)
    guards = [{"id": digest(t),"text": t,"split": "guards","stratum": "guard","targets": []} for t in GUARDS]
    assert len(train)==256 and len(valid)==288 and len(guards)==24
    allrows = train+valid+guards
    if len({r["id"] for r in allrows}) != len(allrows):
        raise ValueError("duplicate sources")
    train_stems = {int(r["targets"][0]["digits"]) for r in train}
    if train_stems & {int(r["targets"][0]["digits"]) for r in valid}:
        raise ValueError("train and development share number stems")
    for r in train+valid:
        for t in r["targets"][:2]:
            a,b=t["bounds"]
            if r["text"][a:b]!=t["digits"]:
                raise ValueError("wrong source interval")
    for k, rows in (("train",train),("development",valid),("guards",guards)):
        write(out/(k+".jsonl"), rows)
    # No targets or training inputs go to the actual frontend GPU run.
    write(out/"sources.jsonl",sorted(({"id": r["id"],"text": r["text"]} for r in valid+guards),key=lambda v:v["id"]))
    report={"version": "tamil_reader_roles_v1","seed": 4,"train": len(train),"development": len(valid),"guards": len(guards),
                "splits_disjoint": True,"files": {p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(report,sort_keys=True,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    print(create(p.parse_args().out))
