"""Eval items: dev-S gold / contested rows of the 9 families, dev-R family forms with a known meaning (README.md).

An item: id, set, split, key (family key), sense (gold), words, i (the form's word), pair; dev-S items carry the stored rules
and l2r readings of short_sense_rerank (``rules``, ``l2r`` = {sense: score}).
"""
from __future__ import annotations

import json
import re

from frontend.planner.sense_mlm import _TOKEN, families
from shared.paths import EVAL_DATA, OUTPUTS

DEVS_FAMILY = {"F_dr": "dr", "F_st": "st", "F_dt": "dt", "F_cr": "cr", "F_sec": "sec", "F_pt": "pt", "F_col": "col",
               "F_sr": "sr", "F_min": "min"}
# words of a meaning in dev-R's gold spoken text (`normalised`): English, or the start of a native word
SPOKEN = {"doctor": ["doctor", "डॉक्टर", "डाक्टर", "டாக்டர", "மருத்துவர"], "debit": ["debit", "डेबिट", "டெபிட"],
          "drive": ["drive", "ड्राइव", "டிரைவ"], "dear": ["dear", "डियर", "டியர"], "saint": ["saint", "संत", "செயின்ட", "புனித"],
          "street": ["street", "स्ट्रीट", "ஸ்ட்ரீட", "தெரு"], "station": ["station", "स्टेशन", "ஸ்டேஷன"],
          "dated": ["dated", "डेटेड", "தேதியிட"], "district": ["district", "जिला", "ज़िला", "जिले", "ज़िले", "डिस्ट्रिक्ट", "மாவட்ட"],
          "credit": ["credit", "क्रेडिट", "கிரெடிட"], "crore": ["crore", "करोड़", "करोड़", "கோடி"],
          "second": ["second", "सेकंड", "செகண்ட", "வினாடி"], "secretary": ["secretary", "सचिव", "सेक्रेटरी", "செயலாளர", "செக்ரட்டரி"],
          "section": ["section", "सेक्शन", "धारा", "செக்ஷன", "பிரிவு"], "sector": ["sector", "सेक्टर", "செக்டர"],
          "pandit": ["pandit", "पंडित", "பண்டிட"], "patient": ["patient", "मरीज", "पेशेंट", "நோயாளி", "பேஷண்ட"],
          "point": ["point", "पॉइंट", "பாயிண்ட"], "colonel": ["colonel", "कर्नल", "கர்னல"], "colony": ["colony", "कॉलोनी", "காலனி"],
          "column": ["column", "कॉलम"], "senior": ["senior", "सीनियर", "சீனியர"], "serial": ["serial", "सीरियल", "சீரியல"],
          "minimum": ["minimum", "मिनिमम", "न्यूनतम", "மினிமம", "குறைந்தபட்ச"], "minutes": ["minute", "मिनट", "நிமிட"]}


def _key_of(word: str):
    m = _TOKEN.match(word)
    if not m or (m.group(4)[:1].isalpha() and m.group(4)[:1].isascii()):
        return None
    k = m.group(2).lower()
    fam = families()
    if k not in fam and k.endswith("s") and k[:-1] in fam:
        k = k[:-1]
    return k if k in fam else None


def devs() -> list[dict]:
    rows = [json.loads(l) for l in (EVAL_DATA / "senses_probe" / "rows.jsonl").open(encoding="utf-8")]
    stored = {}
    p = OUTPUTS / "short_sense_rerank" / "rows.jsonl"
    if p.exists():
        stored = {r["id"]: r for r in map(json.loads, p.open(encoding="utf-8"))}
    out = []
    for r in rows:
        if r["family"] not in DEVS_FAMILY or r["end"] - r["start"] != 1:
            continue
        words = r["text"].split()
        s = stored.get(r["id"], {})
        out.append(dict(id=r["id"], set="devs", split=r["status"], key=DEVS_FAMILY[r["family"]], family=r["family"],
                        sense=r["sense"], words=words, i=r["start"], pair=r["pair"], script=r["script"],
                        rules=s.get("rules", "missing"), l2r=(s.get("mlm") or {}).get("l2r_sum")))
    return out


def _spoken_senses(normalised: str, key: str) -> list[str]:
    toks = re.sub(r"[^\w\s]", " ", normalised.lower()).split()
    found = []
    for sense in families()[key]:
        n = sum(1 for t in toks for w in SPOKEN[sense] if t.startswith(w.lower()) and (not w.isascii() or t == w or t == w + "s"))
        found += [sense] * n
    return found


def devr() -> list[dict]:
    return _forms([json.loads(l) for l in (EVAL_DATA / "devr" / "final.jsonl").open(encoding="utf-8")], "devr")


def evalv() -> list[dict]:
    """the eval set's validation split (README "Added 1 Dec ~11:45"): the family forms whose meaning the gold spoken text
    (`normalised`) states, as in dev-R (the clean rows plant nothing); the test split is never read here"""
    rows = [json.loads(l) for l in (EVAL_DATA / "clean" / "final.jsonl").open(encoding="utf-8")]
    return _forms([r for r in rows if r["split"] == "validation"], "evalv")


def _forms(rows: list[dict], set_name: str) -> list[dict]:
    out = []
    for r in rows:
        words = r["text"].split()
        forms = [(i, k) for i, w in enumerate(words) if (k := _key_of(w))]
        if not forms:
            continue
        planted = {}
        for p in r.get("planted") or []:
            if p.get("family") == "K09_abbreviation" and str(p.get("meaning", "")).startswith("ab_"):
                sense = p["meaning"][3:]
                for i, k in forms:
                    if i not in planted and words[i].strip("()[],;:!?\"'") .rstrip(".") == p["surface"].rstrip("."):
                        planted[i] = sense
                        break
        rest = [(i, k) for i, k in forms if i not in planted]
        by_key: dict[str, list[int]] = {}
        for i, k in rest:
            by_key.setdefault(k, []).append(i)
        read = {}
        for k, idx in by_key.items():                  # one meaning said, as many times as the family's forms: in order
            said = _spoken_senses(r.get("normalised") or "", k)
            planted_k = [s for i, s in planted.items() if _key_of(words[i]) == k]
            for s in planted_k:
                if s in said:
                    said.remove(s)
            if said and len(set(said)) == 1 and len(said) == len(idx):
                for i in idx:
                    read[i] = said[0]
        for i, k in forms:
            sense = planted.get(i) or read.get(i)
            if sense is None or sense not in families()[k]:
                continue
            out.append(dict(id=f"{r['id']}#{i}", set=set_name, split=r["split"], key=k, sense=sense, words=words, i=i,
                            pair=r["pair"], how="planted" if i in planted else "normalised", row=r["id"]))
    return out


if __name__ == "__main__":
    import collections
    s = devs()
    print("dev-S", len(s), collections.Counter(x["split"] for x in s), "missing stored:", sum(x["rules"] == "missing" for x in s))
    d = devr()
    print("dev-R", len(d), collections.Counter((x["split"], x["how"]) for x in d))
    print(collections.Counter((x["key"], x["sense"], x["split"]) for x in d))
