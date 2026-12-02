"""Opt-in Tamil reader: preserve incumbent items, replacing only complete source groups."""
from __future__ import annotations

import math
import re
import unicodedata
from fractions import Fraction

from frontend.common.reading.parse import parse_fact
from frontend.common.reading.pipeline import detag
from frontend.common.reading.readings import canonical
from frontend.common.reading.tags import identifier
from frontend.common.reading.verbalisers import english as en
from frontend.common.reading.verbalisers import tamil as ta
from frontend.experiments.pronunciation_editor.tamil_full_frontend import rejoin
from tagger.rule_chunker import chunk_facts


def _item_kind(r):
    """Reader type of a trace record: ``typ`` (or the language for a word) in the renderer's ``boundary_trace`` records,
    ``kind`` in the older ``item_trace`` records and in records this module builds."""
    return (r.get("typ") or r.get("lang")) if "typ" in r else r["kind"]

ARMS = ("incumbent", "money", "fixed", "word", "subword")
FOLLOWUP = ("head_only", "supported")
EVIDENCE = ("evidence_only", "evidence_agreement")  # separate intercept ablation
WHOLE = {"whole_number_supported": "supported", "whole_number_evidence": "evidence_agreement"}
DATE_HANDOFF = ("date_veto", "date_licensed")
MARKS = " \t\n.,;:!?।॥…“”‘’\"'()[]{}«»"
AMT = re.compile(r"(?:ரூ\.?|₹)\s*([0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?)\s*(கோடி|லட்சம்)")
GROUPED = re.compile(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,2}(?:,[0-9]{2})*,[0-9]{3})")
WORDS = re.compile(r"[a-zA-Z0-9\u0b80-\u0bff]+")
NEXT_UNIT = re.compile(r"^(?:kg|mm|km|mg|cm|percent|usd|inr)\b|^(?:ரூபா|டிகிரி|கிமீ|கோடி|லட்ச|ஆயிர|சதவீத|கிலோ|மில்லி|முதல்|வரை)", re.IGNORECASE)


def context(text, a, b):
    # The other number in a different clause may describe the opposite role.
    left = re.split(r"[;.!?।]",text[:a])[-1]
    right = re.split(r"[;.!?।]",text[b:])[0]
    def tokens(s):
        return [re.sub(r"\d+", "#", unicodedata.normalize("NFC",v).casefold()) for v in WORDS.findall(s)]
    return tokens(left)[-5:], tokens(right)[:5]


def features(text, a, b, *, subword):
    left, right = context(text,a,b)
    fs = set()
    for side, words in (("L",left),("R",right)):
        for tok in words:
            fs.add("W:"+tok)
            fs.add(side+":"+tok)
            if subword:
                word = "^"+tok+"$"
                for n in (3,4,5):
                    for i in range(len(word)-n+1):
                        fs.add("C:"+word[i:i+n])
    return fs


def normalize(s):
    return " ".join(unicodedata.normalize("NFC",s).casefold().strip(MARKS).split())


def readings(role, digits):
    if role == "ID":
        return {normalize(s) for s in identifier.variants(digits)+[ta.digits(digits),en.digits(digits)]
                if not re.search("[ऀ-ॿ]",s)}
    n = int(digits)
    return {normalize(ta.cardinal(n)),normalize(en.cardinal(n))}


def proposals(text):
    result = []
    for c in chunk_facts(text):
        a,b=c["start"],c["end"]
        local, left, right = text[a:b],text[:a],text[b:]
        if c["text"] != local:
            raise ValueError("source chunk drift")
        L, R = left.rstrip(),right.lstrip()
        if (L.endswith(("-","–","—","−","+","/","₹","$","€","£","முதல்","தொடங்கி","வரை"))
                or R.startswith(("%","/","-","–","—","−","+"))
                or re.search(r"\d\s*[:./,\-]\s*$",left) or re.match(r"^\s*[:./,\-]\s*\d",right)):
            continue
        if c["type"] == "AMT" and (m := AMT.fullmatch(local)):
            number, native_scale = m.groups()
            whole = number.split(".")[0]
            if (("," in whole and not GROUPED.fullmatch(whole)) or len(whole.replace(",",""))>9
                    or len(number.partition(".")[2])>3 or NEXT_UNIT.match(R) or re.match(r"\d",R)
                    or (right[:1] and unicodedata.category(right[0])[0] in "LNM")):
                continue
            scale, mult = ("crore",10_000_000) if native_scale=="கோடி" else ("lakh",100_000)
            fact = Fraction(number.replace(",",""))*mult
            spec = parse_fact("AMT",local)
            if (spec and set(spec) <= {"type","v","scale","cur"} and spec.get("type")=="amount"
                    and spec.get("cur") in (None,"INR") and spec.get("scale")==scale and Fraction(str(spec["v"]))*mult==fact):
                result.append({"a": a,"b": b,"type": "MONEY","number": number,"scale": scale,
                                   "text": canonical(spec,"ta"),"num": fact.numerator,"den": fact.denominator})
        elif c["type"] in ("NUM","ID") and re.fullmatch(r"[0-9]{3,5}",local):
            # An integer inside a larger unknown token or marked unit is not a bare role choice.
            if ((a and unicodedata.category(text[a-1])[0] in "LNM") or (b<len(text) and unicodedata.category(text[b])[0] in "LNM")
                    or NEXT_UNIT.match(R) or L.endswith(("$","€","£")) or re.search(r"\b(?:USD|INR|EUR|Rs\.?)\s*$",L,re.IGNORECASE)):
                continue
            result.append({"a": a,"b": b,"type": "integer","number": local})
    return result


def window(text, items, a, b):
    ix = [i for i,r in enumerate(items) if r["start"]<b and r["end"]>a]
    if not ix or ix!=list(range(ix[0],ix[-1]+1)):
        return None
    l,r = items[ix[0]],items[ix[-1]]
    if l["start"]>a or r["end"]<b:
        return None
    prefix,suffix=text[l["start"]:a],text[b:r["end"]]
    if any(c not in MARKS for c in prefix+suffix):
        return None
    all_text=detag(rejoin(items[ix[0]:ix[-1]+1]))
    if (not all_text.startswith(prefix) or not all_text.endswith(suffix)
            or (prefix and not l["part"][1].startswith(prefix)) or (suffix and not r["part"][1].endswith(suffix))):
        return None
    middle=all_text[len(prefix):len(all_text)-len(suffix) if suffix else None]
    return ix[0],ix[-1]+1,prefix,suffix,middle


def part_of_digit_group(text, a, b):
    """A single 3- or 5-digit block is unsafe to edit inside a spaced pair."""
    k = b - a
    if k not in (3, 5) or not re.fullmatch(r"[0-9]+", text[a:b]):
        return False
    block = rf"[0-9]{{{k}}}"
    space = r"[ \t\u00a0\u202f]+"
    return bool(re.search(r"(?<![0-9])" + block + space + r"\Z", text[:a])
                or re.match(space + block + r"(?![0-9])", text[b:]))


def classify(text,p,arm,models):
    a,b=p["a"],p["b"]
    if arm in DATE_HANDOFF:
        return classify(text, p, "whole_number_evidence", models)
    if arm in WHOLE:
        return (None, None) if part_of_digit_group(text, a, b) else classify(text, p, WHOLE[arm], models)
    if arm in FOLLOWUP:
        from .tamil_reader_support import supported
        head=supported(text,a,b,models["support"])
        if arm=="head_only" or head is None:
            return head,None
        chosen,prob=classify(text,p,"subword",models)
        return head if head==chosen else None,prob
    if arm=="fixed":
        L,R=context(text,a,b)
        side=[" ".join(L), " ".join(R)]
        hits={role for role,phrases in models["phrases"].items() for phrase in phrases
              if any(" "+phrase+" " in " "+s+" " for s in side)}
        return (next(iter(hits)),None) if len(hits)==1 else (None,None)
    fit_arm = "subword" if arm in EVIDENCE else arm
    m=models[fit_arm]
    fs=features(text,a,b,subword=fit_arm=="subword")
    # Sorted addition is stable across hash-seeded processes.
    evidence = math.fsum(m["weights"].get(k,0.) for k in sorted(fs))
    def threshold(logit):
        p_q = 1 / (1 + math.exp(-max(-50, min(50, logit))))
        return ("Q" if p_q >= .70 else "ID" if p_q <= .30 else None), p_q
    original, prob = threshold(m["intercept"] + evidence)
    if arm in EVIDENCE:
        direction, supported_prob = threshold(evidence)
        if arm == "evidence_only":
            return direction, supported_prob
        return original if original == direction else None, prob
    return original, prob


def render(text, baseline, arm, models, *, context_selector=None):
    if arm not in ARMS+FOLLOWUP+EVIDENCE+tuple(WHOLE)+DATE_HANDOFF:
        raise ValueError(arm)
    if context_selector is not None and arm != "date_licensed":
        raise ValueError("external selector must use the same complete-group and year checks")
    old=baseline["items"]
    if rejoin(old)!=baseline["tagged"]:
        raise ValueError("baseline replay drift")
    changes=[]; decisions=[]
    for p in proposals(text) if arm!="incumbent" else ():
        a,b=p["a"],p["b"]; role="MONEY";prob=None
        if p["type"]=="integer":
            if context_selector is not None:
                role, prob = (None, None) if part_of_digit_group(text, a, b) else context_selector(text, a, b)
                if role not in (None, "Q", "ID"):
                    raise ValueError("unknown integer role")
            else:
                role,prob=classify(text,p,arm,models) if arm in ("fixed","word","subword")+FOLLOWUP+EVIDENCE+tuple(WHOLE)+DATE_HANDOFF else (None,None)
        outcome={"bounds": [a,b],"offer": p["type"],"role": role,"p_quantity": prob,"status": "abstained"}
        decisions.append(outcome)
        if not role:
            continue
        w=window(text,old,a,b)
        if w is None:
            outcome["status"]="would_cut_incumbent";continue
        i,j,lead,trail,existing=w
        if role=="MONEY":
            spec={"type": "amount","v": float(p["number"].replace(",","")),"scale": p["scale"]}
            allowed={normalize(p["text"]),normalize(canonical(spec,"en"))}
            cores={n+" "+s for n in ta.quantity(spec["v"])+en.quantity(spec["v"])
                   for s in (p["scale"],"கோடி" if p["scale"]=="crore" else "லட்சம்")}
            if p["den"]==1:
                cores.update((ta.cardinal(p["num"]),en.cardinal(p["num"])))
            allowed.update(normalize(v) for core in cores for unit in ("rupees","ரூபாய்")
                           for v in (core+" "+unit,unit+" "+core))
            spoken=p["text"]
        else:
            allowed=readings(role,p["number"])
            spoken=ta.digits(p["number"]) if role=="ID" else ta.cardinal(int(p["number"]))
        if normalize(existing) in allowed:
            outcome["status"]="incumbent_equivalent";continue
        # The learned editor can override an ordinary number, but a separate
        # parsed year is evidence from the incumbent, too. Exempt explicit ID
        # context in the licensed arm; four-digit codes can look like years.
        if (arm in DATE_HANDOFF and role == "ID" and j == i + 1
                and _item_kind(old[i]).startswith("DATE.") and re.fullmatch(r"(?:19|20)[0-9]{2}", p["number"])):
            spec = parse_fact("DATE", p["number"])
            if spec and spec.get("year") and spec.get("y") == int(p["number"]):
                from .tamil_reader_support import supported
                if arm == "date_veto" or supported(text, a, b, models["support"]) != "ID":
                    outcome["status"] = "kept_incumbent_year"
                    continue
        if changes and i<changes[-1][1]:
            raise ValueError("overlap would change another incumbent item")
        item={"start": old[i]["start"],"end": old[j-1]["end"],"part": ["ta",lead+spoken+trail,old[i]["part"][2]],"kind": role}
        changes.append((i,j,item));outcome["status"]="replaced"
    result=[]; restored=[];pos=0
    for i,j,item in changes:
        result.extend(old[pos:i]);result.append(item)
        restored.extend(old[pos:i]);restored.extend(old[i:j]);pos=j
    result.extend(old[pos:]);restored.extend(old[pos:])
    if restored!=old:
        raise ValueError("changed non-target source items")
    tagged=rejoin(result)
    if not changes and tagged!=baseline["tagged"]:
        raise ValueError("abstention changed the full reply")
    return {"items": result, "tagged": tagged, "plain": detag(tagged), "decisions": decisions}
