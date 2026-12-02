"""Bridge to our own p3lib parser / scorer. Used ONLY for soft flags in the eval-set build and for value scoring in the
benchmarks, never to edit or drop gold readings, so the gold never inherits our system's coverage."""
import re
import threading

from eval.generator.values import SCALE, money_value, scale_of

_LIB, _LOCK = None, threading.Lock()


def _lib():
    global _LIB
    with _LOCK:
        if _LIB is None:
            try:
                from eval.scoring.p3 import namespace
                _LIB = namespace()
            except Exception as e:                              # rapidfuzz missing etc.: flags are skipped, never fatal  # noqa: BLE001 - the failure is recorded and the run goes on
                print(f"p3lib unavailable, parser flags skipped: {e!r}", flush=True); _LIB = False
    return _LIB


def to_p3(fact):
    """Gemma value -> (p3lib base, fact dict) for INR amounts, dates, times and IDs; None when p3lib cannot express it"""
    v, c = fact.get("value") or {}, fact.get("cls")
    try:
        if c == "MONEY" and v.get("currency", "INR") == "INR" and not v.get("sign"):
            if scale_of(v) not in (None, "thousand", "lakh", "crore"): return None
            amt = money_value(v)
            return "AMT", {"type": "amount", "v": int(amt) if amt == int(amt) else amt, "scale": None}
        if c == "DATETIME" and v.get("kind") == "date" and v.get("day") and v.get("month"):
            return "DATE", {"type": "date", "d": v["day"], "mo": v["month"], "y": v.get("year")}
        if c == "DATETIME" and v.get("kind") == "time" and v.get("hour") is not None:
            f = {"type": "time", "h": v["hour"], "m": v.get("minute") or 0}
            if v.get("period"): f["ap"] = v["period"]
            return "TIME", f
        if c in ("PHONE", "ID") and v.get("chars"): return "ID", {"type": "id", "s": v["chars"]}
        if c == "EMAIL" and v.get("chars"): return "UPI", {"type": "upi", "s": v["chars"]}
    except Exception:  # noqa: BLE001 - any failure maps to the fallback value
        return None
    return None


def _endpoint(e):
    """one end of a RANGE value -> an endpoint spec for p3 fact_said, or None"""
    k = e.get("kind")
    if k == "date" and e.get("day"): return {"type": "date", "d": e["day"]}
    if k == "time" and e.get("hour") is not None: return {"type": "time", "h": e["hour"], "m": e.get("minute") or 0}
    if k == "year" and e.get("year"): return {"type": "year", "y": e["year"]}
    if k == "cardinal" and e.get("value") is not None: return {"type": "num", "n": e["value"]}
    if "amount" in e:
        amt, raw, text = money_value(e), None, str(e["amount"]).replace(",", "")
        if e.get("currency") not in (None, "INR", "USD", "GBP") and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
            text = text.replace(".", "")                               # 6.800 TL, 12.000 EUR: the dot is a thousands separator
            amt = money_value(dict(e, amount=text))
        try: raw = float(text)
        except ValueError: pass
        return {"type": "amount", "v": amt, "scale": None, "raw": raw} if amt is not None and raw is not None else None
    return None


def to_range(fact):
    """RANGE fact -> {"type": "range", "a", "b"} for fact_said: both endpoints, in order. None when an end cannot be expressed."""
    v = fact.get("value") or {}
    if fact.get("cls") != "RANGE" or not isinstance(v.get("from"), dict) or not isinstance(v.get("to"), dict): return None
    a, b = _endpoint(v["from"]), _endpoint(v["to"])
    if a and b and a["type"] == "amount": a["first"] = True               # the first end may be said without the scale both share
    return {"type": "range", "a": a, "b": b} if a and b else None


def parser_flags(ans):
    """soft flags from our own parser: value disagreement, readings it cannot map back to the value"""
    lib, flags = _lib(), []
    if not lib: return flags
    for f in ans.get("facts", []):
        conv = to_p3(f)
        if not conv: continue
        base, spec = conv
        try:
            parsed = lib["parse_fact"](base, f["surface"])
            key = lambda x: re.sub(r"[^A-Z0-9]", "", str(x).upper().replace("*", "X"))
            if parsed and spec["type"] in ("id", "upi"): differ = key(parsed.get("s")) != key(spec.get("s"))
            elif parsed and spec["type"] == "amount":
                pv = (parsed.get("v") or 0) * SCALE.get(parsed.get("scale"), 1); sv = (spec.get("v") or 0) * SCALE.get(spec.get("scale"), 1)
                differ = abs(pv - sv) > 1e-6 * max(1, abs(sv)) and abs(pv - (spec.get("v") or 0)) > 1e-6 * max(1, abs(pv))
            elif parsed and spec["type"] == "time":
                h12 = lambda f: (f.get("h") or 0) % 12
                differ = h12(parsed) != h12(spec) or (parsed.get("m") or 0) != (spec.get("m") or 0)
            else: differ = bool(parsed) and any(parsed.get(k) != spec.get(k) for k in spec if k != "type" and parsed.get(k) is not None)
            if differ: flags.append(f"value_vs_parser:{f['surface']}")
            if not lib["fact_said"](spec, (lib["accepted"](spec) or [""])[0]): continue      # parser cannot score this fact
            rej = [r for r in f.get("readings", []) if not lib["fact_said"](spec, r)]
            if rej: flags.append(f"parser_rejects:{f['surface']}:{len(rej)}")
        except Exception as e:  # noqa: BLE001 - a parser crash becomes a flag, never fatal
            flags.append(f"parser_error:{f.get('surface')}:{type(e).__name__}")
    return flags
