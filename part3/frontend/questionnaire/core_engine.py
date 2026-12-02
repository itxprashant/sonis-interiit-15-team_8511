"""The number reader every generated language shares. ``<code>_core.py`` holds only the learned tables ``T`` (langgen/core.py): as ``<code>_core.json`` plus a thin wrapper for
hi, ta, te and kn; bn, gu and ml are not migrated yet and keep ``T`` inline in the Python module;
``build(T)`` returns the module's public names: ``cardinal``, ``digits``, ``quantity``, ``ordinal``, ``NUM``, ``SCALES``."""
from __future__ import annotations

SCALES = [("crore", 10 ** 7), ("lakh", 10 ** 5), ("thousand", 1000), ("hundred", 100)]


def build(T: dict) -> dict:
    NUM = {int(k): v for k, v in T["num"].items()}

    def _apply(src, ch):
        k, tail = ch
        if tail and src.endswith(tail):
            return src
        return (src[:len(src) - k] if k else src) + tail

    def _group(scale, c, pos):
        g = T["group"].get(f"{scale}|{c}|{pos}")
        if g:
            return g
        if pos == "comb" and scale in T["comb"]:
            fin = _group(scale, c, "final")
            if fin:
                ch = T["comb"][scale][0]
                fr = T["rule"].get(f"{scale}|final")
                if ch[0] and fr and fr[0] == "compose" and fin[-ch[0]:] != fr[1][-ch[0]:]:
                    return fin          # a form of its own (వెయ్యి): the change cuts an ending it does not have
                return _apply(fin, ch)
        words = (NUM.get(c) or "").split()
        if 10 < c < 100 and len(words) >= 2:                 # 53 thousand: the tens word + the group of the last unit
            unit = {v: k for k, v in NUM.items() if k < 10}.get(words[-1])
            g = T["group"].get(f"{scale}|{unit}|{pos}") if unit else None
            if g and (unit > 1 or len(g.split()) > 1):
                return " ".join(words[:-1] + [g])
        rule = T["rule"].get(f"{scale}|{pos}")
        if rule is None:
            return _group(scale, c, "final") if pos == "comb" else None
        count = cardinal(c, followed=True) if c >= 100 else NUM.get(c)
        if count is None:
            return None
        return f"{count} {rule[1]}" if rule[0] == "compose" else _apply(count, rule[1])

    def cardinal(n, followed=False, comb_last=False) -> str:
        """``followed``: a scale or currency word comes next (the 400 of 400 crore); ``comb_last``: the last group in its
        combining form whatever the learned mode (నలభై ఐదు వేల, before a currency word where the answers say it so)"""
        n = int(n)
        if n < 0:
            return cardinal(-n)
        if n < 100:
            return NUM[n]
        parts, rest = [], n
        for scale, size in SCALES:
            c, rest = divmod(rest, size)
            if c:
                parts.append((scale, c))
        out = []
        for i, (scale, c) in enumerate(parts):
            last = i == len(parts) - 1 and rest == 0
            pos = "comb" if not last or comb_last or (followed and T["followed"] == "comb") else "final"
            w = _group(scale, c, pos)
            if w is None:
                raise ValueError(f"no reading for {c} {scale}")
            out.append(w)
        if rest:
            out.append(NUM[rest])
        return " ".join(out)

    def digits(s) -> str:
        return " ".join(NUM[int(c)] for c in str(s) if c.isdigit())

    def quantity(v) -> str:
        """a number that may have a fraction: x.5 as the answers say it, quarters, else the decimal point"""
        v = float(v)
        if v.is_integer():
            return cardinal(int(v))
        whole, frac = int(v), round(v - int(v), 4)
        if frac == 0.5 and whole >= 1:
            if str(whole) in T["half"] or whole in T["half"]:
                return T["half"].get(whole) or T["half"][str(whole)]
            r = T["half_rule"]
            if r and r[0] == "prefix" and whole < 100:
                return f"{r[1]} {NUM[whole]}"
            if r and r[0] == "change" and whole < 100:
                return _apply(NUM[whole], r[1])
        for key, f in (("quarter", 0.25), ("three_quarter", 0.75)):
            if frac == f and T[key] and whole + T[key][1] < 100 and whole >= 1:
                return T[key][0].replace("{n}", NUM[whole + T[key][1]])
        s = f"{v:.4f}".rstrip("0").split(".")
        point = T["point"] or "point"
        tail = digits(s[1]) if T["decimal"] == "digits" else cardinal(int(s[1]))
        return f"{cardinal(whole)} {point} {tail}"

    def ordinal(n) -> str:
        n = int(n)
        if str(n) in T["ordinal"] or n in T["ordinal"]:
            return T["ordinal"].get(n) or T["ordinal"][str(n)]
        if T["ord_rule"]:
            return _apply(cardinal(n), T["ord_rule"][0])
        return cardinal(n)

    return {"SCALES": SCALES, "NUM": NUM, "cardinal": cardinal, "digits": digits, "quantity": quantity, "ordinal": ordinal}
