"""Helpers that keep the hand-written row specs short. A row spec is

    row(id, pair, trap, text, tags, langs, facts=[...], others=[...], names=[...], normalised=..., note=...)

`tags` / `langs` are space-separated and aligned with text.split(). Facts and others take the layout of final.jsonl.
"""


def row(id, pair, trap, text, tags, langs, normalised, facts=(), others=(), names=(), note=""):
    return {"id": id, "pair": pair, "trap": trap, "text": text, "tags": tags, "langs": langs, "normalised": normalised,
            "facts": list(facts), "others": list(others), "names": list(names), "note": note}


def money(surface, amount, readings, forbidden=(), scale=None, currency="INR", suffix=None, sign=None, note=""):
    return {"surface": surface, "cls": "MONEY", "readings": list(readings), "forbidden": list(forbidden), "note": note,
            "value": {"amount": str(amount), "currency": currency, "scale": scale, "sign": sign, "suffix": suffix}}


def date(surface, readings, forbidden=(), day=None, month=None, year=None, note=""):
    return {"surface": surface, "cls": "DATETIME", "readings": list(readings), "forbidden": list(forbidden), "note": note,
            "value": {"kind": "year" if day is None and month is None else "date", "day": day, "month": month, "year": year,
                      "hour": None, "minute": None, "period": None}}


def time(surface, readings, forbidden=(), hour=None, minute=0, period=None, note=""):
    return {"surface": surface, "cls": "DATETIME", "readings": list(readings), "forbidden": list(forbidden), "note": note,
            "value": {"kind": "time", "day": None, "month": None, "year": None, "hour": hour, "minute": minute, "period": period}}


def ident(surface, readings, forbidden=(), chars=None, cls="ID", note=""):
    return {"surface": surface, "cls": cls, "readings": list(readings), "forbidden": list(forbidden), "note": note,
            "value": {"chars": chars or surface}}


def phone(surface, readings, forbidden=(), chars=None, note=""):
    return ident(surface, readings, forbidden, chars=chars or "".join(ch for ch in surface if ch.isdigit()), cls="PHONE", note=note)


def email(surface, readings, forbidden=(), note=""):
    return ident(surface, readings, forbidden, chars=surface, cls="EMAIL", note=note)


def year_range(surface, y1, y2, readings, forbidden=(), note=""):
    return {"surface": surface, "cls": "RANGE", "readings": list(readings), "forbidden": list(forbidden), "note": note,
            "value": {"from": {"kind": "year", "year": y1}, "to": {"kind": "year", "year": y2}}}


def span_range(surface, frm, to, readings, forbidden=(), note=""):
    """a RANGE fact that is not a year range: `frm` / `to` are the two `value` dicts of a money() / time() / date() fact"""
    return {"surface": surface, "cls": "RANGE", "readings": list(readings), "forbidden": list(forbidden), "note": note,
            "value": {"from": frm["value"], "to": to["value"]}}


def other(surface, kind, readings, forbidden=(), note=""):
    return {"surface": surface, "kind": kind, "readings": list(readings), "forbidden": list(forbidden), "note": note}


def name(surface, native):
    return {"surface": surface, "native": native}
