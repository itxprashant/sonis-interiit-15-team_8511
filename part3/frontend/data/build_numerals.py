"""Regenerate numerals.json, the number words and month names the WFST grammars are compiled from, from the regex frontend
(the reference for these words). Run after changing them there:  python -m frontend.data.build_numerals"""
import json
from pathlib import Path

from frontend.common.reading import namespace


def main():
    L = namespace()
    quantity = {}
    for n in range(100):
        for frac in (".5", ".25", ".75"):
            try: words = L["ta_quantity"](float(f"{n}{frac}"))
            except Exception: continue  # noqa: BLE001, S112 - a failing item is skipped
            if words: quantity[f"{float(f'{n}{frac}')}"] = list(words)
    out = {"EN_ONES": list(L["EN_ONES"]), "HI_NUM": list(L["HI_NUM"]), "_TA_0_19": list(L["_TA_0_19"]), "_TA_HUNDREDS": list(L["_TA_HUNDREDS"]),
               "_TA_HUNDREDS_C": list(L["_TA_HUNDREDS_C"]), "EN_MONTH": list(L["EN_MONTH"]), "HI_MONTH": list(L["HI_MONTH"]), "TA_MONTH": list(L["TA_MONTH"]),
               "EN_MON_ABBR": list(L["EN_MON_ABBR"]), "en_int": [L["en_int"](n) for n in range(102)], "hi_int": [L["hi_int"](n) for n in range(102)],
               "ta_lt100": [""] + [L["ta_lt100"](n) for n in range(1, 100)], "_hi_ord": [""] + [L["_hi_ord"](n) for n in range(1, 1000)],
               "_ta_ord": [""] + [L["_ta_ord"](n) for n in range(1, 1000)], "ta_quantity": quantity}
    p = Path(__file__).with_name("numerals.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8"); print("wrote", p)


if __name__ == "__main__":
    main()
