"""Designed probe questions: language-neutral written forms (digits, colon, am/pm, 24-hour clock, ₹/Rs/INR/$, lakh,
crore, k) that cover the value space a family's cases depend on. No context, no local words: local forms are found by
the corpus questions."""
from __future__ import annotations


def time_probes():
    out = []
    for h, m in [(4, 0), (7, 0), (11, 0), (1, 0), (12, 0), (4, 30), (9, 30), (1, 30), (2, 30), (12, 30), (6, 15),
                 (1, 15), (8, 45), (12, 45), (4, 20), (10, 5), (3, 50), (11, 10)]:
        out.append(f"{h}:{m:02d}")
    for h, ap in [(5, "am"), (9, "am"), (11, "am"), (12, "pm"), (2, "pm"), (5, "pm"), (7, "pm"), (9, "pm"), (11, "pm"),
                  (12, "am"), (3, "am")]:
        out.append(f"{h} {ap}")
    for h, m, ap in [(9, 30, "AM"), (4, 15, "PM"), (6, 45, "PM"), (10, 20, "AM"), (8, 30, "PM"), (1, 30, "PM")]:
        out.append(f"{h}:{m:02d} {ap}")
    out += ["16:30", "21:00", "09:15", "13:45", "18:20", "00:30"]
    return out


def amount_probes():
    return ["₹500", "₹1,200", "₹45,000", "₹1,20,000", "₹12,50,000", "₹99.50", "₹2.5 lakh", "₹1.5 crore", "₹3 crore",
            "₹75 lakh", "Rs 800", "Rs. 15,000", "Rs 4.75 lakh", "INR 2,999", "INR 50 crore", "₹10k", "₹2.5k", "$120",
            "$1.5 million", "₹0.5 lakh", "₹1,00,00,000", "Rs 2 lakh", "₹350", "₹7,25,000"]


PROBES = {"time": time_probes, "amount": amount_probes}
