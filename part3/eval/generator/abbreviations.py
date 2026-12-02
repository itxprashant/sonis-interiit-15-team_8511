"""Rare-but-valid abbreviations for the `abbr` slice: forms that real Indian agent, bank, government, hospital, railway
and invoice text uses, but that are not everyday words. A brief puts 2-3 of them in one reply; Gemma writes the carrier.

Fields
  abbr    the written form, exactly as it appears in text
  exp     accepted spoken expansions (any one is correct). The NORMALISE prompt expands independently; a mismatch with
          this list is a soft flag for the human pass, not an automatic fix.
  spell   True if reading it letter by letter is ALSO accepted (people really say "T D S", "M I C R")
  dom     domains it belongs to (briefs.py picks the carrier domain from here)
  pairs   which language pairs it appears in
  clash   another common meaning of the same written form, if any (the context must decide; this is the hard part)
"""

A = lambda abbr, exp, dom, spell=False, pairs=("hi-en", "ta-en"), clash=None: {
    "abbr": abbr, "exp": exp if isinstance(exp, list) else [exp], "dom": dom, "spell": spell, "pairs": pairs, "clash": clash}

ABBREVIATIONS = [
    # ---- banking / finance
    A("w.e.f.", ["with effect from"], ["banking", "government", "telecom"], spell=True),
    A("A/c", ["account"], ["banking"]),
    A("Chq.", ["cheque"], ["banking"]),
    A("DD", ["demand draft"], ["banking", "government"], spell=True, clash="day in DD/MM"),
    A("Avl. Bal.", ["available balance"], ["banking"]),
    A("Txn", ["transaction"], ["banking", "upi_payments"]),
    A("Ref. No.", ["reference number"], ["banking", "upi_payments", "government"]),
    A("p.a.", ["per annum"], ["banking", "loans"], spell=True),
    A("NACH", ["N A C H", "nach"], ["loans", "banking"], spell=True),
    A("MICR", ["M I C R", "micker"], ["banking"], spell=True),
    A("CIF No.", ["C I F number"], ["banking"], spell=True),
    A("O/s", ["outstanding"], ["loans", "cards_emi"]),
    A("Amt.", ["amount"], ["banking", "upi_payments", "utilities"]),
    A("Int.", ["interest"], ["loans", "banking"], clash="international"),
    A("Nom.", ["nominee"], ["banking", "insurance"]),
    A("Sr. Cit.", ["senior citizen"], ["banking", "rail_bus_travel"]),
    A("TDS", ["T D S", "tax deducted at source"], ["banking"], spell=True, clash="three times a day (prescriptions)"),
    A("HUF", ["H U F", "Hindu undivided family"], ["banking", "government"], spell=True),
    A("Pvt. Ltd.", ["private limited"], ["banking", "pharmacy_delivery", "insurance"]),
    A("M/s", ["messers", "messrs"], ["banking", "government", "utilities"]),
    A("Regd.", ["registered"], ["government", "banking", "vehicle_services"]),
    A("Dt.", ["dated"], ["government", "banking"], clash="district (Dt. in some states)"),
    A("Encl.", ["enclosure", "enclosed"], ["government"]),
    A("bps", ["basis points", "B P S"], ["loans", "banking"], spell=True),
    A("LPA", ["lakh per annum", "L P A"], ["banking", "loans"], spell=True),
    A("CTC", ["cost to company", "C T C"], ["banking", "loans"], spell=True),
    # ---- government / identity / address
    A("Govt.", ["government"], ["government"]),
    A("Dept.", ["department"], ["government", "utilities", "healthcare"]),
    A("Distt.", ["district"], ["government"]),
    A("Teh.", ["tehsil"], ["government"], pairs=("hi-en",)),
    A("Vill.", ["village"], ["government"]),
    A("P.O.", ["post office"], ["government", "pharmacy_delivery"], spell=True),
    A("S/o", ["son of"], ["government", "banking"]),
    A("D/o", ["daughter of"], ["government", "banking"]),
    A("W/o", ["wife of"], ["government", "banking"], clash="w/o = without"),
    A("C/o", ["care of"], ["government", "pharmacy_delivery"], clash="c/o = complains of (doctor's notes)"),
    A("Retd.", ["retired"], ["government", "banking"]),
    A("Addl.", ["additional"], ["government"]),
    A("Jt.", ["joint"], ["government", "banking"]),
    A("Dy.", ["deputy"], ["government"]),
    A("Asst.", ["assistant"], ["government", "healthcare"]),
    A("Supdt.", ["superintendent"], ["government", "healthcare"]),
    A("Hon'ble", ["honourable"], ["government"]),
    A("Sl. No.", ["serial number"], ["government", "pharmacy_delivery"]),
    A("Er.", ["engineer"], ["government", "utilities"], clash="er (hesitation)"),
    A("Adv.", ["advocate"], ["government"], clash="advance"),
    A("Lt. Col.", ["lieutenant colonel"], ["government"]),
    A("Kum.", ["kumari"], ["government", "healthcare"], pairs=("hi-en",)),
    A("Sh.", ["shri"], ["government", "banking"], pairs=("hi-en",)),
    A("Opp.", ["opposite"], ["pharmacy_delivery", "government", "healthcare"]),
    A("Nr.", ["near"], ["pharmacy_delivery", "government"]),
    A("Rd.", ["road"], ["pharmacy_delivery", "utilities"]),
    A("Mkt.", ["market"], ["pharmacy_delivery"]),
    A("Bldg.", ["building"], ["pharmacy_delivery", "utilities"]),
    A("Ph.", ["phase"], ["pharmacy_delivery", "utilities"], clash="Ph. = phone"),
    A("Extn.", ["extension"], ["pharmacy_delivery", "utilities"]),
    A("H.No.", ["house number"], ["pharmacy_delivery", "government", "utilities"]),
    # ---- healthcare / pharmacy
    A("Tab.", ["tablet"], ["healthcare", "pharmacy_delivery"]),
    A("Cap.", ["capsule"], ["healthcare", "pharmacy_delivery"], clash="cap (hat) / capacity"),
    A("Syp.", ["syrup"], ["healthcare", "pharmacy_delivery"]),
    A("Inj.", ["injection"], ["healthcare"]),
    A("BD", ["twice a day", "B D"], ["healthcare"], spell=True),
    A("OD", ["once a day", "O D"], ["healthcare"], spell=True, clash="OD = order prefix / overdraft"),
    A("HS", ["at bedtime", "H S"], ["healthcare"], spell=True),
    A("SOS", ["S O S", "if needed", "as needed"], ["healthcare"], spell=True),
    A("Rx", ["prescription", "R X"], ["healthcare", "pharmacy_delivery"], spell=True),
    A("IPD", ["I P D", "in-patient department"], ["healthcare", "insurance"], spell=True),
    A("Hb", ["haemoglobin", "H B"], ["healthcare"], spell=True),
    A("h/o", ["history of"], ["healthcare"]),
    A("c/o", ["complains of", "complaining of"], ["healthcare"], clash="C/o = care of"),
    A("Pt.", ["patient"], ["healthcare"], clash="Pt. = Pandit (title)"),
    A("F/U", ["follow up", "follow-up"], ["healthcare"]),
    A("Wt.", ["weight"], ["healthcare", "pharmacy_delivery"]),
    # ---- travel
    A("Jn.", ["junction"], ["rail_bus_travel"]),
    A("Stn.", ["station"], ["rail_bus_travel"]),
    A("Rly.", ["railway"], ["rail_bus_travel"]),
    A("Exp.", ["express"], ["rail_bus_travel"], clash="Exp. = expiry / experience"),
    A("Dep.", ["departure"], ["rail_bus_travel", "air_travel"], clash="deposit"),
    A("Arr.", ["arrival"], ["rail_bus_travel", "air_travel"]),
    A("PF", ["platform", "P F"], ["rail_bus_travel"], spell=True, clash="PF = provident fund"),
    A("GNWL", ["G N W L", "general waiting list"], ["rail_bus_travel"], spell=True),
    A("RLWL", ["R L W L", "remote location waiting list"], ["rail_bus_travel"], spell=True),
    A("UB", ["upper berth", "U B"], ["rail_bus_travel"], spell=True),
    A("SL", ["side lower", "S L", "sleeper"], ["rail_bus_travel"], spell=True, clash="SL = sleeper class"),
    A("ETD", ["E T D", "estimated time of departure"], ["air_travel", "rail_bus_travel"], spell=True),
    # ---- shopping / telecom / utilities
    A("Qty.", ["quantity"], ["pharmacy_delivery"]),
    A("Pcs", ["pieces"], ["pharmacy_delivery"]),
    A("Pkt.", ["packet"], ["pharmacy_delivery"]),
    A("Inv. No.", ["invoice number"], ["pharmacy_delivery", "utilities"]),
    A("incl.", ["including", "inclusive of"], ["pharmacy_delivery", "telecom"]),
    A("excl.", ["excluding", "exclusive of"], ["pharmacy_delivery", "telecom"]),
    A("w/o", ["without"], ["pharmacy_delivery", "telecom"], clash="W/o = wife of"),
    A("approx.", ["approximately", "approx"], ["pharmacy_delivery", "utilities", "telecom"]),
    A("Min.", ["minimum"], ["banking", "telecom"], clash="min = minutes"),
    A("Max.", ["maximum"], ["banking", "telecom"]),
    A("T&C", ["terms and conditions", "T and C"], ["telecom", "banking", "insurance"], spell=True),
    A("COD", ["cash on delivery", "C O D"], ["pharmacy_delivery"], spell=True),
    A("KWh", ["kilowatt hour", "units"], ["utilities"]),
    A("Mtr. No.", ["meter number"], ["utilities"]),
    # ---- Tamil-script abbreviations (ta-en only)
    A("ரூ.", ["ரூபாய்"], ["banking", "upi_payments", "utilities"], pairs=("ta-en",)),
    A("கி.மீ.", ["கிலோமீட்டர்"], ["rail_bus_travel", "vehicle_services"], pairs=("ta-en",)),
    A("கி.கி.", ["கிலோகிராம்"], ["pharmacy_delivery"], pairs=("ta-en",)),
    A("மி.லி.", ["மில்லிலிட்டர்"], ["healthcare", "pharmacy_delivery"], pairs=("ta-en",)),
    A("மு.ப.", ["முற்பகல்"], ["healthcare", "government", "utilities"], pairs=("ta-en",)),
    A("பி.ப.", ["பிற்பகல்"], ["healthcare", "government", "utilities"], pairs=("ta-en",)),
    A("த/பெ", ["தகப்பனார் பெயர்", "தந்தை பெயர்"], ["government", "banking"], pairs=("ta-en",)),
    A("க/பெ", ["கணவர் பெயர்"], ["government", "banking"], pairs=("ta-en",)),
    A("எ.கா.", ["எடுத்துக்காட்டாக", "உதாரணமாக"], ["government", "telecom"], pairs=("ta-en",)),
    A("தொ.பே.", ["தொலைபேசி"], ["government", "utilities"], pairs=("ta-en",)),
    A("வ.எண்", ["வரிசை எண்"], ["government", "pharmacy_delivery"], pairs=("ta-en",)),
    A("மா.", ["மாவட்டம்"], ["government"], pairs=("ta-en",)),
    A("தி.நகர்", ["தியாகராய நகர்", "டி நகர்"], ["pharmacy_delivery", "utilities"], pairs=("ta-en",)),
]


def for_pair(pair):
    return [a for a in ABBREVIATIONS if pair in a["pairs"]]
