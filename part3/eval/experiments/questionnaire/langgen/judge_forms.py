import json
import sys

from frontend.planner import render
from frontend.renderer.render import detag

FORMS = [("DATETIME", "9:30 am"), ("DATETIME", "4:45 pm"), ("DATETIME", "11:05 pm"), ("DATETIME", "6:00 am"),
         ("DATETIME", "13:20"), ("DATETIME", "18:00"), ("DATETIME", "15 August"), ("DATETIME", "3rd March 2026"),
         ("DATETIME", "21/10/2025"), ("DATETIME", "Jan 5"), ("MONEY", "₹450"), ("MONEY", "₹2,350"), ("MONEY", "₹75,000"),
         ("MONEY", "₹12,40,500"), ("MONEY", "₹3.5 lakh"), ("MONEY", "₹1.2 crore"), ("MONEY", "₹99.50"), ("MONEY", "$40"),
         ("RANGE", "5-7 days"), ("RANGE", "₹500-800"), ("RANGE", "10 to 12 March"), ("RANGE", "4-6 pm"), ("MEASURE", "18%"),
         ("MEASURE", "2.5 kg"), ("MEASURE", "12 km"), ("PHONE", "98450 12763"), ("ID", "482915"), ("ORDINAL", "3rd"),
         ("MEASURE", "2:30 hrs"), ("CARDINAL", "1,47,365")]
code = sys.argv[1]
out = []
for cls, s in FORMS:
    labels = [f"{'B' if i == 0 else 'I'}-{cls}.{code}" for i in range(len(s.split()))]
    out.append((s, detag(render(s, labels, f"{code}-en", v14=True))))
with open(f"/tmp/tp/judge_{code}.json", "w") as _fh:
    json.dump(out, _fh, ensure_ascii=False)
