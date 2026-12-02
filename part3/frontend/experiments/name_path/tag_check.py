"""What the shipped system does with company suffixes (Pvt Ltd, Ltd., Co.): the C3 tagger's label on each word and the spoken
form from build_frontend with every default (L12 sense, fallback on). Question (Member A, 2 Dec): is `Pvt Ltd` tagged NAME (and so read
letter by letter, WC-N3) or ABBR.SHORT (read Private Limited)? WC-N3's input was a probe with hand-written NAME labels, not the tagger.

    python -m frontend.experiments.name_path.tag_check --ckpt $TAGGER_DIR --xlit-dir $XLIT_DIR --mlm $MLM --encoder $ENCODER
"""
from __future__ import annotations

import argparse
from collections import Counter

SENTS = [
    ("Tata Consultancy Services Pvt Ltd ne mail kiya", "hi-en"),
    ("Sundaram Finance Pvt. Ltd. la loan", "ta-en"),
    ("Aapka payment Sharma Traders Pvt Ltd ko transfer ho gaya hai.", "hi-en"),
    ("ABC Enterprises Pvt. Ltd. se aapko ek call aayega.", "hi-en"),
    ("Reliance Industries Ltd. ka dividend aapke account mein credit ho gaya.", "hi-en"),
    ("HDFC Bank Ltd ka statement download kar lijiye.", "hi-en"),
    ("Kumar Textiles Pvt Ltd-ல இருந்து call வந்துச்சு", "ta-en"),
    ("உங்க salary Ashok Leyland Ltd. account-ல இருந்து வரும்.", "ta-en"),
    ("टाटा मोटर्स Pvt Ltd का service center कल खुला रहेगा।", "hi-en"),
    ("Pvt Ltd company register karne ke liye PAN aur GST chahiye.", "hi-en"),
    ("Sri Lakshmi Agencies Pvt Ltd invoice அனுப்பிட்டாங்க.", "ta-en"),
    ("Mehta & Sons Co. ka order dispatch ho gaya hai.", "hi-en"),
    ("Infosys Ltd ke shares ka price check kijiye.", "hi-en"),
    ("Your refund from Zoomcar India Pvt Ltd is being processed.", "hi-en"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--xlit-dir", required=True)
    ap.add_argument("--mlm")
    ap.add_argument("--encoder")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from frontend.renderer.pipeline import build_frontend
    fe = build_frontend(a.ckpt, a.xlit_dir, mlm=a.mlm, encoder=a.encoder, device=a.device)
    from frontend.common.sanitize import sanitize
    raws = [sanitize(r) for r, _ in SENTS]
    pairs = [p for _, p in SENTS]
    tags = fe._tag([r.split() for r in raws], pairs)
    outs = fe.batch([r for r, _ in SENTS], pairs)
    tally: Counter = Counter()
    for (raw, pair), r, t, out in zip(SENTS, raws, tags, outs):
        print(f"\n{pair} | {raw}")
        print("  tags: " + " ".join(f"{w}/{lab}" for w, lab in zip(r.split(), t["labels"])))
        print(f"  said: {out}")
        for w, lab in zip(r.split(), t["labels"]):
            k = w.strip(".,-").lower().split("-")[0]
            if k in ("pvt", "ltd", "co"):
                tally[(k, lab.split("~")[0])] += 1
    print("\n== suffix word -> label")
    for (k, lab), n in sorted(tally.items()):
        print(f"  {k:4} {lab:28} {n}")


if __name__ == "__main__":
    main()
