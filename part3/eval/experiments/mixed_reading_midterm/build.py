"""Build the self-contained pages: listen_hi-en.html, listen_ta-en.html (audio inlined as MP3) and scorer.html (holds the key).

    python -m eval.experiments.mixed_reading_midterm.build [WAV_DIR] [OUT_DIR]

WAV_DIR (default outputs/mixed_reading_midterm/wav) holds the clips named in wav_list.txt (fetch: README)."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import soundfile as sf

from shared.paths import OUTPUTS

HERE = Path(__file__).parent
NAMES = {"hi-en": "Hindi–English", "ta-en": "Tamil–English"}


def mp3(path):
    d, sr = sf.read(path)
    b = io.BytesIO(); sf.write(b, d, sr, format="MP3", compression_level=0.5, bitrate_mode="VARIABLE")
    return "data:audio/mpeg;base64," + base64.b64encode(b.getvalue()).decode(), len(d) / sr


def js(x):   # JSON safe inside <script>
    return json.dumps(x, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")


def main(wav=OUTPUTS / "mixed_reading_midterm" / "wav", out=OUTPUTS / "mixed_reading_midterm"):
    wav, out = Path(wav), Path(out); out.mkdir(parents=True, exist_ok=True)
    raw = (HERE / "key.json").read_text(encoding="utf-8")
    key, version = json.loads(raw), hashlib.sha256(raw.encode()).hexdigest()[:8]
    by = {c["code"]: c for c in key["clips"]}
    tmpl = (HERE / "listen.tmpl.html").read_text(encoding="utf-8")
    for pair, codes in key["order"].items():
        clips, secs = [], 0.0
        for c in codes:
            uri, dur = mp3(wav / by[c]["wav"]); secs += dur
            clips.append({"code": c, "text": by[c]["input"], "audio": uri})
        html = (tmpl.replace("__PAIR_UPPER__", pair.upper()).replace("__PAIR_NAME__", NAMES[pair])
                .replace("__N__", str(len(clips))).replace("__MINUTES__", str(round(secs * 2.2 / 60 / 5) * 5))
                .replace("__DATA__", js({"pair": pair, "version": version, "clips": clips})))
        p = out / f"listen_{pair}.html"; p.write_text(html, encoding="utf-8")
        print(f"{p}  {len(clips)} clips, {secs/60:.1f} min audio, {p.stat().st_size/1e6:.1f} MB")
    skey = {"seed": key["seed"], "systems": key["systems"], "version": version,
                "clips": [{k: c[k] for k in ("code", "item", "pair", "system")} for c in key["clips"]],
                "pairOf": {c["item"]: c["pair"] for c in key["clips"]}}
    p = out / "scorer.html"
    p.write_text((HERE / "scorer.tmpl.html").read_text(encoding="utf-8").replace("__KEY__", js(skey)), encoding="utf-8")
    print(p)


if __name__ == "__main__":
    main(*sys.argv[1:])
