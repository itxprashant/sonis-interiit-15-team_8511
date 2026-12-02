"""The side-by-side listening page: outputs/omnivoice_lang_tags/index.html, self-contained (each clip embedded as base64 MP3,
cached in mp3/). Rebuild on its own: python -m eval.experiments.omnivoice_lang_tags.page"""
from __future__ import annotations

import base64
import html
import json
import re

MODES = {"plain": "Plain (what the eval sends now)", "wrap": "Wrap: <|lang_start|>English<|lang_end|>",
         "switch": "Switch: <|lang_start|>en<|lang_end|> … <|lang_start|>hi/ta<|lang_end|>"}
_TAG = re.compile(r"(<\|lang_(?:start|end)\|>)")
_EN = re.compile(r"([A-Za-z][A-Za-z0-9'&/.,\- ]*[A-Za-z0-9]|[A-Za-z])")

CSS = """
:root{--bg:#f7f6f3;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e3e1dc;--en:#0b6bcb;--enbg:#e7f0fb;--tag:#a3470a;--tagbg:#fbeee3;--miss:#b3261e}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#141416;--card:#1e1e21;--ink:#ececee;--mute:#9a9aa2;--line:#2e2e33;--en:#7fb6f5;--enbg:#1b2a3d;--tag:#f0a56b;--tagbg:#3a2717;--miss:#f2b8b5}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI","Noto Sans","Noto Sans Devanagari","Noto Sans Tamil",sans-serif}
main{max-width:1200px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 6px}p.lede{color:var(--mute);margin:0 0 18px;max-width:80ch}
.bar{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:0 0 20px;font-size:14px}.bar label{display:flex;gap:6px;align-items:center}
.bar select,.bar input{font:inherit}
.row{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:0 0 16px}
.row h2{font-size:14px;font-weight:600;margin:0 0 4px;color:var(--mute)}.raw{font-size:13px;color:var(--mute);margin:0 0 12px}
.voice{margin-top:12px}.voice h3{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);margin:0 0 6px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}@media (max-width:820px){.grid{grid-template-columns:1fr}}
.cell{border:1px solid var(--line);border-radius:8px;padding:10px}.cell b{display:block;font-size:12px;margin-bottom:6px}
audio{width:100%;height:36px}.t{font-size:13px;margin-top:6px;word-break:break-word}.miss{color:var(--miss);font-size:13px;padding:8px 0}
.en{color:var(--en);background:var(--enbg);border-radius:3px;padding:0 2px}.tag{color:var(--tag);background:var(--tagbg);border-radius:3px;font:11px ui-monospace,monospace;padding:0 2px}
.meta{font-size:11px;color:var(--mute);margin-top:4px}
"""

JS = """
const auds=[...document.querySelectorAll('audio')];
auds.forEach(a=>a.addEventListener('play',()=>auds.forEach(b=>{if(b!==a)b.pause()})));
const seq=document.getElementById('seq');
auds.forEach((a,i)=>a.addEventListener('ended',()=>{if(!seq.checked)return;const g=a.closest('.grid');const n=[...g.querySelectorAll('audio')];const j=n.indexOf(a);if(j<n.length-1)n[j+1].play()}));
const f=document.getElementById('pair');f.addEventListener('change',()=>document.querySelectorAll('.row').forEach(r=>r.hidden=f.value&&r.dataset.pair!==f.value));
"""


def _show(text, mode):
    parts = []
    for chunk in _TAG.split(text):
        if _TAG.fullmatch(chunk): parts.append(f'<span class="tag">{html.escape(chunk)}</span>')
        elif mode == "plain": parts.append(_EN.sub(lambda m: f'<span class="en">{m.group()}</span>', html.escape(chunk)))
        else: parts.append(html.escape(chunk))
    return "".join(parts)


def _mp3_uri(out, key):
    import soundfile as sf
    mp3 = out / "mp3" / f"{key}.mp3"
    if not mp3.exists():
        mp3.parent.mkdir(exist_ok=True)
        y, sr = sf.read(out / "wav" / f"{key}.wav", dtype="float32")
        sf.write(mp3, y, sr, format="MP3", compression_level=0.6)
    return "data:audio/mpeg;base64," + base64.b64encode(mp3.read_bytes()).decode()


def write_page(rows, clips, voices, out):
    done = sum(1 for _ in clips); total = len(rows) * len(voices) * len(MODES)
    body = [(f"<h1>OmniVoice language tags: listening comparison</h1><p class=lede>Same reply, same voice, seed 0, same pinned "
            f"duration; only the inline tags differ. English runs are the Latin-script spans of the gold spoken form "
            f"(<span class=en>highlighted</span>). OmniVoice itself only uses <span class=tag>&lt;|lang_start|&gt;hi&lt;|lang_end|&gt;</span> "
            f"once per clip as a style prefix, so both tagged variants are out of distribution. {done}/{total} clips made.</p>"),
            ("<div class=bar><label>Pair <select id=pair><option value=''>both</option><option>hi-en</option><option>ta-en</option></select></label>"
            "<label><input type=checkbox id=seq checked> play the three variants in a row</label></div>")]
    for r in rows:
        stem = r["id"].replace(":", "_")
        body.append(f'<section class=row data-pair="{r["pair"]}"><h2>{html.escape(r["id"])}</h2><div class=raw>{html.escape(r["raw"])}</div>')
        for v in voices:
            body.append(f'<div class=voice><h3>Voice: {html.escape(v)}</h3><div class=grid>')
            for m, label in MODES.items():
                key = f"{stem}__{v}__{m}"; c = clips.get(key)
                au = (f'<audio controls src="{_mp3_uri(out, key)}"></audio><div class=meta>{c["dur"]} s</div>' if c
                      else '<div class=miss>not synthesised yet</div>')
                body.append(f'<div class=cell><b>{html.escape(label)}</b>{au}<div class=t>{_show(r[m], m)}</div></div>')
            body.append("</div></div>")
        body.append("</section>")
    page = (f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>OmniVoice lang tags</title><style>{CSS}</style><main>{''.join(body)}</main><script>{JS}</script></html>")
    (out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    from shared.paths import outputs_for

    from .variants import rows
    o = outputs_for("omnivoice_lang_tags"); clips = json.loads((o / "clips.json").read_text())
    write_page(rows(), clips, sorted({c["voice"] for c in clips.values()}, key=lambda v: v != "default"), o)
