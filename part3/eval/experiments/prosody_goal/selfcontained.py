"""Turn a listening pack into ONE self-contained HTML file (audio inlined), and build new absolute yes/no packs.

    python -m eval.experiments.prosody_goal.selfcontained convert <pack_dir> --out <file.html> [--name NAME]
    python -m eval.experiments.prosody_goal.selfcontained convert-all <root> --dest <dir>

``convert`` takes a pack folder as pack.py / code_sheet.py / the written-form builder write it (``index.html`` beside
``audio/`` or the wavs; or the pack's own folder holding ``public/index.html``) and writes one HTML file: every audio
reference (static ``src``/``href``, ``<source>``, and paths the page's script builds at run time such as
``'audio/' + code + '.wav'``) is a base64 data URI, local CSS and JS are inlined, and a pack that names an external
resource is refused. The text of a reply stays as hidden as the original page keeps it (the page's own script is not
touched). Answers are kept in ``localStorage`` under the pack name, so a refresh loses nothing, and an "Export answers
(JSON)" button is added when the page has none; it runs the page's own ``save()``, so the file has the page's schema
(pack.py: ``{pack, who, native, exported_at, plays, answers:[{item, codes, heard, fluent, pauses, same_speaker,
ratable, note}]}``; code_sheet: ``{sheet, who, exported_at, answers:[{code, typed}]}``; written form: ``{test, who,
native, exported_at, answers:[{code, choice, word, playsA, playsB}]}``), which pack.py ``score`` and code_sheet
``score`` read unchanged. Every JSON download is named ``<pack>_answers.json``. The private key is never read: a
pack folder with a file named like a key (``key*.json``, ``*private*``) is refused.

``build_absolute`` writes a NEW pack in which each clip gets absolute yes/no judgements (the problem statement's form).
Its export: ``{pack, kind:"absolute", who, native, exported_at, reference:bool, plays, answers:[{code, heard,
right_language, same_person, natural, reasons:[...], note}]}`` with ``yes``/``no``/null per question. ``code`` is a
blind hash of (pack, clip_id); ``build_absolute`` returns the code -> clip_id map (keep it private) and
``absolute_rows`` joins an export with it.
"""
from __future__ import annotations

import argparse
import base64
import fnmatch
import hashlib
import html as html_lib
import json
import mimetypes
import re
import sys
from collections.abc import Callable
from pathlib import Path

from shared.rng import rng_for

AUDIO_MIME = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".oga": "audio/ogg",
              ".opus": "audio/ogg", ".m4a": "audio/mp4", ".webm": "audio/webm"}
KEY_PATTERNS = ("key*.json", "*private*", "*_key*.json")
REASONS = [("pause_at_switch", "pause at a change of language"), ("stress_wrong", "stress in the wrong place"),
           ("flat_robotic", "flat, robotic"), ("too_fast", "too fast"), ("word_missing", "a word missing")]


class PackError(SystemExit):
    """A pack that cannot be converted safely; the message says why."""


def mime_of(rel: str) -> str:
    suffix = Path(rel).suffix.lower()
    if suffix in AUDIO_MIME:
        return AUDIO_MIME[suffix]
    guess = mimetypes.guess_type(rel)[0]
    if guess is None:
        raise PackError(f"no MIME type for {rel}")
    return guess


def data_uri(rel: str, raw: bytes) -> str:
    return f"data:{mime_of(rel)};base64,{base64.b64encode(raw).decode('ascii')}"


def js_json(obj) -> str:
    """JSON safe to put inside a <script> element."""
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def key_files(folder: Path) -> list[Path]:
    """Files or folders under ``folder`` whose name suggests a private key."""
    bad = []
    for p in sorted(folder.rglob("*")):
        name = p.name.lower()
        if any(fnmatch.fnmatch(name, pat) for pat in KEY_PATTERNS):
            bad.append(p)
    return bad


# ------------------------------------------------------------------------------------------------ the shim and tail
SHIM = """<script>/* self-contained: audio paths the page builds at run time resolve to inlined data */
(function () {
  const M = __MAP__, PACK = __PACK__;
  const fix = v => { if (typeof v !== 'string') return v; const k = v.replace(/^\\.\\//, ''); return Object.prototype.hasOwnProperty.call(M, k) ? M[k] : v; };
  [[HTMLMediaElement.prototype, 'src'], [HTMLSourceElement.prototype, 'src'], [HTMLAnchorElement.prototype, 'href']].forEach(([proto, prop]) => {
    const d = Object.getOwnPropertyDescriptor(proto, prop);
    Object.defineProperty(proto, prop, {get: d.get, set(v) { d.set.call(this, fix(v)); }, configurable: true});
  });
  const setAttr = Element.prototype.setAttribute;
  Element.prototype.setAttribute = function (n, v) { return setAttr.call(this, n, (n === 'src' || n === 'href') ? fix(v) : v); };
  const sweep = node => {
    if (node.nodeType !== 1) return;
    [node, ...node.querySelectorAll('[src],[href]')].forEach(e => ['src', 'href'].forEach(a => {
      const v = e.getAttribute(a); if (v !== null && fix(v) !== v) setAttr.call(e, a, fix(v)); }));
  };
  new MutationObserver(ms => ms.forEach(m => m.addedNodes.forEach(sweep))).observe(document, {childList: true, subtree: true});
  const click = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () {
    if (this.download && /\\.json$/i.test(this.download)) this.download = PACK.replace(/[^\\w.-]+/g, '_') + '_answers.json';
    return click.call(this);
  };
})();
</script>"""

TAIL = """<script>/* self-contained: keep answers across a refresh, and export them */
(function () {
  const PACK = __PACK__, KEY = 'rime-listening:' + PACK, HAS_EXPORT = __HAS_EXPORT__;
  let st = {}; try { st = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) {}
  const fields = () => Array.from(document.querySelectorAll('input,textarea,select'))
    .filter(e => !e.closest('#sc-bar') && !['button', 'submit', 'file'].includes(e.type));
  const fid = (e, i) => e.type === 'radio' ? 'r:' + e.name : e.type === 'checkbox' ? 'c:' + (e.name || e.id || i) + '=' + e.value : 'f:' + (e.id || e.name || '#' + i);
  function collect() {
    const o = {};
    fields().forEach((e, i) => { const k = fid(e, i);
      if (e.type === 'radio') { if (e.checked) o[k] = e.value; } else if (e.type === 'checkbox') o[k] = e.checked; else o[k] = e.value; });
    return o;
  }
  function persist() { try { localStorage.setItem(KEY, JSON.stringify(collect())); } catch (e) {} }
  fields().forEach((e, i) => { const k = fid(e, i); if (!(k in st)) return;
    if (e.type === 'radio') e.checked = (e.value === st[k]); else if (e.type === 'checkbox') e.checked = !!st[k]; else e.value = st[k]; });
  document.addEventListener('input', persist, true);
  document.addEventListener('change', persist, true);
  function generic() {
    const who = document.getElementById('who');
    const out = {pack: PACK, who: who ? who.value : '', exported_at: new Date().toISOString(), answers: collect()};
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
    a.download = PACK + '_answers.json'; a.click();
  }
  if (!HAS_EXPORT) {
    const bar = document.createElement('p'); bar.id = 'sc-bar';
    const b = document.createElement('button'); b.textContent = 'Export answers (JSON)';
    b.onclick = () => { persist(); if (typeof save === 'function') save(); else generic(); };
    const s = document.createElement('small'); s.textContent = ' Answers are kept in this browser; export when you are done.';
    bar.append(b, s); document.body.append(bar);
  }
})();
</script>"""

_SCRIPT_RE = re.compile(r"(<script\b[^>]*>.*?</script\s*>)", re.DOTALL | re.IGNORECASE)
_ATTR_RE = re.compile(r"""(?<![\w-])(src|href|poster)\s*=\s*(["'])(.*?)\2""", re.DOTALL | re.IGNORECASE)
_LINK_RE = re.compile(r"<link\b[^>]*>", re.IGNORECASE)
_EXTERNAL = re.compile(r"^\s*(?:[a-z][a-z0-9+.-]*:)?//|^\s*https?:", re.IGNORECASE)
_PASSTHROUGH = ("#", "data:", "mailto:", "javascript:", "blob:")


def _attr(tag: str, name: str) -> str | None:
    m = re.search(rf"""(?<![\w-]){name}\s*=\s*(["'])(.*?)\1""", tag, re.DOTALL | re.IGNORECASE)
    return m.group(2) if m else None


def inline_html(page: str, read: Callable[[str], bytes | None], audio: list[str], pack: str) -> str:
    """One self-contained page. ``read(rel)`` gives a local file's bytes or None; ``audio`` lists the audio files
    (relative, posix) the page may name at run time."""
    used: set[str] = set()

    def local(rel: str) -> bytes | None:
        rel = rel.split("#")[0].split("?")[0]
        rel = rel.removeprefix("./")
        return read(rel)

    def css(text: str) -> str:
        if re.search(r"@import|url\(\s*[\"']?\s*(?:https?:)?//", text, re.IGNORECASE):
            raise PackError("pack CSS names an external resource")

        def sub(m):
            ref = m.group(2).strip()
            if ref.startswith(_PASSTHROUGH):
                return m.group(0)
            raw = local(ref)
            if raw is None:
                raise PackError(f"CSS refers to a missing file: {ref}")
            return f"url({data_uri(ref, raw)})"
        return re.sub(r"""url\(\s*(["']?)(.*?)\1\s*\)""", sub, text)

    def attr_sub(m):
        name, quote, value = m.groups()
        if value.startswith(_PASSTHROUGH) or not value.strip():
            return m.group(0)
        if _EXTERNAL.match(value):
            raise PackError(f"external {name}: {value}")
        raw = local(value)
        if raw is None:
            if re.search(r"""['"+`${}\s]""", value):          # script-built text in a string, not a path
                return m.group(0)
            raise PackError(f"{name}={value!r}: no such file in the pack")
        used.add(value.split("#")[0].split("?")[0].removeprefix("./"))
        return f"{name}={quote}{data_uri(value.split('#')[0].split('?')[0], raw)}{quote}"

    def link_sub(m):
        tag = m.group(0)
        href = _attr(tag, "href")
        if href is None or href.startswith(_PASSTHROUGH):
            return tag
        if _EXTERNAL.match(href):
            raise PackError(f"external link: {href}")
        if "stylesheet" in (_attr(tag, "rel") or "").lower():
            raw = local(href)
            if raw is None:
                raise PackError(f"stylesheet missing: {href}")
            return f"<style>{css(raw.decode('utf-8'))}</style>"
        return _ATTR_RE.sub(attr_sub, tag)

    parts = _SCRIPT_RE.split(page)
    for i, seg in enumerate(parts):
        if i % 2:                                              # a <script> element
            head = re.match(r"<script\b[^>]*>", seg, re.IGNORECASE).group(0)
            src = _attr(head, "src")
            if src is None:
                continue
            if _EXTERNAL.match(src):
                raise PackError(f"external script: {src}")
            raw = local(src)
            if raw is None:
                raise PackError(f"script missing: {src}")
            attrs = re.sub(r"""\s+src\s*=\s*(["']).*?\1""", "", head[len("<script"):-1], flags=re.DOTALL | re.IGNORECASE)
            body = raw.decode('utf-8').replace('</script', '<\\/script')
            parts[i] = f"<script{attrs}>{body}</script>"
            continue
        seg = _LINK_RE.sub(link_sub, seg)
        seg = re.sub(r"(<style\b[^>]*>)(.*?)(</style\s*>)", lambda m: m.group(1) + css(m.group(2)) + m.group(3), seg, flags=re.DOTALL | re.IGNORECASE)
        parts[i] = _ATTR_RE.sub(attr_sub, seg)
    out = "".join(parts)
    table = {}
    for rel in audio:
        if rel not in used:
            raw = local(rel)
            if raw is not None:
                table[rel] = data_uri(rel, raw)
    shim = SHIM.replace("__MAP__", js_json(table)).replace("__PACK__", js_json(pack))
    meta = re.search(r"<meta\b[^>]*charset[^>]*>", out, re.IGNORECASE)
    if meta:
        out = out[:meta.end()] + shim + out[meta.end():]
    else:
        out = '<meta charset="utf-8">' + shim + out
    has_export = bool(re.search(r"export answers", page, re.IGNORECASE))
    tail = TAIL.replace("__PACK__", js_json(pack)).replace("__HAS_EXPORT__", "true" if has_export else "false")
    end = re.search(r"</body\s*>", out, re.IGNORECASE)
    return out[:end.start()] + tail + out[end.start():] if end else out + tail


def _fs_reader(root: Path):
    root = root.resolve()

    def read(rel: str) -> bytes | None:
        p = (root / rel).resolve()
        if root not in p.parents or not p.is_file():
            return None
        return p.read_bytes()
    return read


def resolve_pack(pack_dir: Path) -> tuple[Path, str]:
    """(folder with index.html, pack name). A pack's own folder holding public/ is read through public/ only."""
    pack_dir = Path(pack_dir).resolve()
    if (pack_dir / "index.html").is_file():
        src = pack_dir
    elif (pack_dir / "public" / "index.html").is_file():
        src = pack_dir / "public"
    else:
        raise PackError(f"{pack_dir}: no index.html (or public/index.html)")
    name = src.parent.name if src.name == "public" else src.name
    return src, name


def convert(pack_dir: Path, out: Path, name: str | None = None) -> Path:
    src, default = resolve_pack(pack_dir)
    bad = key_files(src)
    if bad:
        raise PackError("refusing to convert: the pack folder holds what looks like a private key: " + ", ".join(str(b.relative_to(src)) for b in bad))
    audio = sorted(p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_MIME)
    page = (src / "index.html").read_text(encoding="utf-8")
    html = inline_html(page, _fs_reader(src), audio, name or default)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def convert_all(root: Path, dest: Path) -> list[Path]:
    root = Path(root).resolve()
    found = sorted({p.parent for p in root.rglob("index.html")})
    if not found:
        raise PackError(f"{root}: no pack (index.html) found")
    made, seen = [], {}
    for folder in found:
        _, name = resolve_pack(folder)
        if name in seen:
            raise PackError(f"two packs named {name}: {seen[name]} and {folder}")
        seen[name] = folder
        made.append(convert(folder, Path(dest) / f"{name}.html", name))
    return made


# ------------------------------------------------------------------------------------------- absolute yes/no packs
ABS_PAGE = """<!doctype html><meta charset="utf-8"><title>Listening pack __PACK__</title>
<style>body{font-family:sans-serif;max-width:52em;margin:1.5em auto;line-height:1.45}fieldset{margin:1.2em 0;padding:.8em 1em}
legend{font-weight:bold}label{margin-right:1.2em}.text{background:#f4f4f4;padding:.5em;white-space:pre-wrap}
input[type=text]{width:30em}small{color:#555}.ref{background:#eef;padding:.6em;margin:1em 0}</style>
<h2>Listening pack __PACK__</h2>
<p>Each item is one clip. Listen once (replay only after a playback problem), then answer yes or no to each question
and tick anything that applies. If a fact question is shown, type what you heard first. The text appears only after
your answers are in. Private: please do not share the audio.</p>
<p>Your initials <input id="who" type="text" style="width:8em"> Native language <input id="native" type="text" style="width:10em"></p>
<div id="ref"></div>
<div id="items"></div>
<p><button id="export-btn" onclick="save()">Export answers (JSON)</button> <small>Answers are kept in this browser.</small></p>
<script>
const TRIALS = __TRIALS__, REF = __REF__, REASONS = __REASONS__, QS = __QS__, plays = {};
const el = (t, a, ...kids) => { const e = document.createElement(t); Object.assign(e, a || {}); kids.forEach(k => e.append(k)); return e; };
const field = (type, name, value, text) => { const l = el('label'); l.append(el('input', {type, name, value}), ' ' + text); return l; };
if (REF) document.getElementById('ref').append(el('div', {className: 'ref'}, 'Reference voice (the person the clips should sound like): ', el('audio', {controls: true, preload: 'none', src: REF})));
TRIALS.forEach((t, n) => {
  const box = el('fieldset', {id: 'item' + n}, el('legend', {}, 'Item ' + (n + 1) + ' of ' + TRIALS.length));
  const audio = el('audio', {controls: true, preload: 'none', src: 'audio/' + t.code + '.wav'});
  audio.addEventListener('play', () => { plays[t.code] = (plays[t.code] || 0) + 1; });
  box.append(el('div', {}, audio));
  if (t.fact_prompt) box.append(el('p', {}, t.fact_prompt), el('input', {type: 'text', id: 'heard' + n, autocomplete: 'off'}));
  QS.forEach(q => box.append(el('p', {}, q.text), field('radio', q.key + n, 'yes', 'Yes'), field('radio', q.key + n, 'no', 'No')));
  box.append(el('p', {}, 'What was wrong (tick any):'));
  REASONS.forEach(r => box.append(field('checkbox', 'why' + n, r[0], r[1])));
  const text = el('div', {className: 'text', hidden: true}, t.text);
  const show = el('button', {}, 'Show the text');
  show.onclick = () => { if (!answered(n)) { alert('Answer the questions above first.'); return; } text.hidden = false; };
  box.append(el('p', {}, show), text, el('p', {}, 'Comment ', el('input', {type: 'text', id: 'note' + n})));
  document.getElementById('items').append(box);
});
const pick = name => { const r = document.querySelector('input[name="' + name + '"]:checked'); return r ? r.value : null; };
const val = id => (document.getElementById(id) || {}).value || '';
function answered(n) { return QS.every(q => pick(q.key + n)) && (!TRIALS[n].fact_prompt || val('heard' + n).trim() !== ''); }
function save() {
  const rows = TRIALS.map((t, n) => ({code: t.code, heard: val('heard' + n), right_language: pick('lang' + n), same_person: QS.some(q => q.key === 'same') ? pick('same' + n) : null,
    natural: pick('natural' + n), reasons: Array.from(document.querySelectorAll('input[name="why' + n + '"]:checked')).map(e => e.value), note: val('note' + n)}));
  const out = {pack: __PACK__, kind: 'absolute', who: val('who'), native: val('native'), exported_at: new Date().toISOString(), reference: !!REF, plays, answers: rows};
  const a = el('a', {href: URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'})), download: __PACK__ + '_answers.json'});
  a.click();
}
</script>
"""


def blind_code(pack: str, clip_id: str) -> str:
    return hashlib.sha256(f"4|prosody-absolute|{pack}|{clip_id}".encode()).hexdigest()[:10]


def build_absolute(trials: list[dict], out_html: Path, pack_name: str, reference_wav: Path | None = None) -> dict:
    """Write a self-contained absolute yes/no pack. Each trial: {clip_id, wav_path, text, fact_prompt?}.

    Returns {"path", "codes": {code: clip_id}}; keep ``codes`` private. Questions: Right language?; Same person as the
    reference? (only when ``reference_wav`` is given); Natural?; plus reason ticks and, when ``fact_prompt`` is set, a
    typed fact. The text of an item stays hidden until its questions (and typed fact) are answered."""
    if not trials:
        raise PackError("no trials")
    ids = [t["clip_id"] for t in trials]
    if len(set(ids)) != len(ids):
        raise PackError("clip_id values must be unique")
    files, public, codes = {}, [], {}
    for t in trials:
        code = blind_code(pack_name, t["clip_id"])
        wav = Path(t["wav_path"])
        if not wav.is_file():
            raise PackError(f"missing audio: {wav}")
        if wav.suffix.lower() != ".wav":
            raise PackError(f"{wav}: the absolute pack takes wav clips")
        files[f"audio/{code}.wav"] = wav.read_bytes()
        codes[code] = t["clip_id"]
        public.append({"code": code, "text": t.get("text", ""), "fact_prompt": t.get("fact_prompt") or ""})
    order = rng_for("prosody_absolute", pack_name, "order")
    order.shuffle(public)
    ref = None
    if reference_wav is not None:
        files["audio/reference.wav"] = Path(reference_wav).read_bytes()
        ref = "audio/reference.wav"
    qs = [{"key": "lang", "text": "Right language?"}]
    if ref:
        qs.append({"key": "same", "text": "Same person as the reference?"})
    qs.append({"key": "natural", "text": "Natural?"})
    page = (ABS_PAGE.replace("Listening pack __PACK__", "Listening pack " + html_lib.escape(pack_name))
            .replace("__TRIALS__", js_json(public)).replace("__REF__", js_json(ref)).replace("__REASONS__", js_json(REASONS))
            .replace("__QS__", js_json(qs)).replace("__PACK__", js_json(pack_name)))
    html = inline_html(page, files.get, sorted(files), pack_name)
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return {"path": out, "codes": codes}


def absolute_rows(doc: dict, codes: dict[str, str]) -> list[dict]:
    """An absolute export joined with the private code -> clip_id map: one row per answered clip, yes/no as booleans."""
    flag = {"yes": True, "no": False, None: None}
    rows = []
    for a in doc["answers"]:
        if a["code"] not in codes:
            raise ValueError(f"answers of another pack: unknown code {a['code']}")
        rows.append({"clip_id": codes[a["code"]], "who": doc.get("who", ""), "right_language": flag[a["right_language"]],
                         "same_person": flag[a.get("same_person")], "natural": flag[a["natural"]], "reasons": list(a["reasons"]),
                         "heard": a["heard"], "note": a["note"]})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("pack_dir", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--name", default=None, help="pack name for localStorage and the export file (default: the folder name)")
    ca = sub.add_parser("convert-all")
    ca.add_argument("root", type=Path)
    ca.add_argument("--dest", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "convert":
        made = [convert(a.pack_dir, a.out, a.name)]
    else:
        made = convert_all(a.root, a.dest)
    for m in made:
        print(json.dumps({"html": str(m), "mb": round(m.stat().st_size / 1e6, 2)}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
