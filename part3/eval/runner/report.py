"""REPORT.md from the score tables, in the bench's nomenclature (README):

    tagger             the MuRIL tagger gives the gold span a run of its class
    <frontend>@decode  gold tags in, text out: an accepted reading is said (for spans; an LLM reads no tags)
    <frontend>@e2e     tagger tags in (or raw text for an LLM), text out
    <frontend>@oracle  the e2e text through TTS -> ASR, heard on the primary ASR view
    oracle             the gold spoken text through TTS -> ASR: the error of TTS + ASR alone
    raw                the input unchanged, as text: the floor
"""
from __future__ import annotations

import math

import numpy as np

from eval.scoring import appendix_a

from .config import (
    CI_SEED,
    FACT_CLASSES,
    FAKE,
    OTHER_KINDS,
    OUT,
    PRIMARY_ASR,
    SET,
    SPLIT,
)
from .frontends import FRONTENDS
from .store import jload
from .systems import BASELINE_E2E, FINAL_DECODE, FINAL_E2E


def pct(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return 100 * float(np.mean(x)) if x else float("nan")


def _items(x):
    """{reply id: value} without the NaNs, from a pandas Series indexed by id or a {id: value} dict"""
    return {i: float(v) for i, v in dict(x).items() if v is not None and not math.isnan(v)}


def ci(x, measure, seed=None):
    """'mean (lo–hi)' in %, the Appendix A 95 % CI (eval.scoring.appendix_a): x = {reply id: value}, measure = the stable key (see the
    report's text) the draws are hashed from, seed = CI_SEED"""
    x = _items(x)
    if not x: return "—"
    m, lo, hi = appendix_a.ci(CI_SEED if seed is None else seed, measure, x)
    return f"{100 * m:.1f} ({100 * lo:.1f}–{100 * hi:.1f})"


def paired(a, b, measure, seed=None):
    """'diff (lo to hi)' in % of a - b over the reply ids both have (NaNs dropped); ONE key for both systems, so one set of draws serves both"""
    a, b = _items(a), _items(b)
    both = {i: a[i] for i in a if i in b}
    if not both: return "—"
    m, lo, hi = appendix_a.paired_ci(CI_SEED if seed is None else seed, measure, both, {i: b[i] for i in both})
    return f"{100 * m:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"


def md(rows, cols):
    cell = lambda v: f"{v:.1f}" if isinstance(v, float) and not math.isnan(v) else ("—" if isinstance(v, float) else str(v))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows])


class Tables:
    def __init__(self, spans, replies, tagger, names, views):
        self.S, self.R, self.T, self.views = spans, replies, tagger, views
        self.heard = f"heard_{PRIMARY_ASR}" if PRIMARY_ASR in views else (f"heard_{views[0]}" if views else None)
        have = set(names)
        fronts = list(FRONTENDS)
        self.columns = (["tagger"] + [f"{f}@decode" for f in fronts if f"{f}@decode" in have] + [f"{f}@e2e" for f in fronts if f"{f}@e2e" in have]
                        + [f"{f}@oracle" for f in fronts if self._audio(f"{f}@e2e")] + (["oracle"] if self._audio("oracle") else []) + ["raw"])

    def _audio(self, system):
        return self.heard in self.S and self.S[self.S.system == system][self.heard].notna().any()

    def rows_of(self, col, mask=None):
        """-> the verdict values of one column of the report ('tagger', 'spans@oracle', 'spans@e2e', 'oracle', ...)"""
        if col == "tagger":
            d = self.T if mask is None else self.T[mask(self.T)]
            return d.tag_ok
        system = "oracle" if col == "oracle" else col.replace("@oracle", "@e2e")
        d = self.S[self.S.system == system]
        if mask is not None: d = d[mask(d)]
        return d[self.heard] if col == "oracle" or col.endswith("@oracle") else d.text_ok

    def score(self, col, mask=None):
        return pct(list(self.rows_of(col, mask)))

    def value_score(self, col, mask=None):
        """share of facts whose VALUE is said (wording, language and spelling free); nan where the value scorer cannot judge"""
        if col == "tagger" or col == "oracle" or col.endswith("@oracle"): return float("nan")
        d = self.S[self.S.system == col.replace("@oracle", "@e2e")]
        if mask is not None: d = d[mask(d)]
        return pct(list(d["value"].dropna())) if "value" in d else float("nan")

    def reply_mean(self, col, **where):
        """mean reply score (%) of the replies matching `where` (pair=..., slice=...); nan for the tagger"""
        if col == "tagger": return float("nan")
        system = "oracle" if col == "oracle" else col.replace("@oracle", "@e2e")
        d = self.R[self.R.system == system]
        for k, v in where.items(): d = d[d[k] == v]
        c = f"reply_{self.heard[6:]}" if col == "oracle" or col.endswith("@oracle") else "reply"
        return pct(list(d[c])) if c in d else float("nan")

    def reply(self, col):
        if col == "tagger": return "—"
        system = "oracle" if col == "oracle" else col.replace("@oracle", "@e2e")
        d = self.R[self.R.system == system]
        c = f"reply_{self.heard[6:]}" if col == "oracle" or col.endswith("@oracle") else "reply"
        heard = col == "oracle" or col.endswith("@oracle")
        return ci(dict(zip(d.id, d[c])), f"{'reply_heard' if heard else 'reply_score'}/{system}") if c in d else "—"


def _bridge_line(tts):
    """With the bridge on: arrangements used and the mean first-audio and generation seconds a clip (tts.json), to set against an off run."""
    c = [v for v in tts["clips"].values() if v.get("arrangement")]
    if not tts.get("bridge") or not c: return ""
    from collections import Counter
    n = Counter(v["arrangement"] for v in c)
    f = [v["first_audio_seconds"] for v in c if "first_audio_seconds" in v]
    g = [v["generation_seconds"] for v in c if "generation_seconds" in v]
    return " (" + ", ".join(f"{a} {k}" for a, k in sorted(n.items())) + (f"; first audio {sum(f) / len(f):.2f} s, generation {sum(g) / len(g):.2f} s a clip" if f else "") + ")"


def write_report(spans, replies, tagger, names, views, tokens):
    T = Tables(spans, replies, tagger, names, views)
    meta = {s: jload(f"meta_{s}.json", {}) for s in names}
    tts = jload("tts.json", {"clips": {}, "failed": {}})
    cols, S, R = T.columns, spans, replies
    is_fact, is_name, is_other = (lambda d: d.group == "fact"), (lambda d: d.group == "name"), (lambda d: d.group == "other")
    L = [f"# Holy bench: {SET}/{SPLIT}, {R.id.nunique()} replies",
         "", (f"FAKE={FAKE}. TTS clips {len(tts['clips'])}, failed {len(tts['failed'])}, voice bridge {'on' if tts.get('bridge') else 'off'}"
         f"{_bridge_line(tts)}. ASR views: {views or 'none'}; `@oracle` and `oracle` use {T.heard and T.heard[6:]}."),
         "Levels and verdicts: see `eval/runner/README.md`. All numbers are %.", ""]
    if FAKE: L += [("**FAKE run (no models).** The `tagger` row and the tagger table are the gold labels scored against themselves, so ~100 means nothing; "
                   "`spans@decode` is the renderer on gold tags with identity transliteration (Hindi / Tamil words are not transliterated)."), ""]
    L += ["## 1. Summary", "",
          "`facts` = an accepted reading is said, word for word after spelling folds (the strict, Appendix B verdict). THIS IS THE SCORE.", "",
          ("`reply score` = a SEPARATE number, not a pooled one. For each reply, the share of its facts and names that are right (`others` do not count; "
          "a reply with neither is left out); then the average over replies, so a reply with one fact weighs as much as one with eight, and a missed name "
          "costs as much as a missed fact. The CI is a bootstrap over replies. Use `facts` for 'how many facts are right', `reply score` for 'how much of a "
          "typical reply is right'."), "",
          ("`numbers (control)` = the fact's numbers can be parsed back out of the text, in order, whatever the wording or language (`fact_said`). "
          "It is an UPPER BOUND, not an accuracy: it does not check units, currency, symbols (`10₹` read as `ten` passes, `*121*2#` with a star "
          "missing passes), whether a range was read as clock times, or ID punctuation; it skips EMAIL, foreign currencies and year-only dates "
          "(blank = not judged); on wrong-fact controls it accepts about 0.5 %. (For audio rows an email is also judged by this same lenient name-match "
          "on the transcript, 3.9 % false accepts, because the ASR writes it in native script: treat the EMAIL audio numbers as an upper bound.) Read the gap strict vs control as 'wrong wording or something the "
          "control cannot see', never as 'right'."), "",
          md([[c, T.score(c, is_fact), T.value_score(c, is_fact), T.score(c, is_name), T.reply(c), T.score(c, is_other),
               meta.get(c, {}).get("ms_per_reply", float("nan")), meta.get(c, {}).get("errors", 0)] for c in cols],
             ["system", "facts", "numbers (control)", "names", "reply score (95% CI)", "others", "ms/reply", "errors"]), ""]
    classes = [("fact", c) for c in FACT_CLASSES] + [("other", c) for c in OTHER_KINDS] + [("name", "NAME")]
    rows = []
    for g, c in classes:
        m = lambda d, g=g, c=c: (d.group == g) & (d.cls == c)
        n = int(m(tagger).sum())
        if n: rows.append([g, c, n] + [T.score(col, m) for col in cols])
    L += ["## 2. Every class", "", md(rows, ["", "class", "n"] + cols), ""]
    for pair in sorted(set(S.pair)):
        m = lambda d, p=pair: (d.pair == p) & (d.group == "fact")
        L += [f"## 3. {pair}", "", md([[c, T.score(c, m), T.score(c, lambda d, p=pair: (d.pair == p) & (d.group == "name")), T.reply_mean(c, pair=pair)] for c in cols],
                                   ["system", "facts", "names", "reply score"]), ""]
    slices = sorted(set(S.slice))
    L += ["## 4. By slice", "", "facts:", "", md([[c] + [T.score(c, lambda d, x=x: (d.slice == x) & (d.group == "fact")) for x in slices] for c in cols], ["system"] + slices), "",
          "reply score:", "", md([[c] + [T.reply_mean(c, slice=x) for x in slices] for c in cols], ["system"] + slices), ""]
    L += ["## 5. Tagger, per token", "", f"{tokens['n']} tokens: type {tokens['type_acc']:.1f}, language {tokens['lang_acc']:.1f}.", "",
          md([[k, v] for k, v in sorted(tokens["per_type"].items())], ["gold type", "type accuracy"]), ""]
    rows = []
    for s in [c for c in names if c.endswith(("@e2e", "@decode")) or c == "oracle"]:
        d = S[(S.system == s) & (S.group == "fact")]; n = max(len(d), 1); c = d.lost_at.fillna("").value_counts()
        rows.append([s, len(d)] + [100 * c.get(k, 0) / n for k in ("tagger", "normaliser", "frontend", "tts_asr")] + [100 * c.get("", 0) / n])
    L += ["## 6. Where facts are lost (share of all facts)", "",
          "tagger: the span got no run of its class. normaliser: tagged right, no accepted reading. frontend: an LLM got it wrong.",
          "tts_asr: right in text, no ASR view heard it (only for systems sent to audio).", "",
          md(rows, ["system", "facts", "tagger", "normaliser", "frontend", "tts_asr", "survive"]), ""]
    if views:
        rows = []
        for c in cols:
            if c == "oracle" or c.endswith("@oracle"):
                system = "oracle" if c == "oracle" else c.replace("@oracle", "@e2e")
                d = S[(S.system == system) & (S.group == "fact")]
                rows.append([c] + [pct(list(d[f"heard_{v}"])) if f"heard_{v}" in d else float("nan") for v in views])
        L += ["## 7. Facts heard, per ASR view", "", md(rows, ["system"] + views), ""]
    rows = []
    for a, b in [(FINAL_E2E, BASELINE_E2E), (FINAL_DECODE, FINAL_E2E)]:
        if a in names and b in names:
            ra = R[R.system == a].set_index("id").reply; rb = R[R.system == b].set_index("id").reply
            rows.append([f"{a} − {b}", paired(ra, rb, f"reply_score/{a}-{b}")])
    L += ["## 8. Paired differences (reply score, Appendix A 95% CI)", "", md(rows, ["comparison", "difference"]), ""]
    worst = S[(S.system == FINAL_E2E) & (S.group == "fact") & (S.text_ok == False)].head(25)
    if len(worst):
        L += [f"## 9. First 25 {FINAL_E2E} fact failures (full trace in joined.jsonl)", "",
              md([[r.id, r.cls, r.surface, r.tag_types, r.lost_at] for r in worst.itertuples()], ["id", "class", "surface", "tagger types", "lost at"]), ""]
    if "llm_ok" in S: L += judge_section(S, R)
    L += ps_section(R, names)
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


PS_MEASURES = (("ps_cer_tts", "CER vs TTS text"), ("ps_cer_gold", "CER vs gold text"), ("sv", "speaker similarity"))


def ps_section(R, names):
    """section 11: the PS's automatic measures (whisper-large-v3 CER, WavLM-SV speaker similarity), mean over replies per system and pair"""
    have = [m for m, _ in PS_MEASURES if m in R and R[m].notna().any()]
    L = ["## 11. PS automatic measures", "",
         ("CER = whisper-large-v3 transcript (language forced to the reply's, stage `asr whisper_v3`) against the text sent to the TTS (`CER vs TTS text`) "
         "or the item's gold spoken text (`CER vs gold text`), after NFC, lowercase, no punctuation, one space. `speaker similarity` = cosine of the "
         "clip and the speaker's enrollment wav, WavLM-base-plus-sv (stage `sv`). Mean over replies, x100, with the Appendix A 95 % CI "
         f"(seed {CI_SEED}). CI keys: `<measure>/<system>/<pair>`, measure = `ps_cer_tts`, `ps_cer_gold` or `sv`; "
         "the other CIs in this report use `reply_score/<system>`, `reply_heard/<system>` and, paired, `reply_score/<a>-<b>`."), ""]
    for m, label in PS_MEASURES:
        if m not in have: L += [f"{label}: not run (stage `{'sv' if m == 'sv' else 'asr whisper_v3'}`).", ""]
    if not have: return L
    systems = [x for x in names if x in set(R.system) and any(R[(R.system == x)][m].notna().any() for m in have)]
    pairs = sorted(set(R.pair))
    rows = []
    for x in systems:
        for p in pairs:
            d = R[(R.system == x) & (R.pair == p)]
            rows.append([x, p, int(d[have[0]].notna().sum())] + [ci(dict(zip(d.id, d[m])), f"{m}/{x}/{p}") for m in have])
    return L + [md(rows, ["system", "pair", "n"] + [dict(PS_MEASURES)[m] for m in have]), ""]


def kappa(a, b):
    """Cohen's kappa of two boolean verdict lists"""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not len(a): return float("nan")
    po, pa, pb = (a == b).mean(), a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def judge_section(S, R):
    """section 10: the strict list verdict next to the LLM judge's (eval/runner/judge.py), every system, both pairs, and the controls"""
    from .judge import JUDGE_FILE
    J = jload(JUDGE_FILE, {})
    d = S[S.llm_ok.notna() & (S.group != "name")]
    order = [x for x in dict.fromkeys(S.system) if x in set(d.system)]
    L = ["## 10. LLM judge (Gemma 4 31B, xgrammar) vs the strict verdict", "",
         ("`judge` = the span's verdict is `correct` AND the reply's is `same` (Appendix B, the accepted readings and the gold text in context; "
         "eval/scoring/llm_judge.py). `strict` = the `facts` score above. Controls: `oracle` (gold text) should be ~100, `raw` (input) ~0. "
         f"{len(J.get('errors', {}))} of {J.get('n_calls', 0)} judge answers malformed (their spans are left out)."), "",
         "facts, strict / judge, per pair; `span only` = the span verdict alone (no reply gate); `reply same` = share of replies the judge calls unchanged:", ""]
    pairs = sorted(set(d.pair))
    rows = []
    for x in order:
        row = [x]
        for p in pairs:
            f = d[(d.system == x) & (d.pair == p) & (d.group == "fact")]
            rows_r = R[(R.system == x) & (R.pair == p)]
            row += [pct(list(f.text_ok)), pct(list(f.llm_ok.astype(bool))), pct(list(f.llm_verdict == "correct")),
                    pct([v == "same" for v in rows_r.llm_reply.dropna()]) if "llm_reply" in rows_r else float("nan")]
        o = d[(d.system == x) & (d.group == "other")]
        rows.append(row + [pct(list(o.text_ok)), pct(list(o.llm_ok.astype(bool)))])
    L += [md(rows, ["system"] + [f"{p} {c}" for p in pairs for c in ("strict", "judge", "span only", "reply same")] + ["others strict", "others judge"]), ""]
    rows = []
    for x in order:
        f = d[(d.system == x) & (d.group == "fact")]
        a, b = f.text_ok.astype(bool).to_numpy(), f.llm_ok.astype(bool).to_numpy()
        rows.append([x, len(f), int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum()),
                     100 * float((a == b).mean()) if len(f) else float("nan"), kappa(a, b)])
    L += [("Agreement on facts (counts): `strict only` = in the accepted list but the judge says wrong; `judge only` = the judge accepts a "
          "reading the list lacks. Read both by hand before trusting either number."), "",
          md(rows, ["system", "facts", "both right", "strict only", "judge only", "both wrong", "agree %", "kappa"]), ""]
    verdicts = ("correct", "wrong_fact", "missing", "not_appendix_b") + (("out_of_pair",) if J.get("settings", {}).get("version") == "v2" else ())
    rows = []
    for x in order:
        f = d[(d.system == x) & (d.group == "fact")]; n = max(len(f), 1)
        rows.append([x] + [100 * float((f.llm_verdict == v).sum()) / n for v in verdicts] + [100 * float(f.llm_reply.isin(["changed", "rewritten"]).sum()) / n])
    L += ["Judge verdicts on facts (share of facts; `in changed reply` = the reply verdict was `changed`, whatever the span's verdict):", "",
          md(rows, ["system", *verdicts, "in changed reply"]), ""]
    v2 = J.get("settings", {}).get("version") == "v2"
    if v2:
        rv = ("same", "misread", "rewritten")
        rows = []
        for x in order:
            f = d[(d.system == x) & (d.group == "fact")]; o = d[(d.system == x) & (d.group == "other")]; rr = R[R.system == x].llm_reply.dropna()
            rows.append([x, int((f.llm_verdict == "out_of_pair").sum()), int((o.llm_verdict == "out_of_pair").sum()),
                         pct(list(f.llm_ok.astype(bool))), pct(list(o.llm_ok.astype(bool)))] + [int((rr == v).sum()) for v in rv])
        L += [("Judge v2: `out_of_pair` = spans read in a language outside the pair (never accepted); replies by verdict (`misread` = a non-item garbled, "
              "does not gate its spans; `rewritten` does). Names are not judged by the LLM (they need the recording)."), "",
              md(rows, ["system", "facts out_of_pair", "others out_of_pair", "facts judge", "others judge", *[f"replies {v}" for v in rv]]), ""]
    cut = {k: v for k, v in J.get("replies", {}).items() if k.startswith("cut|")}
    if cut:
        cs = [v for k, v in J["spans"].items() if k.startswith("cut|")]
        L += [(f"Meaning control `cut` (gold text without its last sentence, {len(cut)} replies): judged `same` "
              f"{100 * sum(v['verdict'] == 'same' for v in cut.values()) / len(cut):.1f} % (should be ~0; v2 `misread` counts as not rewritten: "
              f"{100 * sum(v['verdict'] == 'misread' for v in cut.values()) / len(cut):.1f} %); "
              f"spans `correct` {100 * sum(v['verdict'] == 'correct' for v in cs) / max(len(cs), 1):.1f} %."), ""]
    dis = d[(d.group == "fact") & (d.text_ok.astype(bool) != d.llm_ok.astype(bool)) & ~d.system.isin(["oracle", "raw"])].head(30)
    if len(dis):
        L += ["First 30 disagreements on facts (all in rows/spans.csv, `llm_*` columns):", "",
              md([[r.system, r.id, r.cls, str(r.surface).replace("|", "\\|"), "ok" if r.text_ok else "wrong", r.llm_verdict, r.llm_reply, str(r.llm_said).replace("|", "\\|")] for r in dis.itertuples()],
                 ["system", "id", "class", "surface", "strict", "judge", "reply", "said as"]), ""]
    return L
