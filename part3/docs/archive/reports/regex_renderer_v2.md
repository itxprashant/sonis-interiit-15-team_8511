# Renderer v2 (2026-10-27)

New layer `layers/layer4_render_v2.py`, a new rule chunker (`tagger/rule_chunker.py`), and scorer
updates in `eval/scoring/p3_score.py`. Design inspired by open TTS normalisers (e.g. NVIDIA NeMo TN). Readings
follow Appendix B. No code copied.

## Guarantees (all tested)
| invariant | result |
|---|---|
| no existing reading changes (577 eval specs, `baseline_snapshot.py compare`) | 0 canonical changes, 0 accepted removed (882 added) |
| every eval fact parses to the same spec as before | 500/500 replies |
| generated facts in every known format parse to the right value (I1) | 2,000 / type, 0 failures |
| readings contain no digit / ₹ % @ / + # (I2), are accepted (I3), carry the value for the scorer (I4) | en, hi, ta, 0 failures |
| `render()` never leaks digits or symbols, even with every fact tagged as a word (I6) | 500/500 (v1: 5/500) |
| Tamil number words round-trip through the scorer (I7) and match an independent table (I8) | 4,001/4,001, 99/99 |
| old tests | `test_render_ext.py` 164 passed, `test_score.py` 25/25 + 13/13 |

Run: `frontend/regex_based/tests/run_all.sh` (397 exact-output cases among others);
chunker: `python tagger/tests/test_rule_chunker.py [--synthetic] [-v]`.

## What is new
- **Formats** (v1 returned nothing):
  - ranges: `₹500-1000`, `₹2-3 lakh`, `4-7 PM`, `10:00 AM - 12:00 PM`, `10-12 Nov`, `10-15%`, `3.5%-4%`, `2-3`;
  - per-unit amounts: `₹500/kg`, `₹1,200/month`;
  - card expiry: `11/26`, `03/2027`;
  - dates: ISO `2025-08-15`, `19-Nov`, native months `15 अगस्त`, `ஆகஸ்ட் 15`;
  - times: `2300 hrs`, period words (`सुबह 6 बजे`, `रात 1 बजे` = 1 am, `காலை`), `6 मணி`;
  - native scale/currency/percent words: लाख, करोड़, हज़ार, லட்சம், கோடி, ஆயிரம், रुपये, ரூபாய், प्रतिशत, சதவீதம்;
  - ordinals: `3rd`, `10वां`, `3வது`;
  - other: negatives (`-5` → "minus five"; v1 read it as "fifteen"), `3.4K`, `% p.a.`, `*`/`•` masks, UPI with `-` (now read).
- **Tamil readings** for every fact type: `ta_int` with fused and combining forms (பன்னிரண்டாயிரத்து நானூற்று ஐம்பது) and
  sandhi, `ta_quantity` (இரண்டரை), Tamil dative for per-unit (மாதத்துக்கு), clock times with காலை/மதியம்/மாலை/இரவு. Added to
  `accepted()` (Appendix B: either language of the pair). This makes `canonical(f, "ta")` available for the reading-language
  head.
- **Safety nets in `render()`:**
  - words carrying digits or ₹ % @ are routed to the fact path (the tagger missed them);
  - a final sweep reads any leftover digit or symbol in the span's language (`a/c`, `&`, `+`, `#`, `/`);
  - script guard: a `.hi` fact in a Tamil reply is read in English, never in Devanagari.
- **Speaking styles, opt-in** via `render(..., speak_policy={...})`, all off by default until an audio A/B:
  - `pause_numbers`: comma between neighbouring facts;
  - `native_time`: `सुबह दस बजे` instead of "ten A M";
  - `cardinal_date`: "fifteen August";
  - `native_small_num`: small numbers in Hindi/Tamil.
- **Scorer:**
  - reads Tamil compound numbers, clock words (ஆறரை மணி) and `X மணி Y நிமிடம்`;
  - handles ranges, Hindi ordinals (तीसरा), negatives, `half percent`, and card-expiry dates.
  - This raised sarvam-m's Tamil text score from 61.4 to 70.5; it had been under-counted before.

## Rule chunker (`tagger/rule_chunker.py`, tier 1)
Priority-ordered matchers: UPI > IDs (phone, card, masked, plates, spaced groups) > time > date > amount > percent >
codes > numbers. Overlaps resolve by priority, then leftmost, then longest. A final pass guarantees every digit is
inside a chunk.

| set | exact span + type F1 | span-only F1 | digits covered |
|---|---|---|---|
| 500 handwritten eval replies (used to tune) | 98.7 | 99.7 | 3,982 / 3,982 |
| 3,000 held-out synthetic replies (unseen templates) | 94.2 | 96.8 | 29,953 / 29,953 |

Held-out time F1 is 78.7. Most of the gap is an annotation convention (templates keep `baje` outside the span, the
eval set includes it) and ambiguous bare forms like `7.40`. The tagger resolves these.

## v2.1 (2026-10-30, after the tagger label audit)
Label set unchanged (13 Gemma labels; no MEAS). Guide: `llm_tagging_eval/LABEL_GUIDE.md` v2.1.
- **URLs** (`sbi.co.in`, `www.irctc.co.in`, `https://…`) parse as `UPI` and are read character by character with
  "dot", "slash", "colon" (v2 read `sbi.co.in` as "S B I C O I N": the dots were lost, against Appendix B).
- **`24x7`, `24/7`, `10x12`** on a `NUM` label: "twenty four by seven" / चौबीस बाई सात / இருபத்துநான்கு பை ஏழு
  (v2 read "two four X seven", or a date "twenty fourth July").
- **Fractions** on `NUM`: `1/2`, `½`, `1½`, `2 1/2`, `3/4`, `2/3` → half / आधा / அரை, डेढ़, ढाई, पौन, दो बटा तीन, மூன்றில் இரண்டு.
- **Units:** a unit glued to the number (`5kg`, `2GB`) parses as `NUM` + unit (v2 spelled it as an ID). A unit token
  after a number fact (`5 kg`, `2 hrs`) stays a word but is written as said (`kilos`, `hours`); the fact reading is unchanged.
- **Safety nets:** URL tokens and fraction glyphs tagged as words are routed to `UPI` / `NUM`.
- **Period words said once:** `subah 10 AM` / `காலை 10 am` no longer give "सुबह सुबह" / "காலை காலை".
- Scorer: fractions, "by" readings and URLs are understood by `fact_said`.
- Tests: all invariants hold (2,000 / type), `test_render_v2_cases.py` 397 passed, `test_render_ext.py` 164,
  `test_score.py` 25/25 + 13/13, chunker unchanged (98.7 / 94.2 F1), snapshot: 0 canonical changes, 0 accepted removed.

## Not done / next
- Not yet wired into the frontend pipeline. The chunker becomes tier 1 when the new tagger (BIES + CRF + reading-language
  head) is trained.
- Copies of the library bundled for finished runs (the SageMaker audio bench, a Kaggle notebook) are frozen snapshots and are not updated; see `docs/archive.md`.
- Speaking styles need an audio A/B with the audio bench before being turned on.
