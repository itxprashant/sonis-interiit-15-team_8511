# Input sanitizer and robustness (§1.1 of the directions doc)

Branch `research/part3-input-robustness` (base `4d8c8d5`). Study package `eval/experiments/input_robustness/` (its
README holds every rule as written before its run, and every result). Ledger `outputs/input_robustness/campaign.json`
(10 h of the cluster walltime, the user's cap of 27 Nov 2026). This note is the summary.

## Question

The evaluation feeds us other teams' replies, written by whatever model they use. Format that does not change what a
person says (markdown, bullets, emoji, line breaks, curly quotes, native or full-width digits, zero-width characters,
capitals) can change what our frontend says. How much, and does one deterministic sanitizer before the tagger and the
readers undo it without costing anything on clean replies?

## What was built (all opt-in; nothing changes the default text)

| Piece | Where |
|---|---|
| The sanitizer: 13 rules (`nfc html newlines invisible spaces digits quotes markdown emoji breaks repeats punct_space case`), 0.2 ms a reply, idempotent, a per-rule `skip` for ablations | `frontend/common/sanitize.py`, tests `frontend/common/tests/test_sanitize.py` |
| Runtime switch | `Frontend(..., sanitize=True)`, `build_frontend(..., sanitize=True)`, bench `SANITIZE=1` (the tagger and every e2e frontend read the sanitized reply; decode and the Appendix C baseline read it as written) |
| An output guard | `frontend.common.sanitize.voice_text` (format residue dropped before TTS), bench `VOICE_GUARD=1` (our systems only) |
| A fallback chain for the voice | `Frontend.safe_speak` -> (speech, route): this frontend, else the rules-only labeller on the sanitized reply, else a last-resort reading, else `empty`; a route is left on an exception or any of `speech_problems` (empty, digit left, format residue, control character, runaway length). Tests `frontend/regex_based/tests/test_safe_speak.py` |
| Fuzz, stress, audio and baseline harnesses | `eval/experiments/input_robustness/{perturb,fuzz,stress,audio,malformed,job}.py` |

The sanitizer never touches a USSD code (`*121*2#`), a masked number (`****8149`), a hashtag or ID (`#TKT8841`), a
superscript (m²) or a fraction (½); it keeps acronyms, codes and the letters of IDs in capitals (`KL 37 RA 2431`,
`REG-66919960`) when it lowers a shouted reply.

## Results (v5 tagger `e2_v5_plus_v1` + regex renderer v5, `regex@e2e`; validation replies only, never `test`)

**Synthetic format changes, held-out replies.** 17 meaning-preserving perturbations (the 24 Nov fuzz's 11 plus line
breaks, partial shouting, inline code, en dashes, decomposed Unicode, a chat-style mix). Same words = the output's
words (punctuation and case ignored) equal those of the same reply's clean output.

| Run | Replies | Same words raw -> sanitized | Facts lost | Values lost |
|---|---|---|---|---|
| T1, sanitizer v1, `holdout` | 3,803 | 52.6 -> 93.8% (fail, < 95%) | 801 -> 19 | 378 -> 9 (fail) |
| T2, sanitizer v2, `holdout2` | 3,781 | 52.4 -> **96.0%** (pass) | 784 -> 12 | 371 -> 2 (fail) |
| T2, the 14 non-case changes | 2,953 | 52.8 -> **99.8%** | 746 -> **0** | 360 -> **0** |
| T2, `allcaps` `caps_run` `no_space_punct` | 828 | 51.1 -> 82.7% | 38 -> 12 | 11 -> 2 |
| T3, sanitizer v3, `holdout3`, 20 perturbations | 3,974 | 57.7 -> **95.2%** (pass) | 641 -> 11 | 337 -> 4 |
| T3, the 17 non-case changes | 3,210 | 59.3 -> **99.3%** | 609 -> **0** | 322 -> **0** (pass) |
| T4, sanitizer v4, dev-R `hold` (Gemma-written hard replies) | 5,830 | 58.3 -> **95.9%** (pass) | 851 -> 16 | 497 -> 3 |
| T4, the 17 non-case changes | 4,707 | 60.7 -> **99.8%** | 796 -> **0** | 474 -> **0** (pass) |

Text fact score (Appendix B list, `holdout`, clean 96.3): chat-style 54.6 -> 95.7, markdown bold 55.5 -> 95.7, inline
code 68.5 -> 97.3, native digits 74.6 -> 96.6, full-width digits 81.8 -> 96.6, glued punctuation 88.8 -> 94.7,
zero-width 93.2 -> 96.2, capitals 95.4 -> 96.0.

**Clean replies cost nothing.** All 1,187 validation replies: text fact score 95.44 -> 95.44, 0 facts and 0 values
lost (T1-c, T2-c). The replies whose words change are the set's own shouted replies, read better
(`SIR, आपका BILL PENDING` -> `Sir, आपका bill pending`).

**Writer models' own formatting (S1).** Qwen3-4B, Gemma-4-E4B and Sarvam-M reformatted the `holdout` replies as a
chat window and as a mobile notification; 574 rewrites kept every word. Unsanitized they lose 107 facts and 45 values
(Gemma's notification style: fact score 57.6); sanitized (v1, written before these texts existed) 1 fact and 0 values
(98.1); with v3, 0 values and 96.0% same words (T3-d).

**The baseline (B1).** Sarvam-M under Appendix C gets the formatted replies unchanged. It reads them about as well as
clean ones on average (62 -> 59-65) but churns reply by reply (398 facts lost, 334 gained over 14 perturbations). Our
system unsanitized falls below it under chat formatting (54.6 vs 65.0); sanitized it stays 30-40 points above it under
every format.

**Which rules matter, and a simple alternative (R1).** Removing one rule at a time on the trained path (`holdout3`):
`markdown` carries 434 facts / 209 values, `digits` 160 / 111, `invisible` 14 / 4, `punct_space` 13 values under
capitals and glued punctuation, `case` 2 values and 2.4 points of same words; the other eight rules tie on this set's
facts (they guard inputs it rarely has and cost nothing). A naive alternative (NFKC, strip every markdown mark and
emoji) loses 97 values and costs clean replies 1.5 fact points (94.47 -> 92.92): it strips the `*` and `#` of USSD codes
and masked numbers, which is why the sanitizer's markdown rule only removes paired emphasis.

**What the sanitizer cannot do.** A reply written in capitals has lost its case. The sanitizer restores it with tables
(acronyms, names, titles, units, months, English and romanised function words), and the v5 tagger already reads most
shouted replies right (`allcaps` fact score 95.4 unsanitized). The residue is in non-fact words and in one effect no
canonicalisation can undo: in T2 a `CHQ` the sanitizer kept as an acronym changed how the tagger read a MICR number nine
words later. A learned truecaser was considered and not built: the fact-level gap it could close is ~0.5 points.

**Malformed inputs (M1).** 59 hand-made degenerate inputs (empty, emoji only, 600 words, code fences, HTML, markdown
tables, JSON, control characters, RTL overrides, mixed scripts): no exception on any; unsanitized, 9 outputs carry
residue or control characters to the voice; sanitized, none; `safe_speak` routes 43 to the frontend and 16 (nothing
speakable) to `empty`.

**After the voice (A1).** 200 `holdout` replies through the Part 2 speaker and Indic-Transcribe: facts heard on
chat-formatted replies 49.0% unsanitized, 79.6% sanitized, 79.9% clean (+30.6 points; markdown bold alone 49.4%). The
text-level loss carries through TTS -> ASR unchanged. Residue alone harms too (A1b, 300 replies, with a re-sampling
control whose noise floor is +0.1 [-4.2, +4.4]): the same words plus emoji cost 5.1 points of facts heard [-9.2, -1.5],
plus list marks 5.5 [-9.6, -1.5]. Hence `voice_text`, an output-side guard on every text before TTS.

**At the voice (A2).** On the 65 `dev` replies whose text the sanitizer changes, facts heard 81.0% -> 82.8% (pooled;
per reply -1.5 [-9.2, +5.6], noise): the sanitizer costs nothing after the voice either. But OmniVoice with the Part 2
speaker's prompt returns **no audio at all** for some very short texts (`O K` from the reply "OK", `Rs.`), and invents a
word for a lone `?` ("हाँ"): a one-word reply can leave an item without an output.

**Short texts at the voice (A3-A5).** 26 short texts a frontend emits for one-word replies, 10 seeds: no audio in
11.5% of clips with the Part 2 prompt (`one` 4 / 10, `No`, `Hi`, `Rs.`, `ji`, `एक` 3 / 10), 5.0% with a full stop added,
4.6% under another (FLEURS) prompt; a fixed 1.2 s duration is worse. The voice also says the wrong word for many of them
(`one` -> "जी सर", `एक` -> "ठीक", `OK` -> "हाँ", `No.` -> "हाँ"). Reseeding alone leaves `Rs.` ~2.7% chance of no audio
after three attempts. So the frozen generator must check every clip (`clip_problems`) and reseed (`checked`), add a full
stop to a short text, and the team must decide what a one-word reply becomes when all attempts fail. The untrimmed
waveform of an empty clip is near-silence (A6: about -54 dBFS): the model, not the trimming, drops the word.

## Recommendation

1. Turn the sanitizer on for our system and every control (`sanitize=True` / `SANITIZE=1`), never for the baseline
   (Appendix C), and report it as an ablation row (with / without, on the fuzz and on clean text).
2. Run `voice_text` on every text our system sends to the voice (`safe_speak` does; bench `VOICE_GUARD=1`), never on
   the baseline's.
3. In the frozen generator: `safe_speak` for the text (a failed or empty reading never reaches the voice; nothing
   speakable -> `empty`, no TTS call), a full stop after a short text, `clip_problems` on every clip with Part 2's two
   reseeds (`checked`), and a declared last resort for a clip that is still empty.
4. Leave case restoration as it is: a learned truecaser could close at most ~0.5 fact points.

## Limits

- Text-level scores use the Appendix B list (strict verdict); the audio runs use one recogniser (the evaluation's) and
  one voice per language; no listener heard anything.
- The perturbations are ours or open models'; other teams' real replies may format differently.
- `fuzz` was read while the sanitizer was written; `holdout`, `holdout2`, `holdout3` and dev-R `hold` were each read
  only after their rules. Validation has no unused replies left; dev-R `hold` was written by Gemma for the renderer.
