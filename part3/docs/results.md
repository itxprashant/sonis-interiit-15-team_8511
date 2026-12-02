# Results

Every Part 3 result that still holds, with what it was measured on and where it was logged. Other docs do not repeat these
numbers; when a new run replaces one, change it here and nowhere else.

Each row names a ledger entry by key. The keys are listed in [Ledger entries](#ledger-entries) with the exact
`docs/LOGBOOK.md` heading, so `grep -n '<heading>' docs/LOGBOOK.md` finds it. Line numbers are not used because every new
entry goes on top and shifts them. "Report" means `docs/reports/endterm_runs/endterm_runs.tex`.

## Read this first

- **Not the shipped voice, except the two "heard in Part 2's submitted voice" sections.** Those are spoken by the voice of the
  end-term outputs (bench `TTS_VOICE=part2_frozen`, the bench's default voice: Part 2's submitted `run_inference.sh`, our bridge
  off), with Part 2's dev enrollees as speakers (`P2C` set); without `P2C` the bench speaks in the shipped reference voices
  (`eval/runner/ref_voices/`, one per language), so its heard numbers differ from these. Every other heard number below was
  spoken by base OmniVoice with the `pvc_mix` prompt through our bridge (`TTS_VOICE=omnivoice`, 30 Nov). No heard number below
  used Part 2's development folder (`TTS_VOICE=part2`): that path had one debug smoke (235546: 35 clips, every stage) [voice].
  The end-term outputs' path (`eval/runner/generate.py` -> Part 2's submitted `run_inference.sh`) has had GPU smokes (jobs
  234758 and 237097: 4 and 8 clips, `--check` 0 flags).
- **The headline is "The shipped system (the assembled pipeline)"**: the code of the end-term outputs (2 Dec night; clean test 95.8,
  +29.0 over the baseline). Its validation, dev-R hold and hand-written numbers are those of the next section, "The shipped system
  (adapter tagger + the two-adapter short-form reader)", which is the system before the night update (2 Dec evening; not rerun).
  The sections named "shipped" below that are earlier systems, kept under the names they had when they ran. "The shipped system (C8L)" is the same system with C8L and L12 on MuRIL-base (`3b890a53`). "The C3 freeze" sections are the system frozen earlier the
  same day (`1dcd8d6e`: tagger C3, the table name path). The other runs used the end-term code up to `44c26ca3`, before the 30 Nov merge `a1776c9e`. That merge
  changed the text of 96 of the 1,698 clean replies; a gold rescore leaves ours unchanged [merge, g3]. The headline rerun on
  the merged code (jobs 223803, 223804) was deleted before it ran.
- **Four taggers.** "The shipped system (adapter ...)" uses the LoRA adapter on MuRIL-large; "The shipped system (C8L)" uses C8L (MuRIL-large, shipped on 2 Dec before the adapter; still in the download, not used for the outputs). "The C3 freeze"
  sections and the C3 rows in "Tagger" use C3 (`runs/C3/ckpt_8000.pt`, shipped 1-2 Dec; `B_s4` warm-started on the C2f data + C3
  cells). Every other row uses final_v7 `B_s4` (`ckpt_30000.pt`); the by-ear tables are B_s4 runs.
- **Short-form meanings** (`RIME_SENSE`, on since 1 Dec; L12 the default since 1 Dec evening: on MuRIL-base, on MuRIL-large
  from 2 Dec afternoon, two of its adapters `weights/sense_lora_large_2` from 2 Dec evening; B before it, now a research option
  whose weights are not shipped) are in the shipped-system
  and C3-freeze numbers only [c8l, frozen; sense, sense-b, sense-l12].
- **Shared source.** The eval replies and the tagger's labels both come from Gemma, so a shared blind spot would raise our
  score without helping listeners. The hand-written set is the check on this.

## How the numbers are made

- Facts: share of fact spans read right in an accepted reading (PS Appendix B). Reply score: the PS measure, per reply,
  averaged over replies.
- Text: scored on the frontend's output text. Heard: scored on the IndicConformer core transcript of the voice's audio.
- Brackets: Appendix A bootstrap interval, seed 4. A difference (Δ) is paired by reply.
- Sets: `test` 511 replies (264 hi-en, 247 ta-en; read once), the hand-written 100, dev-R hold 389, `validation` 1,187.

## The shipped system (the assembled pipeline), text (2 Dec, night)

The end-term outputs' system since the assembled pipeline (`GEMINI_FULL_PIPELINE`, ported into the main code, with its night update:
more genuine errors routed to the E4B fallback, D31 vehicle plates, a space before a glued currency sign): the section below plus
the frequency spelling ranker (`RIME_XLIT=freq`, `weights/spell_freq`), its E4B word fallback (`RIME_XLIT_FALLBACK=on`), fallback
retrieval (`RIME_FB_RETRIEVAL=fuzzy`) and the faster tagger / IndicXlit / E4B engines, on one shared MuRIL-large. Clean test 511, the
same command as below (job 246261, code `717deee2`): ours 95.8 (94.4–97.0), facts 96.7, numbers 99.6, names 92.7, others 90.4, the
assembled folder's own benchmark to the decimal. Ours − baseline +29.0 [+25.7, +32.3]; − rules-only control +3.4 [+1.7, +5.0]; − the
assembled pipeline before its night update (job 245730, code `a46c4faf`: 95.6) +0.2 [0.0, +0.4], 2 replies up and none down; − the
section below (same replies) +0.3 [+0.1, +0.7]. The GPU smoke of the end-term command (job 246260): 16 clips, 0 flags, every model
loaded as shipped, no machine path. The final code (`fcb4bb26`: the folder's hardening, the research switches' fallback to the shipped
weights; job 246584) reads every test reply as `717deee2` did: 95.8, 0 replies changed; its smoke (job 246533) 0 flags. Validation, dev-R hold and hand-written are the section below's (not rerun). [assembled]

## The shipped system (adapter tagger + the two-adapter short-form reader), text (2 Dec evening)

The end-term system before the assembled pipeline's night update (the headline section above adds that update): the tagger is a LoRA adapter on the shared MuRIL-large (`weights/tagger_lora_large`), the
short-form reader two LoRA adapters on the same MuRIL-large (`weights/sense_lora_large_2`), with main's audit fixes of 2 Dec
evening (Tamil decimal and duration crashes, sub-paise amounts, a range's second period word). `eval/jobs/ablate.sh ARMS=final`
from a tree of `bd865074` with the shipped weights, jobs 244732-244735. Δ paired by reply, Appendix A seed 4. [adapter]

| Comparison (reply score) | test (511) | validation (1,187) | dev-R hold (389) | hand-written (100) |
|---|---|---|---|---|
| Ours (`spans@e2e`) | 95.5 (94.0–96.8) | 95.9 (95.0–96.7) | 94.8 (92.9–96.5) | 90.8 (87.4–94.0) |
| Appendix C baseline | 66.8 (63.2–69.9) | 64.1 (61.9–66.4) | 59.1 (55.2–63.0) | 58.9 (52.2–64.9) |
| Ours − baseline | +28.6 [+25.3, +32.1] | +31.8 [+29.7, +34.2] | +35.7 [+31.2, +39.6] | +31.9 [+25.3, +38.7] |
| Rules-only tagger (lead-part control) | 92.1 (90.2–94.1) | 91.2 (89.7–92.5) | 91.8 (89.6–94.0) | 82.0 (76.9–86.5) |
| Ours − control | +3.3 [+1.7, +5.2] | +4.7 [+3.6, +5.9] | +3.0 [+1.3, +4.8] | +8.8 [+4.5, +12.8] |
| Ours − the C8L system below (same replies) | −0.1 [−0.4, +0.1] | +0.1 [−0.2, +0.5] | −0.2 [−1.3, +0.7] | +1.5 [+0.4, +2.7] |
| Ours − the C3 freeze | +0.2 [−0.5, +0.8] | +0.2 [−0.2, +0.5] | −0.2 [−1.4, +0.9] | +4.2 [+2.0, +6.6] |

Before main's evening fixes and with the twelve-adapter L12 (jobs 244325-244327, 244461) the same system read 95.4 / 95.7 / 95.1 /
89.7; the fixes and the two-adapter reader add +0.1 / +0.2 / −0.3 / +1.1 against it. Against the C8L system the shipped one is level
on test, validation and dev-R hold and +1.5 on hand-written. The GPU smoke of the end-term command on these weights (job 244731,
mock release of three teams) made 16 clips, 0 flags, the frontend loaded as shipped, no machine path. Not yet spoken in Part 2's
voice; the arms below are the C8L system's.

## The shipped system (C8L), text (2 Dec, code `3b890a53`)

The system of the end-term outputs as code.zip lays it out: tagger C8L (MuRIL-large, with the tokenizer it trained with), the
name reader with the proper-noun name tables, L12, the label repairs, the fast fallback engine. Headline: `eval/jobs/ablate.sh`
`ARMS=final` from that tree, jobs 242786-242789. Arms: the same jobs at `d966b0c2` (242635-242638: C8L before the run's tokenizer
files and `b139419d`'s tables), which give every reply the same score as the headline run on all four sets (2,187 replies; the
output text differs in 6 replies of ours, names such as Honey / Sunny now read by IndicXlit, none scored differently). Δ = final −
arm, paired by reply, Appendix A seed 4; reply score counts facts and names, `others` the other spans. [c8l]

| Comparison (reply score) | test (511) | validation (1,187) | dev-R hold (389) | hand-written (100) |
|---|---|---|---|---|
| Ours (`spans@e2e`) | 95.6 (94.2–96.9) | 95.7 (94.9–96.6) | 95.0 (93.3–96.5) | 89.3 (85.9–92.6) |
| Appendix C baseline | 66.8 (63.2–69.9) | 64.1 (61.9–66.4) | 59.1 (55.2–63.0) | 58.9 (52.2–64.9) |
| Ours − baseline | +28.8 [+25.4, +32.2] | +31.6 [+29.6, +34.0] | +35.9 [+31.5, +39.7] | +30.4 [+23.5, +37.3] |
| Rules-only tagger (lead-part control) | 92.1 (90.1–94.1) | 91.1 (89.6–92.4) | 92.3 (90.1–94.4) | 81.0 (76.0–85.5) |
| Ours − control | +3.5 [+1.9, +5.4] | +4.6 [+3.5, +5.8] | +2.7 [+1.0, +4.7] | +8.3 [+4.0, +12.8] |
| Ours − the C3 freeze (same replies) | +0.3 [−0.4, +0.9] | 0.0 [−0.2, +0.3] | 0.0 [−0.4, +0.5] | +2.7 [+0.8, +4.9] |

The cleaned baseline (`baseline_clean`) is within 0.1 of the baseline on every set.

| Arm (one switch) | Δ measure | test | validation | dev-R hold | hand-written |
|---|---|---|---|---|---|
| Name reader → the 1 Dec table path (`RIME_NAMES=table`) | reply | 0.0 | 0.0 [−0.1, +0.1] | 0.0 | +2.0 [+0.7, +3.4] |
| (same) | names | 0.0 | +0.2 [−0.4, +0.8] | 0.0 | +11.9 [+4.3, +21.3] |
| L12 off (`RIME_SENSE=0`) | others | +0.1 [0.0, +0.3] | +0.2 [0.0, +0.4] | +0.9 [−0.7, +2.6] | 0.0 |
| L12 → masked-LM reader (`l2r`) | others | +0.1 [0.0, +0.3] | +0.1 [0.0, +0.3] | +0.9 [−0.6, +2.6] | 0.0 |
| Label repairs D19–D27 off | others | +0.5 [0.0, +1.2] | +0.3 [+0.1, +0.6] | 0.0 | 0.0 |
| Fallback off | reply | +0.2 [0.0, +0.4] | 0.0 | 0.0 | −0.1 [−0.8, +0.3] |
| Attributes off | others | +0.5 [+0.1, +1.1] | +0.2 [−0.2, +0.5] | +0.2 [−1.2, +1.6] | 0.0 |
| Plain short forms off | others | +0.2 [0.0, +0.6] | +0.5 [+0.2, +0.9] | 0.0 | 0.0 |
| Transliteration none | reply | +2.7 [+1.9, +3.6] | +2.7 [+2.1, +3.3] | +2.5 [+1.5, +3.6] | +8.7 [+5.1, +12.6] |
| Transliteration top-1 | reply | −0.1 [−0.2, 0.0] | 0.0 | 0.0 | 0.0 |
| Sanitizer off | others | −0.5 [−1.1, −0.1] | 0.0 [−0.2, +0.4] | −0.2 [−1.2, +0.6] | 0.0 |
| Codes in native digits | others | −0.4 [−1.2, +0.3] | −0.2 [−0.5, 0.0] | −0.4 [−0.9, 0.0] | 0.0 |
| Gold v7 tags (decode level) | reply | +0.2 [−0.5, +0.9] | +0.1 [−0.1, +0.4] | −0.4 [−1.1, +0.1] | +1.3 [−0.2, +3.0] |

Reading: the shipped system keeps the gap to the baseline and its lead over the rules-only tagger on all four sets, every CI clear
of 0. Against the C3 freeze it is level on test, validation and dev-R hold and +2.7 on hand-written (the tagger, the name reader
and the rule changes together); the name-reader arm shows where: +11.9 names on hand-written, nothing on the other sets. L12, the
repairs and the other switches change no fact or name, as on C3; transliteration is the switch that matters.

## The shipped system (C8L), heard in Part 2's submitted voice (2 Dec, clean test 511)

Every reply of the test split spoken by Part 2's submitted inference (bench `TTS_VOICE=part2_frozen`, the voice of the end-term
outputs), as in "The C3 freeze, heard" below: the same 16 enrollees (Part 2's dev enrollees, `P2C` set), the same seed per reply, so a reply whose text did not change
keeps its clip; code `3b890a53`, job 242790 (one A100; 80 new clips, 1,935 in all, 0 failed). Heard = IndicConformer core
transcript; CER = whisper-large-v3 against the gold spoken text; Δ paired by reply. [c8l-heard]

| Heard reply score | value | Δ ours − this |
|---|---|---|
| Ours (`spans@e2e`) | 90.1 (87.8–92.2) | |
| Rules-only tagger (lead-part control) | 86.9 (84.5–89.3) | +3.2 [+0.9, +5.4] |
| Appendix C baseline | 66.2 (62.6–69.8) | +23.9 [+20.1, +27.4] |
| Gold spoken text, same voice (`oracle`) | 94.4 (92.9–95.8) | −4.3 [−6.3, −2.3] |
| Ours, the C3 freeze | 90.1 (87.8–92.1) | 0.0 [−1.0, +1.0] |

| PS measure, by pair | ours | rules-only | baseline | gold text | Δ ours − baseline |
|---|---|---|---|---|---|
| CER vs gold text, hi-en (264) | 46.8 (44.6–48.9) | 48.5 (45.9–51.5) | 65.4 (58.2–72.7) | 44.8 (42.8–46.9) | −18.6 [−26.8, −11.7] |
| CER vs gold text, ta-en (247) | 54.1 (49.0–60.2) | 54.6 (49.7–60.7) | 86.9 (76.4–99.9) | 51.2 (46.0–57.2) | −32.8 [−44.0, −23.5] |
| Speaker similarity, hi-en | 95.4 (95.0–95.8) | 95.5 | 95.2 | 95.6 | +0.2 [−0.1, +0.4] |
| Speaker similarity, ta-en | 97.3 (97.2–97.5) | 97.3 | 97.3 | 97.2 | +0.1 [0.0, +0.2] |

Reading: by ear the shipped system is where the C3 freeze was (Δ 0.0): +23.9 over the baseline, +3.2 over the rules-only tagger
(CI clear of 0), 4.3 below the gold text in the same voice. The next sections are the C3 freeze.

## The C3 freeze, text (2 Dec, code `1dcd8d6e`)

The shipped system as code.zip lays it out (C3 export, L12 shipped copy, label repairs, the fast fallback engine; `eval/jobs/ablate.sh`
from the unpacked zip, jobs 239760-239763, arms read once). Δ = final − arm, paired by reply, Appendix A seed 4. Reply score counts
facts and names; short forms are scored in `others` (the share of other spans read right per reply). [frozen]

| Comparison (reply score) | test (511) | validation (1,187) | dev-R hold (389) | hand-written (100) |
|---|---|---|---|---|
| Ours (`spans@e2e`) | 95.3 (93.9–96.6) | 95.7 (94.8–96.5) | 95.0 (93.2–96.6) | 86.6 (82.8–90.2) |
| Appendix C baseline | 66.8 (63.2–69.9) | 64.1 (61.9–66.4) | 59.1 (55.2–63.0) | 58.9 (52.2–64.9) |
| Ours − baseline | +28.5 [+25.0, +31.9] | +31.6 [+29.5, +34.0] | +35.9 [+31.6, +39.7] | +27.7 [+20.6, +34.7] |
| Rules-only tagger (lead-part control) | 92.1 (90.1–94.1) | 91.1 (89.7–92.4) | 92.3 (90.1–94.4) | 80.2 (75.2–84.7) |
| Ours − control | +3.2 [+1.7, +5.1] | +4.6 [+3.4, +5.8] | +2.7 [+0.9, +4.6] | +6.4 [+2.8, +10.5] |

The cleaned baseline (`baseline_clean`) is within 0.2 of the baseline on every set.

| Arm (one switch) | Δ measure | test | validation | dev-R hold | hand-written |
|---|---|---|---|---|---|
| L12 off (`RIME_SENSE=0`) | others | +0.1 [0.0, +0.3] | +0.2 [0.0, +0.4] | +0.9 [−0.7, +2.6] | 0.0 |
| L12 → masked-LM reader (`l2r`) | others | +0.1 [0.0, +0.3] | +0.1 [0.0, +0.3] | +0.9 [−0.6, +2.5] | 0.0 |
| Label repairs D19–D27 off | others | +0.3 [0.0, +0.9] | +0.5 [+0.1, +0.9] | 0.0 | +1.2 [0.0, +2.9] |
| Fallback off | reply | +0.1 [−0.1, +0.4] | 0.0 [0.0, +0.1] | +0.3 [0.0, +0.8] | +0.1 [−0.6, +0.9] |
| Attributes off | others | +0.5 [+0.1, +1.1] | +0.2 [−0.1, +0.5] | −0.4 [−2.2, +1.2] | 0.0 |
| Plain short forms off | others | +0.3 [0.0, +0.7] | +0.5 [+0.2, +0.9] | 0.0 | +0.3 [0.0, +0.9] |
| Transliteration none | reply | +2.7 [+1.9, +3.6] | +2.7 [+2.1, +3.2] | +2.5 [+1.5, +3.6] | +6.6 [+3.6, +10.0] |
| Transliteration top-1 | reply | −0.1 [−0.2, 0.0] | 0.0 | 0.0 | 0.0 |
| Sanitizer off | others | −0.5 [−1.1, −0.1] | 0.0 [−0.2, +0.3] | 0.0 [−1.2, +0.8] | 0.0 |
| Codes in native digits | others | −0.1 [−0.8, +0.4] | −0.3 [−0.6, 0.0] | −0.4 [−1.0, 0.0] | 0.0 |
| Gold v7 tags (decode level) | reply | +0.1 [−0.5, +0.8] | +0.1 [−0.1, +0.4] | −0.5 [−1.2, −0.1] | +0.8 [−0.6, +2.1] |

Reading: the trained tagger's contribution and the gap to the baseline hold on the frozen system, every CI clear of 0. L12, the
label repairs and the other switches change no fact or name; L12 adds at most a few tenths on `others`, at the edge of its CI on
test and validation (no gain on dev-R hold or hand-written), for about 3.5 ms more per reply. Transliteration is the switch that
matters. Every number here is text; the heard numbers in Part 2's submitted voice are in the next section (test).

## The C3 freeze, heard in Part 2's submitted voice (2 Dec, clean test 511)

Every reply of the test split spoken by Part 2's submitted inference (`part2/scripts/run_inference.sh --system final`, the voice of
the end-term outputs; bench `TTS_VOICE=part2_frozen`), 16 of Part 2's dev enrollees rotated per reply (`P2C` set), one seed per reply for
every system; code `17ef29f9` (the frozen system + the bench option). 1,855 clips, 0 failed (jobs 239959-239962, merged and
scored in 240589). Heard = scored on the IndicConformer core transcript; CER = whisper-large-v3, language forced, against the
item's gold spoken text (PS measure); speaker similarity = WavLM-base-plus-sv against the enrollment. Δ paired by reply. [frozen-heard]

| Heard reply score | value | Δ ours − this |
|---|---|---|
| Ours (`spans@e2e`) | 90.1 (87.8–92.1) | |
| Rules-only tagger (lead-part control) | 86.9 (84.5–89.3) | +3.2 [+1.1, +5.4] |
| Appendix C baseline | 66.2 (62.6–69.8) | +23.9 [+20.1, +27.6] |
| Gold spoken text, same voice (`oracle`) | 94.4 (92.9–95.8) | −4.3 [−6.3, −2.3] |

| PS measure, by pair | ours | rules-only | baseline | gold text | Δ ours − baseline |
|---|---|---|---|---|---|
| CER vs gold text, hi-en (264) | 46.9 (44.8–49.0) | 48.5 (45.7–51.4) | 65.4 (58.1–72.9) | 44.8 (42.7–46.8) | −18.5 [−26.6, −11.3] |
| CER vs gold text, ta-en (247) | 54.6 (49.6–60.4) | 54.6 (49.8–61.2) | 86.9 (76.2–98.4) | 51.2 (46.0–57.0) | −32.3 [−43.3, −22.8] |
| Speaker similarity, hi-en | 95.4 (95.0–95.7) | 95.5 | 95.2 | 95.6 | +0.1 [−0.1, +0.4] |
| Speaker similarity, ta-en | 97.3 (97.2–97.5) | 97.3 | 97.3 | 97.2 | +0.1 [−0.1, +0.2] |

Reading: by ear the frozen system keeps the gap to the baseline (+23.9) and its lead over the rules-only tagger (+3.2, CI clear of 0;
CER against the control is level). It stays 4.3 below the gold text spoken in the same voice. Whisper's CER is high for every text,
the gold text included (44.8 hi-en, 51.2 ta-en): it is the floor of this voice and recogniser on code-mixed replies, not a reading
error. Speaker similarity does not depend on the text. The baseline's CER against the text it sent to the voice is lower in hi-en
(40.1) because digits come back as digits; against the gold spoken text it is 65.4.

## Tagger

| Result | Set | Value | Logged |
|---|---|---|---|
| Facts end to end (`spans@e2e`) | test | 95.4 (hi-en 97.0, ta-en 93.6) | tag-test |
| Reply score, names, others (text) | test | reply 94.6 (93.1–96.0), names 91.2, others 87.5 | tag-test |
| Facts by class | test | MONEY 91.7, DATETIME 93.7, PHONE 100, ID 99.0, EMAIL 96.8, RANGE 91.4 | tag-test |
| Per token: type, language | test | 95.2, 97.8 | tag-test |
| Pick: variant A vs B (facts e2e, mean of 3 seeds) | dev-R tune + hold | A 92.27, B 92.04; B kept (inside the 0.3 margin); `B_s4` 92.32 | tag-pick |
| Facts e2e, report only | validation | `B_s4` 95.1, `m_ind` 94.5 | tag-pick |
| C3 vs `B_s4`: spans won / lost (spans@e2e, same code, planner repairs off) | 7 sets (test, validation, dev-R hold, hand-written, hard, Bhojpuri val + test; 9,138 spans) | 59 / 27 (seeds 5, 6: 56 / 34, 55 / 32) | c3 |
| C3 + planner shape repairs vs `B_s4` without | same 7 sets | 64 / 14; span accuracy 92.8 -> 93.4 (test 15 / 2, validation 28 / 5, dev-R 9 / 4, hand-written 8 / 1, hard 1 / 2, Bhojpuri 3 / 0) | c3 |
| `B_s4` + planner shape repairs vs `B_s4` | same 7 sets | 12 / 1 | c3 |
| Facts e2e, text (holy run with audio) | hand-written | `B_s4` 86.3, C2e-warm 85.6, C3 86.6 | c3 |
| Tagger regression suite, C3 vs `B_s4` (tags %) | `tagger/tests/regress` (669 rows) | proper nouns held-out 13 -> 80, products 0 -> 73, dotted short forms 50 -> 88, hrs clocks 95 -> 100, number language 100 -> 95 (one row) | c3 |

## End to end, by ear: test

| System | Codes said in | Facts, text | Facts, heard | Reply, heard | Logged |
|---|---|---|---|---|---|
| Ours | English (the default) | 95.6 | 84.8 | 86.1 (83.7–88.6) | codes-test |
| Ours | native digit words | 95.4 | 76.2 | 80.0 (77.4–82.7) | r1 |
| Rules-only control | English | 92.7 | 81.6 | | rules-en |
| Rules-only control | native digit words | 92.5 | 73.1 | 76.6 | r1 |
| Appendix C baseline | as written | 64.4 | 56.7 | 62.7 (59.4–66.2) | r1 |
| Baseline, cleaned | as written | 64.2 | 56.0 | 62.6 (58.9–66.3) | codes-test |
| Oracle: gold text through the voice | gold | 100 | 90.0 | 90.0 (87.9–92.0) | r1 |

| Difference, reply heard | Δ | Logged |
|---|---|---|
| Ours, codes in English − ours, native | +6.1 [+3.9, +8.3] | codes-test |
| Ours − rules-only, both in English | +3.1 [+0.5, +5.4]; in text +3.4 [+1.8, +5.3] | rules-en |
| Ours − rules-only, both native | +3.4 [+0.7, +5.9] | r1 |
| Ours (native) − baseline | +17.3 [+13.2, +21.2] | r1 |
| Ours (native) − baseline, cleaned | +17.4 [+13.3, +21.4] | codes-test |
| Ours (native) − oracle | −10.0 [−13.2, −7.0] | r1 |

## End to end, by ear: hand-written 100

Values after the corrected gold rescore (g3); ours did not move in it.

| System | Codes said in | Facts, text | Facts, heard | Reply, heard | Logged |
|---|---|---|---|---|---|
| Ours | native digit words | 86.3 | 76.0 | 80.4 (75.5–85.1) | g3; Report §R1 |
| Ours | English | | 79.5 | +3.4 [+0.6, +6.7] over native | r3 |
| Rules-only control | native digit words | 77.7 | 68.2 | 74.0 | g3 |
| Appendix C baseline | as written | 56.5 | 54.5 | 63.4 | g3 |
| Oracle | gold | 100 | 87.3 | 89.8 (86.5–93.1) | g3; Report §R1 |

| Difference | Heard | Text | Logged |
|---|---|---|---|
| Ours − rules-only, both native | +6.4 [+2.1, +10.9] | +8.7 [+4.5, +13.3] | g3 |
| Ours − rules-only, both in English | +6.9 [+2.5, +11.2] | +8.7 | g3 |
| Ours − baseline | +17.0 [+11.2, +23.6] | +28.0 [+21.1, +35.0] | g3 |

## End to end, by ear: dev-R hold (the set that chose `RIME_CODES=en`)

| Result | Value | Logged |
|---|---|---|
| Reply heard, ours native → English | 81.4 (78.3–84.2) → 87.3 (84.7–90.0), Δ +5.9 [+3.4, +8.5] | codes-devr |
| Facts heard, native → English | 77.1 → 85.1; facts in text 94.3 either way | codes-devr |
| Code and phone spans heard | +21.8 [+14.7, +29.2] | codes-devr |

## Parts and switches

| Part | Set | Result | Logged |
|---|---|---|---|
| P1 planner | dev-R hold, e2e meaning | 93.9 → 95.8 (the trimmed planner keeps 95.8) | planner, planner-trim |
| P1 planner | validation, e2e facts | 95.2 either way | planner |
| Short-form meanings: rules, then MuRIL where they leave the form | dev-S, macro over 9 families | rules 73.4 → 79.6, +6.2 [+5.1, +7.3]; dev-R output unchanged | sense |
| Short-form meanings, B: six fine-tuned MuRIL scorers after the rules (`RIME_SENSE=pair`; a research option, weights not shipped) | dev-R tune (294 forms) / dev-S macro / dev-R hold (113) / eval validation (99) | 290 / 94.97 / 110 / 98 (rules 289 / 73.4 / 107 / 92); 5.7 GB, 51 ms per form (A100) | sense-b |
| Short-form meanings, L12: one MuRIL-base + twelve LoRA adapters (`RIME_SENSE=lora`, the default 1-2 Dec; `weights/sense_lora`) | same | 290 / 95.27 / 111 / 97; 1.1 GB, 35.6 ms per form, 3.1 GB GPU peak (A100) | sense-l12, sense-l12-engine |
| Input sanitizer | dev-R tune, perturbed | chat-style formatting 46.4 → 92.7 (clean 92.7); 17 format changes lose 0 facts (2,148 without it) | sanitizer |
| Transliteration off (R3) | test | reply text −2.3 [−3.1, −1.5], heard −0.4 [−2.1, +1.2]; names text 91.2 → 78.5 | r3 |
| Gold v7 tags in place of the tagger (R3) | test | heard +0.9 [−1.2, +2.9], text +1.3 [+0.5, +2.4] | r3 |
| Name reader (`RIME_NAMES=reader`, the default) vs the 1 Dec name path (`table`) | validation, names | e2e 90.8 → 91.1, decode 90.9 → 91.3; ta-en e2e 87.5 → 88.2; facts unchanged (97.1 / 96.8); 3 replies better, 1 worse per level | name-reader |
| Name lexicon: the Gemma 4 31B-it spellings in the reference tables' gaps (round 10 on the full fill, shipped) | held-out gazetteer titles (1,500 per language) / dev-R tune names, no eval pool / validation names | hi exact title 0.479 → 0.508, ta 0.353 → 0.362; dev-R e2e exact native 0.887 → 0.912 (said 0.991 either way); validation unchanged (91.1 e2e / 91.3 decode, 0 replies changed) | name-gemma |
| Name tables: proper nouns only (common English words to IndicXlit) and the Gemma fill's audited misreadings out (shipped) | validation names | 91.1 e2e / 91.3 decode, facts 97.1 / 96.8: 0 replies changed; lexicon 90,737 → 79,364 rows, phrases 354,572 → 314,771 | name-proper |
| `RIME_XLIT=head` (spelling adapter on MuRIL-large; a research option, weights not shipped) vs `rerank` (then the default), C8L tagger | validation | identical: names 91.1 e2e / 91.3 decode, facts 96.9 / 97.1; 59 / 63 replies spelled differently, 0 reply scores changed (not decided) | xlit-head |

## Second measures: LLM judge and Part 4

| Measure | Set | Result | Logged |
|---|---|---|---|
| Judge v2 (Gemma 31B), ours − baseline | test | strict +33.8 [+30.0, +37.6], judge +43.0 [+37.9, +47.6] | r3 |
| Judge v2, ours − rules-only | test | strict +4.0 [+2.2, +6.1], judge with the reply gate −1.0 [−3.4, +1.5] | r3 |
| Judge v2, ours with codes in English | test | strict 95.6, judge 92.4 | judge-codes |
| Part 4, codes in English − native | test | naturalness −0.026 [−0.065, +0.006], pronunciation −0.004 [−0.022, +0.013] | p4-codes |

Part 4 fed each system's own text tracks the share of Latin script in that text, not whether the reply is read right
[p4-bias]. Read its numbers with that in mind.

## Latency (one A100, 50 test replies, one at a time)

| Stage | Median | p90 |
|---|---|---|
| Whole frontend | 24.6 ms | 68.5 ms |
| Tagger (`B_s4`) | 18.6 ms | 20.9 ms |
| Sarvam-M, first token | 62 ms | 65 ms |
| Sarvam-M, whole completion | 2,564 ms | 5,063 ms |

Run 220861. Logged: none; Report §latency only.

## Frontend latency, before vs after the 1 Dec deepening (one A100, 25,821 replies, paired)

| Per reply | Before `73faf419` | After `6ad49570` | Before − after (95% CI) |
|---|---|---|---|
| Mean, one at a time | 51.0 ms | 48.3 ms | 2.6 ms [2.5, 2.9] |
| Median, one at a time | 26.0 ms | 23.4 ms | 2.3 ms [2.3, 2.3] (median paired gap) |
| p90 | 124.1 ms | 121.3 ms | |
| p99 | 271.8 ms | 266.0 ms | |
| Batch of 64 (one pass each, no CI) | 34.8 ms | 31.9 ms | |

Spoken text: 0 of 25,821 differ. A/A floor (the before tree in both slots, 5,000 replies): 0.6 ms [0.5, 0.6], so the
deepening saves about 2.0 ms per reply (about 4%). Sets: eval `clean`, `devr`, `handwritten`, `hard`, `bhojpuri` and the
final_v7 tagger's `synth_dev`, `v5dev`, `genfix`, `mine`. C3 tagger, every switch at its default then (`RIME_SENSE=pair`).
Per pair and per source: `eval/experiments/frontend_speed/results/run1_summary.md` [fe-speed].

## Not measured yet

- Heard numbers in Part 2's submitted voice on validation, dev-R hold and hand-written, for either freeze (test is in "The
  shipped system (C8L), heard" and "The C3 freeze, heard").
- Heard numbers with the shipped reference voices (bench `TTS_VOICE=part2_frozen` without `P2C`), on any set.

## Superseded results

The mid-term numbers (11 Nov: tagger V2, the removed regex renderer, the 519-reply test split before the 28 Nov gold audit)
are in [archive/midterm/RESULTS.md](archive/midterm/RESULTS.md). They describe no current system; do not quote them for one.

## Ledger entries

| Key | `docs/LOGBOOK.md` heading |
|---|---|
| assembled | `2026-12-02 — release: the assembled pipeline ships (GEMINI_FULL_PIPELINE ported into the main code): records, smoke, clean test` |
| adapter | `2026-12-02 — release: the adapter tagger and L12 on MuRIL-large ship (main 95d6efab merged, a teammate's edits ported): records, parity, smoke, four sets` |
| c8l | `2026-12-02 — release: the shipped system (C8L) on four sets (text): baseline, lead-part control, C3, every switch` |
| c8l-heard | `2026-12-02 — release: the shipped system (C8L) heard in Part 2's submitted voice (clean test)` |
| frozen | `2026-12-02 — release: the frozen system on four sets (text): baseline, lead-part control and every switch, paired CIs` |
| frozen-heard | `2026-12-02 — release: the frozen system heard in Part 2's submitted voice (clean test): baseline, control, gold text` |
| tag-test | `2026-11-29 — final_v7 B_s4: test read once, wired in as the runtime default` |
| tag-pick | `2026-11-29 — final_v7: 6 runs done, A-vs-B pick -> B (B_s4)` |
| c3 | `2026-12-01 — tagger C3 ships (B_s4 warm-started on C2f + C3 cells) + planner shape repairs D19-D27` |
| r1 | `2026-11-30 — endterm: R1 on test, the codes finding and the RIME_CODES switch, Part 4 voice-guard fix` |
| codes-test | `2026-11-30 — endterm: codes arm on test by ear (job 222965); baseline cleaned on test by ear (job 222987)` |
| codes-devr | `2026-11-30 — endterm: dev-R hold by ear, final system and codes arm (jobs 222719, 222723): the codes decision set` |
| rules-en | `2026-11-30 — end-term: rules-only control with codes in English on test; ablations paused` |
| r3 | `2026-11-30 — endterm: codes arm (text, hand-written by ear, judge, Part 4), R3 test (ten arms), judge v2 on R1 test` |
| g3 | `2026-11-30 — end-term: gold rescore of the runs with audio, corrected (g3)` |
| judge-codes | `2026-11-30 — endterm: judge v2 on the codes arm, test (job 223041); Part 4 first pass on baseline cleaned, test (job 222998)` |
| p4-codes | `2026-11-30 — endterm: Part 4 (first pass) on the codes arm, test (job 223054)` |
| p4-bias | `2026-11-30 — endterm: Part 4 on R1 hand-written (script bias found, gold-text pass added), judge v2 on R1 hand-written and dev-R hold` |
| planner | `2026-11-29 — plan_spans: the P1 planner back in front of the span renderer (promoted)` |
| planner-trim | `2026-11-29 — plan_spans trim: D9 removed, D12 cut to race distances` |
| sense | `2026-12-01 — frontend: short-form meanings, MuRIL where the rules leave the form (short_sense_rerank), wired in` |
| sense-b | `2026-12-01 14:50 — frontend: short_sense_pair B wired in as the default (`RIME_SENSE=pair`)` |
| sense-l12 | `2026-12-01 22:20 — short_sense_pair: the twelve L6 adapters averaged (the wired LoRA system, L12)` |
| sense-l12-engine | `2026-12-01 23:20 — frontend: L12's parity read (235438, pass, 320 ms) and the stacked LoRA engine (235719, 35.6 ms per form)` |
| sanitizer | `2026-11-29 — the input sanitizer on by default (final system), D1` |
| merge | `2026-11-30 — endterm: fix/endterm-tagger-renderer merged (a1776c9e); text diff, gold rescore, headline rerun on the merged code` |
| voice | `2026-11-30 — evals speak through Part 2's final system (TTS_VOICE=part2); every eval job stopped` |
| fe-speed | `2026-12-02 00:30 — frontend_speed: before vs after the deepening (25,821 replies), A/A floor, batch and exactness checks` |
| name-reader | `2026-12-02 12:20 — name reader shipped as the default (RIME_NAMES=reader): validation table vs reader, probes` |
| name-gemma | `2026-12-02 13:55 — name path round 10 on the full Gemma fill (g2): passed again, the bigger tables ship` (first run: `2026-12-02 13:10 — name path round 10: the Gemma fill in the lexicon's gaps, adopted (criterion passed)`) |
| name-proper | `2026-12-02 14:40 — name tables: proper nouns only (common English words out), an audit of the Gemma fill; RIME_XLIT=head vs rerank on validation` |
| xlit-head | `2026-12-02 14:40 — name tables: proper nouns only (common English words out), an audit of the Gemma fill; RIME_XLIT=head vs rerank on validation` |
