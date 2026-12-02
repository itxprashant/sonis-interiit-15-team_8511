# 29 -- Prompt text = a transcript of exactly the prompt audio (kept)

**In the final pipeline: yes** -- step 4 (`../../src/inference/prompt.py`, `pipeline.py`; commit "Part 2: prompt text is
a transcript of exactly the prompt audio"). Listening set regenerated and approved before the change was kept.

## Why
OmniVoice continues its prompt: it needs the text spoken in the prompt audio, and it estimates the output length from
the prompt's audio length / text length. Before the fix, the text of every CUT prompt part (every v4b enrollment is
10-25 s, so always; and the converted-donor part when > 7.5 s) was whisper-large-v3's words of that part, not the
enrollment transcript (indic-transcribe-flex for hi / ta) and not the donor's bank transcript. On one Tamil enrollee's
converted donor, Whisper looped ("... இப்போது நீங்கள் இப்போது நீங்கள் ...", 65 words, 60.8 characters per second in 7.5 s;
the voice-gain baseline's conversion of the same donor gave 9.4 chars/s; the voice-gain numbers in this paragraph are
from the run before this fix, made with the earlier voice-gain adapter, which was replaced on 2026-12-02). OmniVoice then under-estimated the output
length: the 10 ta>ta items of that enrollee came out 0.38x as long and garbled (Whisper CER 0.73 vs 0.09 for the
voice-gain baseline), 96 % of the v4b Tamil CER gap. Whisper also wrote Latin words and digits inside Tamil prompt text
("எங்க familyல நாங்க 5 பேரு").

## What changed
- Enrollment part: Whisper word timestamps only place the cut; the cut audio is transcribed again with the enrollment
  ASR (indic-transcribe-flex hi / ta, Whisper en). If no word ends within 7.5 s, the cut is at the quietest 20 ms frame
  of 3.75-7.5 s (no half-heard word kept on its start time).
- Donor part: whole converted clips with their bank transcripts while <= 7.5 s; a clip is never cut or transcribed; if
  not even the first clip fits, there is no donor part (12 of the 48 v4b voices; 5 of the 24 listening voices).
- Guard: a part outside 4-22/24/26 characters per second (en / hi, bho / ta) is not used. Provisional, wide bounds;
  none fired on the v4b or listening voices (listening voices' parts: 5.5-18 chars/s).
- Every prompt's text and decisions are written next to it (`prompts/<vid>.txt`, `.json`).
- A failing enrollment / voice / item (e.g. an almost silent enrollment) is skipped with a SKIPPED line instead of
  stopping the batch; the run then exits non-zero.

## Result (v4b, 720 items; final after the fix vs the same weights before it, paired, PS Appendix A CI)
| measure | change |
|---|---|
| Tamil Whisper CER | 0.200 -> 0.147, -0.053 [-0.090, -0.019] |
| Tamil main-ASR CER | 0.108 -> 0.058, -0.050 [-0.083, -0.023] |
| Tamil ECAPA | +0.023 [+0.009, +0.037] |
| English Whisper CER | -0.008 [-0.017, -0.000] |
| English ECAPA | -0.009 [-0.017, -0.001] (worse) |
| Bhojpuri main-ASR CER | -0.003 [-0.006, -0.000] |
| English Whisper CER / main-ASR CER | -0.008 [-0.017, -0.000] / -0.008 [-0.017, -0.001] |
| everything else (Hindi; Bhojpuri Whisper CER, WavLM-SV, ECAPA; UTMOSv2) | n.s. |

Against the frozen zero-shot baseline after the fix: Whisper CER better in Hindi (0.093 vs 0.117), English (0.004 vs
0.011) and Bhojpuri (0.199 vs 0.224), level in Tamil (0.147 vs 0.152). Tables: the `v4b_submitted` report.

## Limits
The guard bounds are set wide by hand, not fitted. Voices whose donor has only one clip longer than 7.5 s now get no
donor part (target-language donor speech is lost for them); listening kept the change.
