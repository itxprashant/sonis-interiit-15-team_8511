# 21 -- Smooth join of the long-text chunks: v1, v2, v3, v4 (final), v5

**In the final pipeline: yes, smooth join v4** (final module: the chunk-joining step of the inference package,
`src/inference/`, from `code/join.py` + `code/postjoin.py` with the v4 switches: speech = Whisper-large-v3 words UNION
Silero VAD 5.1.2, 60 ms / 100 ms margins, non-speech inside a chunk > 0.30 s shortened to 0.30 s, room tone so the heard
gap = the bridge pause). v1, v2, v3 and v5 were rejected.

## Why
Each chunk of a long text is a separate OmniVoice call (folder 20). Every call ends in a short stretch of exact digital
zeros and the bridge inserted its pause as exact zeros too, while speech sits on a quiet background: at every join the
background dropped out (heard as a break), the heard gap was longer than the pause, and loudness jumped more at bridge
joins than at the model's own pauses.

## What was tried (2026-11-30; post-processing only, words never regenerated)
| version | how the chunk is trimmed to speech | outcome |
|---|---|---|
| v1 | amplitude: -50 dB edge threshold, 60 ms kept before / 80 ms after; 10 ms fades; room tone in the pause | no speech cut, but non-speech after a chunk's last word was kept, so the heard gap stayed well above the target |
| v2 | cut at Whisper-large-v3 word timestamps (60 / 100 ms kept, -40 dB energy guard) | cut speech-loud audio in ~20-35 % of chunks: Whisper's last-word end is sometimes early. Rejected |
| v3 | v2 + speech guard: kept span widened to every frame louder than -30 dB re the chunk's speech level | no speech cut and heard gaps at the target pauses |
| **v4** | speech = Whisper words UNION Silero VAD; inner non-speech > 0.30 s shortened to 0.30 s | chosen by the team after listening ("v4 sounded better than v5"); loose Whisper word times can keep some breath / noise stretches |
| v5 | Silero VAD alone decides speech (Whisper only rescues words the VAD missed) | gaps came back when listened to; rejected |

A team member's earlier local prototype (`code/reassemble.py`): trim + room tone + smoothed level (V4 there) removed
every background dropout at the breaks (82.8 % of breaks -> 0 %) and held the gaps at target. It informed the cluster
version.

The chunk alignment that runs before the join (loudness + spectrum, pitch rejected) is folder 22.

## Files
`code/join.py` (join_chunks, trim_speech, room tone), `code/postjoin.py` (applies the join to finished clips; v4 =
`POSTJOIN_V4=1 JOIN_SPEECH=union`), `code/join_folder.py`, `code/bridge_join.py` (variant pilot + measures),
`code/measure_joins.py`, `code/measure_loudness_jumps.py`, `code/reassemble.py` (a team member's analyses).
