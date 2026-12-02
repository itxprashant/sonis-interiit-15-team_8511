"""Track P label pipeline on synthetic inputs: transcripts with tags, tone bursts with known silences, fake emissions.

The torch tests build tiny random models (no checkpoint): they check shapes and the plumbing of both aligners, not
their accuracy. They are skipped where torch / transformers are not installed.

    VIRTUAL_ENV=$PWD/.venv-omnivoice uv run --active --no-project --with pytest --with pyarrow python -m pytest eval/experiments/prosody_goal/test_p_align.py
"""
import io
import json

import numpy as np
import pytest

pytest.importorskip("soundfile")               # the study's pitch tracker module imports it

import itertools

from eval.experiments.prosody_goal import p_align as P
from eval.experiments.prosody_goal import p_manifest as M
from eval.experiments.prosody_goal import p_text as T

RATE = 16000
SPANS = [(0.20, 0.50), (0.50, 0.80), (0.84, 1.10), (1.22, 1.50), (1.80, 2.10), (2.80, 3.10)]     # silences: 0, 40, 120, 300, 700 ms
WORDS = ["ab", "cd", "ef", "gh", "ij", "kl"]
SECONDS = 3.3
VOCAB = {"<pad>": 0, "|": 1, **{c: i + 2 for i, c in enumerate("abcdefghijkl")}}


def bursts(spans=SPANS, seconds=SECONDS, rate=RATE, noise=0.0, hz=150.0):
    t = np.arange(int(seconds * rate)) / rate
    wave = np.zeros_like(t)
    for a, b in spans:
        m = (t >= a) & (t < b)
        wave[m] = 0.3 * np.sin(2 * np.pi * hz * t[m])
    if noise:
        wave += noise * np.random.default_rng(4).standard_normal(t.size)
    return wave.astype(np.float32)


def ctc_emissions(spans=SPANS, words=WORDS, seconds=SECONDS):
    """Log-probabilities a perfect CTC recogniser would give: each letter over its share of the word, blank elsewhere."""
    frames = int(round(seconds / 0.02))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    prob = np.full((frames, len(VOCAB)), 0.01)
    prob[:, 0] = 0.9
    for (a, b), word in zip(spans, words):
        first, last = int(round(a / 0.02)), int(round(b / 0.02))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
        for t in range(first, last):
            k = min(len(word) - 1, (t - first) * len(word) // (last - first))
            prob[t, 0], prob[t, VOCAB[word[k]]] = 0.01, 0.9
    return np.log(prob / prob.sum(axis=1, keepdims=True)).astype(np.float32)


def attention_like(spans=SPANS, seconds=SECONDS, starts=None):
    """Scores of an attention aligner, one token per word plus the end token: a word holds the frames from its start
    to the next word's start, so words touch and every pause sits inside a word."""
    frames = int(round(seconds / 0.02))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    starts = [a for a, _ in spans] if starts is None else starts
    edges = [0.0] + starts[1:] + [spans[-1][1] + 0.1, seconds]
    scores = np.zeros((frames, len(spans) + 1), dtype=np.float32)
    for k in range(len(spans) + 1):
        scores[int(round(edges[k] / 0.02)):int(round(edges[k + 1] / 0.02)), k] = 1.0  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    return scores, list(range(len(spans))) + [-1]


def job_of(text="ab cd ef gh, ij. kl", corpus="rasa", starts=None, noise=0.0):
    wave = bursts(noise=noise)
    sil = P.A.silences(wave, RATE)
    scores, word_of = attention_like(starts=starts)
    audio = dict(seconds=SECONDS, rate=RATE, silences=[list(s) for s in sil], **P.signal_features(wave, RATE, sil), **P.pitch_features(wave))
    meta = {"id": "u1", "corpus": corpus, "lang": "hi", "speaker": "rasa:hi:F", "split": "train", "text": text, "style": "CONV"}
    return {"meta": meta, "parsed": T.parse(corpus, "hi", text), "audio": audio, "logp_native": ctc_emissions(), "logp_en": ctc_emissions(),
                "b": {"scores": scores, "word_of": word_of, "token_logp": [-0.1] * len(WORDS)}}


# --------------------------------------------------------------------------------------------------------------- text
def test_vaani_tags_braces_and_spelled_letters():
    p = T.parse("vaani", "hi", "<noise> यह फोटो {photo} है <pause> ब्लू कलर {blue colour} [breathing] एल_इ_डी मॉनिटर {L_E_D Monitor} है एक दो तीन। उसेक -- </noise>")
    assert p["words"] == ["यह", "फोटो", "है", "ब्लू", "कलर", "एल", "इ", "डी", "मॉनिटर", "है", "एक", "दो", "तीन", "उसेक"]
    assert p["langs"][:10] == ["hi", "en", "hi", "en", "en", "en", "en", "en", "en", "hi"]
    assert p["pause_tag"].index(True) == 2 and sum(p["pause_tag"]) == 1                 # the pause is after "है"
    assert p["events"][4] == ["breathing"] and p["marks"][12] == "stop"
    assert p["protected"][5:8] == ["letter"] * 3 and p["protected"][10:13] == ["number"] * 3
    assert [T.in_group(p, i) for i in (4, 5, 6, 7, 9, 10, 11)] == [False, True, True, False, False, True, True]
    assert T.switch_at(p, 0) == (True, "brace") and T.switch_at(p, 3) == (False, "brace") and T.switch_at(p, 10) == (False, "none")
    assert p["flags"]["noise_tags"] == ["noise"] and p["flags"]["false_starts"] == 1 and p["flags"]["pause_tags"] == 1


def test_a_tamil_gloss_that_is_a_translation_is_not_a_switch():
    p = T.parse("vaani", "ta", "[unintelligible] இது பிலீலைட்{flight}நின்னுற இடம்{place} எல்லா{all} கேட்{gate}")
    assert p["words"] == ["இது", "பிலீலைட்", "நின்னுற", "இடம்", "எல்லா", "கேட்"]
    assert p["langs"] == ["ta", "en", "ta", "ta", "ta", "en"]                             # place and all are translations
    assert p["lead_events"] == ["unintelligible"] and p["flags"]["unintelligible"] == 1
    assert T.brace_match("फोटो", "photo") == 1.0 and T.brace_match("காலு", "stone") == 0.0 and T.brace_match("எல்லா", "all") == 0.0


def test_mucs_script_change_is_the_switch_and_repeats_and_fillers_are_counted():
    p = T.parse("mucs", "hi", "इस tutorial में हम impress window के भागों के बारे में सीखेंगे")
    assert p["langs"][:6] == ["hi", "en", "hi", "hi", "en", "en"]
    assert [T.switch_at(p, i) for i in range(5)] == [(True, "script"), (True, "script"), (False, "none"), (True, "script"), (False, "none")]
    assert T.parse("mucs", "hi", "वर्जन 334 का")["protected"] == [None, "digits", None]
    q = T.parse("vaani", "hi", "यहाँ पर कुछ यहाँ पर कुछ उम् बिल्डिंगे है")
    assert q["flags"]["repetitions"] >= 1 and q["flags"]["fillers"] == 1


def test_mark_classes_of_punctuated_read_text():
    p = T.parse("rasa", "hi", "मैं आइसक्रीम ,फ़ूड चाहता हूँ , क्या आप \"दिखा\" सकते हैं? हाँ - बिल्कुल।")
    got = dict(zip(p["words"], zip(p["marks"], p["strength"])))
    assert got["आइसक्रीम"] == ("comma", "minor") and got["हूँ"] == ("comma", "minor") and got["हैं"] == ("other", "major")
    assert got["हाँ"] == ("other", "minor") and got["बिल्कुल"] == ("stop", "major") and got["मैं"] == ("none", "none")
    assert T.mark_class("\",") == "comma" and T.mark_class("?") == "other" and T.mark_class("।") == "stop" and T.mark_class("") == "none"


# ------------------------------------------------------------------------------------------------------------ measures
def test_pause_bins_have_the_five_levels():
    assert [P.pause_bin(g) for g in (0.0, 0.02, 0.03, 0.05, 0.051, 0.18, 0.181, 0.4, 0.401, 2.0)] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_touching_words_are_cut_back_to_their_speech():
    sil = [(0.0, 0.2), (0.8, 0.84), (1.1, 1.22), (1.5, 1.8)]
    got = P.trim_to_speech([[0.0, 0.84], [0.84, 1.22], [1.22, 1.8], None], sil)
    assert got == [[0.2, 0.8], [0.84, 1.1], [1.22, 1.5], None]
    assert P.trim_to_speech([[0.3, 0.7]], [(0.4, 0.5)]) == [[0.3, 0.7]]                    # a closure inside a word stays


def test_the_detector_finds_the_synthetic_silences_and_the_signal_features_follow():
    wave = bursts()
    sil = P.A.silences(wave, RATE)
    inner = [round(b - a, 3) for a, b in sil if a > 0 and b < SECONDS - 1e-6]
    assert inner == [0.04, 0.12, 0.3, 0.7]
    clean = P.signal_features(wave, RATE, sil)
    assert clean["detector_ok"] and clean["snr_db"] > 60
    noisy = bursts(noise=0.03)                                                           # room about 17 dB under the speech
    hum = P.signal_features(noisy, RATE, P.A.silences(noisy, RATE))
    assert not hum["detector_ok"] and hum["snr_db"] is None and P.A.silences(noisy, RATE) == []


def test_pitch_span_separates_a_flat_tone_from_a_moving_one():
    t = np.arange(2 * RATE) / RATE
    flat = 0.3 * np.sin(2 * np.pi * 150 * t)
    sweep = 0.3 * np.sin(2 * np.pi * (100 * t + 25 * t ** 2))                            # 100 -> 200 Hz
    assert P.pitch_features(flat)["pitch_span_st"] < 0.5
    assert 8 < P.pitch_features(sweep)["pitch_span_st"] < 13
    assert P.pitch_features(np.zeros(RATE, dtype=np.float32))["pitch_span_st"] is None


def test_greedy_reading_and_character_error():
    assert P.ctc_greedy(ctc_emissions(), VOCAB) == "abcdefghijkl"
    assert P.cer("abcd", "abcd") == 0.0 and P.cer("abcd", "abxd") == 0.25 and P.cer("abcd", "") == 1.0 and P.cer("", "x") is None


def test_attention_scores_and_the_monotonic_path():
    rng = np.random.default_rng(4)
    scores, word_of = attention_like()
    attn = np.stack([np.concatenate([np.zeros((3, scores.shape[0])), scores.T]) + 0.05 * rng.random((3 + scores.shape[1], scores.shape[0]))
                     for _ in range(4)])                                                 # 4 heads, 3 prompt rows, then the tokens
    got = P.attention_scores(attn, first_row=3)
    assert got.shape == scores.shape
    times = P.align_attention(got, word_of, len(WORDS))
    assert [abs(t[0] - a) <= 0.04 for t, (a, _) in zip(times[1:], SPANS[1:])] == [True] * 5
    assert all(abs(x[1] - y[0]) < 1e-9 for x, y in itertools.pairwise(times))                # attention words touch
    with pytest.raises(ValueError):
        P.align_attention(got[:3], word_of, len(WORDS))


# ---------------------------------------------------------------------------------------------------------------- rows
def test_both_aligners_agree_on_every_bin_of_a_clean_clip():
    row, rows = P.finish(job_of(), VOCAB, VOCAB)
    assert not row.get("error") and row["error_b"] is None
    assert [r["bin_a"] for r in rows] == [0, 1, 2, 3, 4] == [r["bin_b"] for r in rows] == [r["label"] for r in rows]
    assert [r["gap"] for r in rows] == [0.0, 0.04, 0.12, 0.3, 0.7]
    assert [r["index"] for r in rows] == [0, 1, 2, 3, 4] and {r["utt"] for r in rows} == {"u1"} and rows[0]["n_boundaries"] == 5
    assert [r["mark"] for r in rows] == ["none", "none", "none", "comma", "stop"] and [r["strength"] for r in rows][3:] == ["minor", "major"]
    assert [r["words_since"] for r in rows] == [1, 2, 3, 4, 1] and rows[0]["syllables_since"] == 1
    assert rows[0]["pair"] == "hi-en" and rows[0]["split"] == "train" and all(r["detector_ok"] and r["sure"] for r in rows)
    assert row["agree_share"] == 1.0 and row["labels"] == 5 and row["mms_cer"] == 0.0 and row["pauses_a"] == 2
    assert row["n_words"] == 6 and 3.0 < row["articulation_rate"] < 3.3 and row["onset_diff_median"] <= 0.02 and "wave" not in row
    json.dumps([row, rows], ensure_ascii=False)                                          # every value is plain JSON


def test_a_pause_the_second_aligner_puts_elsewhere_gives_no_label():
    starts = [a for a, _ in SPANS]
    starts[5] = 3.15                                                                     # B puts the last boundary 0.35 s past the long pause (beyond attribution reach)
    row, rows = P.finish(job_of(starts=starts), VOCAB, VOCAB)
    assert [r["bin_a"] for r in rows] == [0, 1, 2, 3, 4]
    assert rows[4]["bin_b"] != 4 and not rows[4]["agree"] and rows[4]["label"] is None and rows[4]["gap"] is None
    assert [r["label"] for r in rows[:3]] == [0, 1, 2] and rows[4]["gap_a"] == 0.7      # both gaps stay on the row
    assert row["agree_share"] < 1.0 and row["labels"] == row["agreed"]


def test_switch_group_and_pause_tag_reach_the_rows_and_a_loud_room_is_flagged():
    text = "ab {ab} cd <pause> ef एक दो kl"                                              # six words; the pause tag is after "cd"
    job = job_of(text=text, corpus="vaani")
    job["parsed"]["words"][3:5] = ["gh", "ij"]                                           # keep the fake vocabulary, keep the number flags
    row, rows = P.finish(job, VOCAB, VOCAB)
    assert [r["pause_tag"] for r in rows] == [False, True, False, False, False]
    assert rows[3]["in_group"] and rows[3]["left_protected"] == "number" and not rows[2]["in_group"]
    assert rows[0]["switch_evidence"] == "brace" and rows[0]["left_match"] is not None
    row, rows = P.finish(job_of(noise=0.03), VOCAB, VOCAB)
    assert not row["detector_ok"] and all(not r["detector_ok"] for r in rows) and all(r["bin_a"] == 0 for r in rows)


def test_a_word_no_vocabulary_can_spell_drops_the_utterance_not_the_shard():
    job = job_of()
    job["parsed"]["words"][2] = "ईई"
    row, rows = P.finish(job, VOCAB, VOCAB)
    assert rows == [] and "aligner A" in row["error"]
    job = job_of()
    job["b"] = {"error": "aligner B: 500 text tokens for 6 words"}
    row, rows = P.finish(job, VOCAB, VOCAB)
    assert len(rows) == 5 and all(r["label"] is None and r["bin_b"] is None and r["bin_a"] is not None for r in rows) and row["error_b"]


def test_batches_keep_the_padded_size_under_the_budget():
    got = P.batches([10, 3, 8, 2, 9], budget=20)
    assert sorted(i for b in got for i in b) == [0, 1, 2, 3, 4] and got[0] == [0, 4]
    assert all(max([10, 3, 8, 2, 9][i] for i in b) * len(b) <= 20 for b in got)


# ------------------------------------------------------------------------------------------------------------ manifest
def wav_bytes(seconds=3.0):
    sf = pytest.importorskip("soundfile")
    buf = io.BytesIO()
    sf.write(buf, bursts(seconds=SECONDS)[:int(seconds * RATE)], RATE, format="WAV")
    return buf.getvalue()


def fake_data(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    sf = pytest.importorskip("soundfile")
    audio = {"bytes": wav_bytes(), "path": "x.wav"}
    sentence = "ab cd ef gh, ij. kl"

    def write(folder, rows):
        (tmp_path / "data" / folder).mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data" / folder / "train-00000-of-00001.parquet", row_group_size=7)

    write("rasa/Hindi", [{"filename": f"HIN_{g[0]}_{i}", "text": sentence, "language": "Hindi", "gender": g, "style": "CONV", "duration": "3.000", "audio": audio}
                         for g in ("Female", "Male") for i in range(6)])
    write("indictts_hindi/data", [{"audio": audio, "text": "कखग कखग कखग कखग कखग कखग कखग कखग", "gender": g} for g in (0, 1) for _ in range(4)])
    write("indicvoices_r/Hindi", [{"text": sentence, "verbatim": sentence, "speaker_id": f"S{s:03d}", "scenario": "Read" if s % 3 else "Extempore",
                                       "gender": "Female" if s % 2 else "Male", "audio": audio, "snr": 45.0, "cer": "tensor(0.01)", "duration": 6.0}
                                  for s in range(30) for _ in range(5)])
    write("indicvoices/hindi", [{"audio_filepath": audio, "text": sentence, "verbatim": sentence, "unsanitized_verbatim": sentence + " [inhaling]",
                                     "duration": 3.0, "speaker_id": f"S{s:03d}", "scenario": "Extempore", "gender": "Male"} for s in range(40) for _ in range(3)])
    write("vaani/audio/Hindi", [dict(audio=audio, language="Hindi", duration=3.0, speakerID="NA" if s % 4 == 0 else f"GONO_{s}", gender="Female",
                                     state="Goa", district=f"D{s % 4}", pincode=str(400000 + s % 3), **{"stay(years)": "x"},
                                     transcript="" if k == 0 else "<noise> ab cd {cd} ef <pause> gh ij kl </noise>") for s in range(24) for k in range(3)])
    for part, speakers in (("train", ["100", "200", "300", "777"]), ("test", ["777", "888"])):
        tr = tmp_path / "mucs" / part / "transcripts"
        tr.mkdir(parents=True)
        text, seg, u2s = [], [], []
        for s in speakers:
            sf.write(tmp_path / "mucs" / part / f"rec{s}.wav", np.tile(bursts(), 3), RATE)
            for k in range(3):
                utt = f"{s}_rec{s}_{k:04d}"
                text.append(f"{utt} इस tutorial में हम impress window सीखेंगे")
                seg.append(f"{utt} rec{s} {k * 3.3:.1f} {k * 3.3 + 3.3:.1f}")
                u2s.append(f"{utt} {s}")
        for name, lines in (("text", text), ("segments", seg), ("utt2spk", u2s)):
            (tr / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def build(root, out, sets="rasa_hi,indictts_hi,indicvoices_r_hi,indicvoices_hi,vaani_hi,mucs_hi", pin=None):
    saved = dict(M.PINNED)
    try:
        M.build(type("A", (), {"data": root / "data", "mucs": root / "mucs", "out": out, "scale": 1.0, "sets": sets, "pin": pin})())
    finally:
        M.PINNED.clear()
        M.PINNED.update(saved)
    rows = [r for f in sorted(out.glob("*/shard_*.jsonl")) for r in P.load_jsonl(f)]
    return rows, json.loads((out / "reserved_speakers.json").read_text()), json.loads((out / "summary.json").read_text())


def test_the_manifest_keeps_speakers_apart_and_the_reserved_out(tmp_path):
    root = fake_data(tmp_path)
    rows, reserved, summary = build(root, tmp_path / "m1")
    again, reserved2, _ = build(root, tmp_path / "m2")
    assert [(r["id"], r["split"]) for r in rows] == [(r["id"], r["split"]) for r in again] and reserved == reserved2      # deterministic
    split_of = {}
    for r in rows:
        assert split_of.setdefault(r["speaker"], r["split"]) == r["split"]                # one split per speaker
    pools = reserved["pools"]["hi"]
    assert [len(pools[k]) for k in ("router", "bench", "pack")] == [6, 6 + 2, 4]          # bench: 6 read speakers + the MUCS test speakers
    names = [s["speaker"] for k in pools for s in pools[k]]
    assert len(names) == len(set(names)) and set(names) == set(reserved["all"])           # the pools are disjoint
    assert all(s["scenario"] == "read" and s["read_seconds"] >= 20 for s in pools["router"])
    assert sum(s["gender"] == "F" for s in pools["router"]) == 3
    assert not set(names) & set(split_of)                                                 # no reserved speaker in train / dev / test
    assert {"mucs:777", "mucs:888"} <= set(names) and {s for s in split_of if s.startswith("mucs:")} == {"mucs:100", "mucs:200", "mucs:300"}
    assert any(s.startswith("iv:") for s in names) and summary["sets"]["indicvoices_hi"]["dropped"]["reserved speaker"] > 0
    assert split_of["rasa:hi:F"] == "train" and split_of["rasa:hi:M"] == "test" and split_of["indictts:hi:F"] == "dev" and split_of["indictts:hi:M"] == "train"
    hashed = [s for name, s in split_of.items() if name.split(":")[0] in ("iv", "vaani", "mucs")]
    assert {"train", "test"} <= set(hashed) and hashed.count("train") > len(hashed) / 2
    assert [M.split_of(f"iv:S{i}") for i in range(2000)].count("train") in range(1540, 1660)                 # 80 / 10 / 10 by hash
    vaani = [r for r in rows if r["corpus"] == "vaani"]
    assert len(vaani) == 48 and len({r["speaker"] for r in vaani if ":NA:" in r["speaker"]}) == 3      # no id: grouped by place and gender
    assert all(r["src"]["kind"] == "wav" and r["lang"] == "hi" for r in rows if r["corpus"] == "mucs")
    rows, reserved, _ = build(root, tmp_path / "m3", pin=["rasa:hi:M=router"])
    assert "rasa:hi:M" in reserved["all"] and not any(r["speaker"] == "rasa:hi:M" for r in rows)


def test_a_shard_is_read_measured_and_grouped_by_source(tmp_path):
    root = fake_data(tmp_path)
    rows, _, _ = build(root, tmp_path / "m", sets="rasa_hi,mucs_hi")
    groups = P.source_groups(rows, size=4)
    assert all(len({(r["src"]["file"], r["src"].get("row_group", 0)) for r in g}) == 1 and len(g) <= 4 for g in groups)
    got = [x for g in groups for x in P.prepare(g)]
    assert len(got) == len(rows) and not any(x.get("error") for x in got)
    one = next(x for x in got if x["id"].startswith("rasa_hi/HIN_"))
    assert one["wave"].dtype == np.float32 and abs(one["seconds"] - 3.0) < 1e-6 and one["detector_ok"] and one["pitch_span_st"] is not None
    assert P.prepare([{"id": "bad", "src": {"kind": "wav", "file": str(tmp_path / "none.wav"), "start": 0.0, "end": 1.0}}])[0]["error"].startswith("audio")


# ------------------------------------------------------------------------------------------------- models (tiny, random)
def tiny_models():
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    torch.manual_seed(4)
    w2v = tr.Wav2Vec2ForCTC(tr.Wav2Vec2Config(vocab_size=len(VOCAB), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                                              conv_dim=(32, 32, 32, 32, 32, 32, 32), feat_extract_norm="layer", num_feat_extract_layers=7,
                                              mask_time_prob=0.0, pad_token_id=0)).eval()

    class FixedAdapter(P.MMS):
        def use(self, adapter):
            self.adapter = adapter
    mms = FixedAdapter(w2v, tr.Wav2Vec2FeatureExtractor(return_attention_mask=True), {"hin": VOCAB, "tam": VOCAB, "eng": VOCAB}, "cpu", "hin")
    wh = tr.WhisperForConditionalGeneration(tr.WhisperConfig(vocab_size=64, num_mel_bins=80, d_model=32, encoder_layers=2, decoder_layers=2,
                                                             encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
                                                             decoder_ffn_dim=64, max_source_positions=1500, max_target_positions=448,
                                                             pad_token_id=1, bos_token_id=1, eos_token_id=1, decoder_start_token_id=2,
                                                             attn_implementation="eager")).eval()
    whisper = P.Whisper(wh, tr.WhisperFeatureExtractor(feature_size=80), lambda s: [10 + (ord(c) % 40) for c in s.strip()], lambda lang: [2, 3, 4, 5],
                        1, [(0, 0), (1, 1)], "cpu")
    return mms, whisper


def test_the_two_models_give_emissions_and_scores_of_the_right_shape():
    mms, whisper = tiny_models()
    waves = [bursts(), bursts()[:RATE]]
    logp = mms.emissions(waves, batch_seconds=10.0)
    assert [x.shape for x in logp] == [(164, len(VOCAB)), (49, len(VOCAB))] and np.allclose(np.exp(logp[1]).sum(axis=1), 1.0, atol=1e-4)
    got = whisper.run([(waves[0], WORDS, "hi"), (waves[1], ["ab"], "hi"), (waves[1], ["x" * 500], "hi")], batch=2)
    assert got[0]["scores"].shape == (165, 13) and got[0]["word_of"] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, -1] and len(got[0]["token_logp"]) == 12
    assert got[1]["scores"].shape == (50, 3) and "aligner B" in got[2]["error"]
    times = P.align_attention(got[0]["scores"], got[0]["word_of"], len(WORDS))
    assert all(t is not None for t in times) and times[0][0] == 0.0 and abs(times[-1][1] - 3.3) < 0.2


def test_the_gpu_attention_recipe_gives_the_numpy_numbers():
    torch = pytest.importorskip("torch")
    attn = np.random.default_rng(4).random((4, 9, 61))
    assert np.allclose(P.attention_scores_torch(torch.from_numpy(attn), 3).numpy(), P.attention_scores(attn, 3), atol=1e-5)
    short = attn[:, :, :3]
    assert np.allclose(P.attention_scores_torch(torch.from_numpy(short), 3).numpy(), P.attention_scores(short, 3), atol=1e-5)


def test_a_shard_runs_end_to_end_and_is_skipped_when_done(tmp_path):
    mms, whisper = tiny_models()
    root = fake_data(tmp_path)
    build(root, tmp_path / "m", sets="rasa_hi,mucs_hi")
    todo = P.shards_of(tmp_path / "m")
    assert [name for name, _ in todo] == ["mucs_hi", "rasa_hi"]
    done = P.run_shard(todo[1][1], tmp_path / "out" / "rasa_hi", mms, whisper, None, limit=5)
    assert done["utterances"] == 5 and done["aligned"] == 5 and done["boundaries"] == 25 and done["realtime_factor"] > 0
    out = tmp_path / "out" / "rasa_hi"
    assert sorted(p.name for p in out.iterdir()) == ["shard_0000.boundaries.jsonl", "shard_0000.done.json", "shard_0000.utterances.jsonl"]
    rows = P.load_jsonl(out / "shard_0000.boundaries.jsonl")
    assert {(r["utt"], r["index"]) for r in rows} == {(u["id"], i) for u in P.load_jsonl(out / "shard_0000.utterances.jsonl") for i in range(5)}
    assert all(r["bin_a"] in range(5) and r["bin_b"] in range(5) and (r["label"] is None or r["label"] == r["bin_a"]) for r in rows)
    mixed = P.run_shard(todo[0][1], tmp_path / "out" / "mucs_hi", mms, whisper, None)
    assert mixed["errors"] == mixed["utterances"]                # the fake vocabulary has no Devanagari: every utterance is an error row, the shard is done
    import concurrent.futures
    import multiprocessing
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"hin": VOCAB, "eng": VOCAB}))
    with concurrent.futures.ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"), initializer=P._init_pool,
                                                initargs=(str(vocab),)) as pool:                 # the job's own worker pool
        pooled = P.run_shard(todo[1][1], tmp_path / "pooled" / "rasa_hi", mms, whisper, pool, limit=5)
    assert {k: pooled[k] for k in ("boundaries", "agreed", "labels", "bins_a")} == {k: done[k] for k in ("boundaries", "agreed", "labels", "bins_a")}
    assert (tmp_path / "pooled" / "rasa_hi" / "shard_0000.boundaries.jsonl").read_text() == (out / "shard_0000.boundaries.jsonl").read_text()
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()) as said:
        P.summary(type("A", (), {"out": tmp_path / "out"})())
    assert json.loads(said.getvalue())["sets"]["rasa_hi"]["boundaries"] == 25


def test_attributed_gaps_put_a_silence_at_the_nearest_boundary_even_when_edges_run_early():
    from eval.experiments.prosody_goal import p_align as P
    times = [[0.0, 0.46], [0.46, 0.80], [0.80, 1.14], [1.14, 1.44]]   # attention edges, 0.13 s early
    sil = [(0.0, 0.2), (0.59, 0.645), (0.875, 0.965), (1.5, 1.6)]     # lead silence and one past the end are ignored
    assert P.attributed_gaps(times, sil) == [0.055, 0.09, 0.0]
    assert P.attributed_gaps(times, [(0.59, 0.645)], max_dist=0.05) == [0.0, 0.0, 0.0]


# ------------------------------------------------------------------------------------- critic fixes (ids, pools, splits, groups)
def test_ids_are_set_qualified_everywhere(tmp_path):
    root = fake_data(tmp_path)
    rows, _, _ = build(root, tmp_path / "m")
    assert all(r["id"].startswith(r["corpus"] + "_") or "/" in r["id"] for r in rows)
    assert all(r["id"].split("/")[0] in {f"{c}_hi" for c in ("rasa", "indictts", "indicvoices_r", "indicvoices", "vaani", "mucs")} for r in rows)
    assert len({r["id"] for r in rows}) == len(rows) and M.qualified("rasa_hi", "rasa_hi/x") == "rasa_hi/x" and M.qualified("a", "x:1:2") == "a/x:1:2"
    assert any(r["id"].startswith("indictts_hi/") and r["id"].count(":") == 2 for r in rows)                # <set>/<stem>:<rg>:<row>


def test_reserved_pools_come_from_indicvoices_r_whatever_sets_says(tmp_path):
    root = fake_data(tmp_path)
    _, reserved, _ = build(root, tmp_path / "m", sets="rasa_hi")
    assert [len(reserved["pools"]["hi"][k]) for k in ("router", "bench", "pack")] == [6, 6, 4]
    import shutil
    shutil.rmtree(root / "data" / "indicvoices_r")
    with pytest.raises(SystemExit, match="reserved pools"):
        build(root, tmp_path / "m2", sets="rasa_hi")


def test_vaani_splits_by_district_and_mucs_is_flagged_unverifiable(tmp_path):
    root = fake_data(tmp_path)
    rows, _, _ = build(root, tmp_path / "m")
    vaani = [r for r in rows if r["corpus"] == "vaani"]
    by_district = {}
    for r in vaani:
        by_district.setdefault(r["group"], set()).add(r["split"])
    assert set(by_district) == {f"vaani:Goa:D{k}" for k in range(4)} and all(len(v) == 1 for v in by_district.values())     # one split per district
    assert all(M.split_of(r["group"]) == r["split"] for r in vaani)
    assert all(r["speaker_unverifiable"] for r in rows if r["corpus"] == "mucs") and not any(r.get("speaker_unverifiable") for r in vaani)


def test_a_row_group_is_read_once_per_shard(tmp_path, monkeypatch):
    import pyarrow.parquet as pq
    root = fake_data(tmp_path)
    rows, _, _ = build(root, tmp_path / "m", sets="rasa_hi")
    calls = []
    real = pq.ParquetFile.read_row_group
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", lambda self, rg, *a, **k: (calls.append((self.metadata.num_rows, rg)), real(self, rg, *a, **k))[1])
    groups = P.source_groups(rows)
    assert len(groups) == len({(r["src"]["file"], r["src"]["row_group"]) for r in rows}) == 2          # 12 rows in row groups of 7: not cut in pieces of 48
    got = [x for g in groups for x in P.prepare(g)]
    assert len(got) == len(rows) and len(calls) == len(groups)


def test_speecharena_is_a_check_only_set_with_one_row_per_rated_clip(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    root = fake_data(tmp_path)
    audio_a, audio_b = {"bytes": wav_bytes(3.0), "path": "a.wav"}, {"bytes": wav_bytes(2.0), "path": "b.wav"}
    ratings = lambda v: {"noise": v, "liveliness": v, "voice_quality": v + 1, "expressiveness": v, "hallucinations": v, "intelligibility": v}
    (root / "data" / "speecharenabench" / "hi").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"sentence": " ".join(["कखग"] * 10), "model_a": f"m{i % 2}", "model_b": "m2", "audio_a": audio_a, "audio_b": audio_b,
                                              "fine_grained_eval": {"detailed_ratings_a": ratings(2 + i % 3), "detailed_ratings_b": ratings(4)}}
                                         for i in range(6)]), root / "data" / "speecharenabench" / "hi" / "val-00000-of-00001.parquet", row_group_size=3)
    rows, _, _summary = build(root, tmp_path / "m", sets="speecharena_hi")
    assert len(rows) == 12 and {r["src"]["column"] for r in rows} == {"audio_a", "audio_b"} and all(r["id"].startswith("speecharena_hi/") for r in rows)
    assert {round(r["rating"], 2) for r in rows} >= {4.17, 2.17}                                          # mean of the six detailed ratings
    assert all(M.SETS[n].get("check_only") for n in M.SETS if n.startswith("speecharena"))               # not in a default build (no --sets)
    got = {r["id"]: x for g in P.source_groups(rows) for r, x in zip(g, P.prepare(g))}
    one = next(r for r in rows if r["src"]["column"] == "audio_b")
    assert abs(got[one["id"]]["seconds"] - 2.0) < 1e-3                                                     # side b reads audio_b, not audio_a


def test_summary_reports_label_rate_by_detector_ok_per_corpus(tmp_path):
    import contextlib
    d = tmp_path / "out" / "rasa_hi"
    d.mkdir(parents=True)
    done = {"shard": "shard_0000", "lang": "hi", "corpus": "rasa", "utterances": 3, "aligned": 3, "errors": 0, "boundaries": 10, "agreed": 8, "labels": 6, "labels_usable": 6,
                "boundaries_detector_ok": 8, "labels_detector_ok": 6, "bins_a": [1] * 5, "bins_label": [1] * 5, "switches": 0, "switch_labels": 0, "in_group": 0,
                "pause_tags": {"n": 0, "a_pause": 0, "labelled": 0, "label_bin2_up": 0}, "audio_seconds": 30.0, "wall_seconds": 1.0}
    (d / "shard_0000.done.json").write_text(json.dumps(done))
    with contextlib.redirect_stdout(io.StringIO()) as said:
        P.summary(type("A", (), {"out": tmp_path / "out"})())
    got = json.loads(said.getvalue())
    assert got["corpora"]["rasa"]["label_rate_detector_ok"] == 0.75 and got["corpora"]["rasa"]["detector_not_ok_share"] == 0.2
    assert got["sets"]["rasa_hi"]["label_rate_detector_ok"] == 0.75


def test_the_deadline_stops_new_shards():
    assert not P.out_of_time(None, None, 0.0) and not P.out_of_time(1000.0, None, 0.0, now=999.0)
    assert P.out_of_time(1000.0, None, 0.0, now=1000.5) and P.out_of_time(None, 60.0, 10.0, mono=71.0) and not P.out_of_time(None, 60.0, 10.0, mono=69.0)


# ------------------------------------------------------------------------------------- reserved-speaker builders (bench / pack / router)
TEN = "ab cd ef gh ij kl mn op qr st"


def reserved_data(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    sf = pytest.importorskip("soundfile")
    audio = {"bytes": wav_bytes(), "path": "x.wav"}
    rng = np.random.default_rng(4)

    def iv(folder, rows):
        (tmp_path / "data" / folder).mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist([{"text": t, "verbatim": t, "speaker_id": s, "scenario": sc, "gender": "Female", "audio": audio, "snr": snr, "duration": d}
                                             for s, d, snr, sc, t in rows]), tmp_path / "data" / folder / "train-00000-of-00001.parquet", row_group_size=500)

    for folder, tag in (("indicvoices_r/Hindi", "H"), ("indicvoices_r/Tamil", "T")):
        rows = []
        for k in range(14):                                                # bench / pack / other speakers: mixed lengths, some short or wordless
            for s in ("B0", "B1", "B2", "P0", "P1", "P2", "P3", "P4", "X0"):
                d = float(rng.choice([2.5, 3.9, 4.0, 6.0, 9.0, 15.0, 15.5]))
                rows.append((f"{tag}{s}", d, 45.0, "Read", TEN if k % 5 else "ab cd ef gh"))
        rows += [(f"{tag}R0", d, 45.0, "Read", TEN) for d in (8, 8, 8, 8, 20.0)]                           # router: a single 20 s beats 16 / 24 s runs
        rows += [(f"{tag}R1", d, snr, "Read", TEN) for d, snr in ((7, 45), (7, 45), (6, 10), (7, 45), (6, 45), (7, 45))]   # the low-SNR row breaks a run
        iv(folder, rows)
    tr = tmp_path / "mucs" / "test" / "transcripts"
    tr.mkdir(parents=True)
    text, seg, u2s = [], [], []
    for s in ("777", "888"):
        sf.write(tmp_path / "mucs" / "test" / f"rec{s}.wav", np.tile(bursts(), 6), RATE)
        for k in range(6):
            utt = f"{s}_rec{s}_{k:04d}"
            text.append(f"{utt} इस tutorial में हम impress window सीखेंगे जल्दी से अभी")
            seg.append(f"{utt} rec{s} {k * 3.3 + 0.0:.1f} {k * 3.3 + 3.3 + 2.0:.1f}")
            u2s.append(f"{utt} {s}")
    for name, lines in (("text", text), ("segments", seg), ("utt2spk", u2s)):
        (tr / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def spk(s, c, sc="read"):
        return {"speaker": s, "corpus": c, "gender": "F", "scenario": sc, "read_seconds": 100.0, "clean_seconds": 100.0, "utterances": 14}
    pools = {}
    for lang, tag in (("hi", "H"), ("ta", "T")):
        pools[lang] = {"router": [spk(f"iv:{tag}R0", "indicvoices_r"), spk(f"iv:{tag}R1", "indicvoices_r")],
                           "bench": [spk(f"iv:{tag}B{i}", "indicvoices_r") for i in range(3)] + ([spk("mucs:777", "mucs", "mucs test archive")] if lang == "hi" else []),
                           "pack": [spk(f"iv:{tag}P{i}", "indicvoices_r") for i in range(5)] + [dict(spk("rasa:hi:M", "rasa"), pinned=True)]}
    res = tmp_path / "reserved.json"
    res.write_text(json.dumps({"pools": pools}))
    return tmp_path, res


def reserved_run(root, res, kind, out):
    M.reserved_manifest(type("A", (), {"mode": kind, "data": root / "data", "mucs": root / "mucs", "out": out, "reserved": res})())
    return {d.name: P.load_jsonl(d / "shard_0000.jsonl") for d in sorted(out.iterdir()) if d.is_dir() and (d / "shard_0000.jsonl").exists()}


def test_bench_manifest_takes_only_bench_speakers_in_range_spread_evenly_and_is_deterministic(tmp_path, monkeypatch):
    root, res = reserved_data(tmp_path)
    monkeypatch.setattr(M, "BENCH_PER_SET", 9)
    got = reserved_run(root, res, "bench", tmp_path / "b1")
    assert set(got) == {"bench_indicvoices_r_hi", "bench_indicvoices_r_ta", "bench_mucs_hi"}
    for name, rows in got.items():
        assert 0 < len(rows) <= 9 and all(r["id"].startswith(name + "/") and r["split"] == "bench" for r in rows)
        assert all(4.0 <= r["duration"] <= 15.0 and len(T.parse(r["corpus"], r["lang"], r["text"])["words"]) >= 8 for r in rows)
        counts = [sum(r["speaker"] == s for r in rows) for s in {r["speaker"] for r in rows}]
        assert max(counts) - min(counts) <= 1                                           # spread evenly over speakers
        assert {k for k in ("id", "corpus", "lang", "speaker", "split", "text", "duration", "src") if k not in rows[0]} == set()
    assert {r["speaker"] for r in got["bench_indicvoices_r_hi"]} <= {f"iv:HB{i}" for i in range(3)} and len({r["speaker"] for r in got["bench_indicvoices_r_hi"]}) == 3
    assert {r["speaker"] for r in got["bench_mucs_hi"]} == {"mucs:777"} and all(r["src"]["kind"] == "wav" for r in got["bench_mucs_hi"])   # 888 is not in the pool
    assert all(r["lang"] == "ta" for r in got["bench_indicvoices_r_ta"])
    again = reserved_run(root, res, "bench", tmp_path / "b2")
    assert again == got
    assert all(len(g) == 1 for g in P.source_groups(got["bench_mucs_hi"][:1]))
    for rows in got.values():                                                           # p_align can read every row
        assert all(not a.get("error") for g in P.source_groups(rows) for a in P.prepare(g))


def test_pack_manifest_is_four_speakers_with_twenty_each_at_most(tmp_path, monkeypatch):
    root, res = reserved_data(tmp_path)
    monkeypatch.setattr(M, "PACK_PER_SPEAKER", 5)
    got = reserved_run(root, res, "pack", tmp_path / "p")
    assert set(got) == {"pack_indicvoices_r_hi", "pack_indicvoices_r_ta"}
    for name, rows in got.items():
        assert {r["speaker"] for r in rows} == {f"iv:{name[-2:-1].upper()}P{i}" for i in range(4)}    # the first four pack speakers; the studio one is not an IV speaker
        assert all(1 <= sum(r["speaker"] == s for r in rows) <= 5 for s in {r["speaker"] for r in rows}) and all(r["id"].startswith(name + "/") for r in rows)
    assert reserved_run(root, res, "pack", tmp_path / "p2") == got


def test_router_prompts_are_consecutive_clean_read_runs_of_about_twenty_seconds(tmp_path):
    root, res = reserved_data(tmp_path)
    out = tmp_path / "r"
    got = reserved_run(root, res, "router", out)
    prompts = json.loads((out / "router_prompts.json").read_text())
    for lang, tag in (("hi", "H"), ("ta", "T")):
        r0, r1 = prompts[lang][f"iv:{tag}R0"], prompts[lang][f"iv:{tag}R1"]
        assert r0["seconds"] == 20.0 and len(r0["ids"]) == 1 and r0["transcripts"] == [TEN]            # the single 20 s utterance is nearest to 20 s
        assert r1["seconds"] == 20.0 and len(r1["ids"]) == 3 and all(i.startswith(f"router_indicvoices_r_{lang}/") for i in r1["ids"])
        rows = got[f"router_indicvoices_r_{lang}"]
        assert sorted(r["id"] for r in rows) == sorted(r0["ids"] + r1["ids"]) and all(r["duration"] >= 3 and r["split"] == "router" for r in rows)
    assert reserved_run(root, res, "router", tmp_path / "r2") == got


# ------------------------------------------------------------------------------------------------------------- wav export
def test_exported_wav_is_24k_mono_16bit_with_a_safe_name_and_only_for_aligned_utterances(tmp_path):
    sf = pytest.importorskip("soundfile")
    assert P.safe_id("bench_indicvoices_r_hi/shard:3:7") == "bench_indicvoices_r_hi_shard_3_7"
    mms, whisper = tiny_models()
    root = fake_data(tmp_path)
    build(root, tmp_path / "m", sets="rasa_hi")
    shard = P.shards_of(tmp_path / "m")[0][1]
    wavs = tmp_path / "wav"
    done = P.run_shard(shard, tmp_path / "out" / "rasa_hi", mms, whisper, None, limit=4, export_wav=wavs)
    plain = P.run_shard(shard, tmp_path / "out2" / "rasa_hi", mms, whisper, None, limit=4)
    assert (tmp_path / "out" / "rasa_hi" / "shard_0000.utterances.jsonl").read_text() == (tmp_path / "out2" / "rasa_hi" / "shard_0000.utterances.jsonl").read_text()
    assert done["aligned"] == plain["aligned"] == 4                                      # exporting changes no label
    files = sorted(wavs.iterdir())
    assert [f.name for f in files] == sorted(P.safe_id(u["id"]) + ".wav" for u in P.load_jsonl(tmp_path / "out" / "rasa_hi" / "shard_0000.utterances.jsonl"))
    info = sf.info(files[0])
    assert (info.samplerate, info.channels, info.subtype) == (24000, 1, "PCM_16") and abs(info.duration - 3.0) < 0.05
    x, _ = sf.read(files[0])
    assert np.abs(x).max() > 0.1
    assert not list(wavs.glob("*.tmp.wav"))
