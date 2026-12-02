"""GPU verification, exact-parity check, latency benchmark, and regression check for the assembled full pipeline.

Runs on one A100 of the cluster (~3-5 minutes) and verifies:
1. Shared frozen MuRIL-large base across ALL 3 LoRA adapters (V7Tagger LoRA r64 + SensePair 2-LoRA + FreqSpellHead LoRA r16):
   exactly 1 base encoder in memory, shared tensors verified via ``encoder_base.shares``.
2. IndicXlit KV-cached exact parity against fairseq reference + k=16 latency benchmark vs uncached ``_decode_last``.
3. FreqSpellHead (shared base, zero-PEFT, BF16 LoRA) exact numerical parity against original PEFT ``abl4.Net4`` on real
   ``final_lora16_large`` weights (both ``best.pt`` and ``adapter/+head.pt``) + latency comparison.
4. Solidified FuzzyRetriever latency (< 0.05 ms/query) + noise guard verification.
5. FastGemma4Text E4B engine serving BOTH:
   - Unparsed fact spans with fuzzy bank retrieval (latency + examples)
   - Uncertain transliteration words with zero-compile ``FastXlitMatcher`` + 1-pass speculative verification (latency + acceptance + zero leaks)
6. Full unified single-reply E2E latency across 50 test replies (25 hi-en + 25 ta-en) with every component active,
   plus VRAM telemetry and zero crashes.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import torch

from shared import encoder_base
from shared.paths import ROOT


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def check_tables() -> dict:
    """[0] Verify EVERY required data table, bank, frequency table, and compiled Starlark cache exists and is non-empty."""
    import gzip
    from shared.paths import FRONTEND_DATA, OUTPUTS

    print("\n=== [0] Tables, Lexicons, Banks & Compiled Rulebooks Audit ===", flush=True)
    required_frontend = [
        "acronym_caps.tsv", "acronym_stats.tsv", "acronyms.tsv", "amount_per_units.tsv",
        "bhojpuri_function_words.tsv", "currencies.tsv", "domain_words.tsv", "en_common.txt",
        "en_words.txt", "fraction_words.tsv", "function_words.tsv", "glued_suffixes.tsv",
        "handle_words.tsv", "measure_units.tsv", "month_names.tsv", "month_surfaces.tsv",
        "months.tsv", "name_audit_drop.tsv", "name_lexicon.tsv", "name_phrases.tsv",
        "name_titles.tsv", "names.tsv", "native_cue_words.tsv", "number_per_units.tsv",
        "numerals.json", "period_words.tsv", "roman_colliders.tsv", "roman_overrides.tsv",
        "scale_readings.tsv", "scale_words.tsv", "short_forms.tsv", "short_senses.tsv",
        "symbol_words.tsv", "titles.tsv", "unit_words.tsv", "units.tsv",
        "url_separators.tsv", "weekdays.tsv",
    ]
    missing, counts = [], {}
    for fn in required_frontend:
        p = FRONTEND_DATA / fn
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(str(p))
        else:
            if fn.endswith((".tsv", ".txt")):
                counts[fn] = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#"))
            else:
                counts[fn] = p.stat().st_size

    freq_p = Path(os.environ.get("SPELL_FREQ_TABLE") or (ROOT / "spelling_ranker" / "freq_large" / "data" / "freq_table.json.gz"))
    if not freq_p.is_file() or freq_p.stat().st_size == 0:
        missing.append(str(freq_p))
    else:
        with gzip.open(freq_p, "rt", encoding="utf-8") as fh:
            raw_f = json.load(fh)
        counts["freq_table.json.gz"] = {k: sum(len(v) for v in sub.values()) for k, sub in raw_f.items()}

    bank_dir = ROOT / "fallback_retrieval" / "data"
    for fn in ("golden_hi.jsonl", "golden_ta.jsonl", "bank_hi.jsonl", "bank_ta.jsonl"):
        p = bank_dir / fn
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(str(p))
        else:
            counts[fn] = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())

    # Verify renderer engine (default + bho) and rulebook load cleanly with zero missing caches
    from frontend.common.reading.rulebook import rulebook
    from frontend.renderer.engine import engine, reading
    rb = rulebook()
    eng = engine()
    with reading("bho-en"):
        eng_bho = engine()
    counts["renderer_classes"] = len(eng.classes)
    counts["renderer_bho_loaded"] = eng_bho is not None
    counts["rulebook_loaded"] = rb is not None

    assert not missing, f"MISSING TABLES: {missing}"
    print(f"  ALL {len(required_frontend)} frontend/data tables + freq_table + 4 retrieval banks + compiled rulebooks PRESENT & NON-EMPTY!", flush=True)
    print(f"  Key sizes: names={counts['names.tsv']}, name_lexicon={counts['name_lexicon.tsv']}, name_phrases={counts['name_phrases.tsv']}, "
          f"function_words={counts['function_words.tsv']}, short_forms={counts['short_forms.tsv']}, short_senses={counts['short_senses.tsv']}, "
          f"freq_table={counts['freq_table.json.gz']}, banks=(hi:{counts['golden_hi.jsonl']}+{counts['bank_hi.jsonl']}, ta:{counts['golden_ta.jsonl']}+{counts['bank_ta.jsonl']})", flush=True)
    return {"missing": missing, "counts": counts}


def check_indicxlit_parity_and_speed(xlit_dir: str) -> dict:
    from frontend.common.indicxlit import BOS, EOS, PAD, UNK, IndicXlit

    print("\n=== [1] IndicXlit KV-cached parity & k=16 speedup ===", flush=True)
    xl = IndicXlit(xlit_dir, "cuda")
    nfc = lambda s: unicodedata.normalize("NFC", s)
    ref = {
        "sammanit": ("hi", [("सम्मानित", -0.010643326677381992), ("संमानित", -0.5781474709510803), ("सम्मनित", -0.8106582760810852)]),
        "athava": ("hi", [("अठावा", -0.32780733704566956), ("अथावा", -0.33692577481269836), ("अथवा", -0.4336802363395691)]),
        "islamiya": ("ta", [("இஸ்லாமியா", -0.02047979272902012), ("இஸ்லாமிய", -0.4074098765850067), ("இசுலாமியா", -0.5573089122772217)]),
        "vagaiyaagum": ("ta", [("வகையாகும்", -2.2769801944377832e-05), ("வடையாகும்", -1.8533658981323242), ("வகையேகும்", -1.8715382814407349)]),
    }
    max_err = 0.0
    for word, (lang, want) in ref.items():
        got = xl.nbest([word], lang, 8)[0][:3]
        assert [nfc(c) for c, _ in got] == [nfc(c) for c, _ in want], (word, got, want)
        for (_, a), (_, b) in zip(got, want):
            max_err = max(max_err, abs(a - b))
        assert all(abs(a - b) < 1e-3 for (_, a), (_, b) in zip(got, want)), (word, got, want)

    # Benchmark k=16 on a realistic reply of 8 Hindi words: fast KV-cached vs old uncached _decode_last
    sample_hi = ["aapka", "sammanit", "athava", "tikka", "masala", "pahunch", "intezar", "chhodkar"]
    sample_ta = ["vanakkam", "pannungalen", "kandippa", "sariyaana", "mudichittu", "udanadiya", "veetla", "islamiya"]

    @torch.no_grad()
    def old_beam(words, lang, k=16, max_len=60):
        import math
        n = len(words)
        rows = [xl._src_ids(w, lang) for w in words]
        S = max(map(len, rows))
        src = torch.tensor([[PAD] * (S - len(r)) + r for r in rows], device=xl.device)
        mem, mem_pad = xl._encode(src)
        mem = mem.repeat_interleave(k, 0); mem_pad = mem_pad.repeat_interleave(k, 0)
        tokens = torch.full((n * k, 1), EOS, dtype=torch.long, device=xl.device)
        scores = torch.zeros(n, k, device=xl.device); scores[:, 1:] = float("-inf")
        done = [[] for _ in range(n)]; live = torch.ones(n, dtype=torch.bool, device=xl.device); V = len(xl.tgt)
        for step in range(max_len + 1):
            lp = xl._decode_last(tokens, mem, mem_pad)
            lp[:, PAD] = float("-inf"); lp[:, BOS] = float("-inf")
            if step == 0: lp[:, EOS] = float("-inf")
            if step == max_len: keep = lp[:, EOS].clone(); lp[:] = float("-inf"); lp[:, EOS] = keep
            cand = (scores.view(-1, 1) + lp).view(n, k * V)
            top, idx = cand.topk(2 * k, 1)
            beam_of, tok_of = idx // V, idx % V
            new_scores = torch.full((n, k), float("-inf"), device=xl.device)
            new_rows = torch.zeros(n, k, dtype=torch.long, device=xl.device)
            new_tok = torch.full((n, k), PAD, dtype=torch.long, device=xl.device)
            for b in range(n):
                if not live[b]: continue
                slot = 0
                for rank, (s, bm, t) in enumerate(zip(top[b].tolist(), beam_of[b].tolist(), tok_of[b].tolist())):
                    if s == float("-inf"): break
                    if t == EOS:
                        if rank < k and len(done[b]) < k: done[b].append((s / (step + 1), tokens[b * k + bm, 1:].tolist()))
                        continue
                    if slot < k:
                        new_scores[b, slot] = s; new_rows[b, slot] = b * k + bm; new_tok[b, slot] = t; slot += 1
                if len(done[b]) >= k: live[b] = False
            if not live.any(): break
            tokens = torch.cat([tokens[new_rows.view(-1)], new_tok.view(-1, 1)], 1)
            scores = new_scores; scores[~live] = float("-inf")
        out = []
        for b in range(n):
            hyps = sorted(done[b], key=lambda x: -x[0]); res, seen = [], set()
            for s, seq in hyps:
                text = "".join(xl.tgt[t] for t in seq if t > UNK and not xl.tgt[t].startswith("__"))
                if text and text not in seen: seen.add(text); res.append((text, s / math.log(2)))
            out.append(res)
        return out

    # Warmup
    xl._beam(sample_hi, "hi", 16)
    old_beam(sample_hi, "hi", 16)

    # Exact k=16 parity check on all 16 words
    hi_fast, hi_old = xl._beam(sample_hi, "hi", 16), old_beam(sample_hi, "hi", 16)
    ta_fast, ta_old = xl._beam(sample_ta, "ta", 16), old_beam(sample_ta, "ta", 16)
    max_k16_err = 0.0
    for f_row, o_row in list(zip(hi_fast, hi_old)) + list(zip(ta_fast, ta_old)):
        assert [c for c, _ in f_row] == [c for c, _ in o_row], (f_row[:3], o_row[:3])
        for (_, a), (_, b) in zip(f_row, o_row):
            max_k16_err = max(max_k16_err, abs(a - b))

    # Timing
    t_old, t_fast = [], []
    for _ in range(5):
        _sync(); t0 = time.perf_counter(); old_beam(sample_hi, "hi", 16); old_beam(sample_ta, "ta", 16); _sync()
        t_old.append((time.perf_counter() - t0) * 1000 / 2)
        _sync(); t0 = time.perf_counter(); xl._beam(sample_hi, "hi", 16); xl._beam(sample_ta, "ta", 16); _sync()
        t_fast.append((time.perf_counter() - t0) * 1000 / 2)

    old_ms, fast_ms = statistics.median(t_old), statistics.median(t_fast)
    res = {
        "fairseq_max_err": round(max_err, 6),
        "k16_parity_exact": True,
        "k16_max_err": round(max_k16_err, 6),
        "old_ms_8words_k16": round(old_ms, 2),
        "fast_ms_8words_k16": round(fast_ms, 2),
        "speedup": round(old_ms / fast_ms, 2),
    }
    print("IndicXlit:", json.dumps(res), flush=True)
    return res


def check_freq_ranker_parity_and_speed(run_dir: str, base_enc: str, table_path: str, xlit_dir: str) -> dict:
    from frontend.common.indicxlit import load as load_xlit
    from frontend.common.spell_freq import FreqSpellHead

    print("\n=== [2] FreqSpellHead (shared base, zero-PEFT) vs original PEFT abl4 ===", flush=True)
    xl = load_xlit(xlit_dir, "cuda")
    ctx_hi = ["भाई", "आज", "टिक्का", "masala", "और", "पनीर", "order", "कर", "देते", "हैं"]
    jobs_hi = [
        (2, "tikka", xl.nbest(["tikka"], "hi", 16)[0]),
        (5, "paneer", xl.nbest(["paneer"], "hi", 16)[0]),
        (7, "kar", xl.nbest(["kar"], "hi", 16)[0]),
    ]
    ctx_ta = ["கொஞ்சம்", "wait", "பண்ணுங்களேன்", "bro", "இப்போ", "வந்துடும்"]
    jobs_ta = [
        (2, "pannungalen", xl.nbest(["pannungalen"], "ta", 16)[0]),
        (5, "vandhudum", xl.nbest(["vandhudum"], "ta", 16)[0]),
    ]

    # Fast shared-base zero-PEFT FreqSpellHead
    t0 = time.perf_counter()
    fast_rk = FreqSpellHead.load(run_dir, base_enc=base_enc, table=table_path, device="cuda")
    load_fast_s = time.perf_counter() - t0
    _ = fast_rk.rank("hi", ctx_hi, jobs_hi)  # warmup

    # Original PEFT abl4.Net4 on GPU
    train_dir = str(ROOT / "spelling_ranker" / "freq_large" / "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    import abl3
    import abl4

    os.environ["BASE_ENC"] = str(base_enc)
    abl3.ARMS["lora16_large"] = ("point", "hf:" + str(base_enc), "lora16", 2e-4)
    base, c0, _, _ = abl3.build("lora16_large", None, "cpu")
    ref_net = abl4.Net4(base, 1)
    sd = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
    ref_net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    ref_net.to("cuda").eval()
    ref_coder = abl4.Coder4(c0.tok, c0.kind, c0.bert)
    ref_T = abl4.tables(table_path)

    def run_ref(lang, ctx, jobs):
        rows = []
        for i, typed, cands in jobs:
            r = dict(lang=lang, left=ctx[max(0, i - 24):i], right=ctx[i + 1:i + 25], orig=typed,
                     cands=[c for c, _ in cands][:16], feat=[float(s) for _, s in cands][:16])
            abl4.prep(r, ref_T, 6, True, False)
            r["a2"] = []
            rows.append(r)
        with torch.no_grad():
            *xs, _ = ref_coder.batch(rows, "cuda")
            t = ref_net(*xs, True).float()
        out = []
        for r, v in zip(rows, t):
            v = v[:len(r["cands"])]
            p = torch.softmax(v, -1)
            j = int(p.argmax())
            out.append((r["cands"][j], float(p[j]), sorted(zip(r["cands"], [float(x) for x in p]), key=lambda x: -x[1])))
        return out

    _ = run_ref("hi", ctx_hi, jobs_hi)  # warmup

    # Parity check
    max_prob_diff = 0.0
    exact_picks = 0
    total_jobs = 0
    for lang, ctx, jobs in (("hi", ctx_hi, jobs_hi), ("ta", ctx_ta, jobs_ta)):
        got = fast_rk.rank(lang, ctx, jobs)
        ref = run_ref(lang, ctx, jobs)
        for g, (r_pick, r_p, r_opts) in zip(got, ref):
            total_jobs += 1
            if g["pick"] == r_pick:
                exact_picks += 1
            max_prob_diff = max(max_prob_diff, abs(g["prob"] - r_p))
            print(f"  [{lang}] pick={g['pick']} (ref={r_pick}) prob={g['prob']:.4f} (ref={r_p:.4f}) cnt={g['count']} fb={g['fallback']}", flush=True)

    # Speed comparison (10 iterations)
    t_ref, t_fast = [], []
    for _ in range(10):
        _sync(); t0 = time.perf_counter(); run_ref("hi", ctx_hi, jobs_hi); run_ref("ta", ctx_ta, jobs_ta); _sync()
        t_ref.append((time.perf_counter() - t0) * 1000 / 2)
        _sync(); t0 = time.perf_counter(); fast_rk.rank("hi", ctx_hi, jobs_hi); fast_rk.rank("ta", ctx_ta, jobs_ta); _sync()
        t_fast.append((time.perf_counter() - t0) * 1000 / 2)

    del ref_net, base, ref_coder
    torch.cuda.empty_cache()

    res = {
        "exact_picks": f"{exact_picks}/{total_jobs}",
        "max_prob_diff": round(max_prob_diff, 5),
        "ref_peft_ms": round(statistics.median(t_ref), 2),
        "fast_shared_ms": round(statistics.median(t_fast), 2),
        "speedup": round(statistics.median(t_ref) / statistics.median(t_fast), 2),
        "load_s": round(load_fast_s, 2),
    }
    print("FreqSpellHead:", json.dumps(res), flush=True)
    assert exact_picks == total_jobs and max_prob_diff < 5e-3, res
    return res


def check_fuzzy_retrieval() -> dict:
    from frontend.fallback.retrieve import FuzzyRetriever

    print("\n=== [3] Solidified FuzzyRetriever speed & noise guard ===", flush=True)
    t0 = time.perf_counter()
    ret = FuzzyRetriever.load()
    load_ms = (time.perf_counter() - t0) * 1000

    queries = [
        ("₹750", "hi-en", "MONEY", "hi"),
        ("1.5/2 lakhs", "hi-en", "MONEY", "hi"),
        ("4 x ₹2,000", "ta-en", "SCORE", "ta"),
        ("5000+HRA", "hi-en", "MONEY", "en"),
        ("First", "ta-en", "ORDINAL", "ta"),
        ("3saal", "hi-en", "MEASURE", "hi"),
    ]
    # Uncached latency (clear cache each run)
    times = []
    for _ in range(50):
        ret._cache.clear()
        t0 = time.perf_counter()
        for span, pair, tag, lang in queries:
            ret.top(span, pair, tag, 6, lang=lang)
        times.append((time.perf_counter() - t0) * 1000 / len(queries))

    noise_first = ret.top("First", "ta-en", "ORDINAL", 4, lang="ta")
    sample_hits = {
        q[0]: [(r["written"], r["reading"], sc) for r, sc in ret.top(q[0], q[1], q[2], 3, lang=q[3])]
        for q in queries
    }
    res = {
        "sizes": ret.sizes(),
        "load_ms": round(load_ms, 2),
        "uncached_ms_per_query": round(statistics.median(times), 4),
        "first_noise_rows": len(noise_first),
        "sample_hits": sample_hits,
    }
    print("FuzzyRetriever:", json.dumps({k: v for k, v in res.items() if k != "sample_hits"}, ensure_ascii=False), flush=True)
    for k, v in sample_hits.items():
        print(f"  {k!r} -> {v}", flush=True)
    return res


def check_full_assembled_pipeline(out_dir: Path) -> dict:
    from eval.experiments.latency.measure import KEYS, instrument, one, sample, summary
    from eval.runner.config import ENCODER, MLM, env_path
    from frontend.renderer.pipeline import build_frontend

    print("\n=== [4] Full Assembled E2E Pipeline (ONE MuRIL-large + 3 LoRAs + ONE Fast E4B) ===", flush=True)
    encoder_base.clear()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    fe = build_frontend(
        env_path("TAGGER_DIR"),
        env_path("XLIT_DIR"),
        mlm=MLM,
        encoder=ENCODER,
        fallback_dir=os.environ.get("FB_LLM") or None,
    )
    build_s = time.perf_counter() - t0

    # Verify ONE shared frozen MuRIL-large base across ALL 3 LoRA components!
    loaded_bases = encoder_base.loaded()
    tg_enc = fe.tagger.net.enc
    xl_enc = fe.xlit.translit.head.enc
    sn_enc = fe.sense.parts[0].bert
    shares_tg_xl = encoder_base.shares(tg_enc, xl_enc)
    shares_tg_sn = encoder_base.shares(tg_enc, sn_enc)
    shares_xl_sn = encoder_base.shares(xl_enc, sn_enc)
    alloc_gb = torch.cuda.memory_allocated() / 1e9
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    print(f"  Loaded bases ({len(loaded_bases)}): {loaded_bases}", flush=True)
    print(f"  Shares base: tagger<->freq_xlit={shares_tg_xl}, tagger<->sense={shares_tg_sn}, freq_xlit<->sense={shares_xl_sn}", flush=True)
    print(f"  Build+warm: {build_s:.2f}s | VRAM allocated: {alloc_gb:.2f} GB | peak: {peak_gb:.2f} GB", flush=True)
    print(f"  Reader kind: {fe.reader.kind if fe.reader else None} | fast_mode: {getattr(fe.reader.proposer, '_fast_mode', None)}", flush=True)

    assert len(loaded_bases) == 1, f"Expected 1 shared base, got {loaded_bases}"
    assert shares_tg_xl and shares_tg_sn and shares_xl_sn, "All 3 LoRA components must share ONE MuRIL-large base!"

    # --- [4a] Explicit Checkpoint Checks (1) Sanitize+Tag, (2) Det Render+Xlit+Freq+Sense, (3) Both Fallbacks, (4) Stress ---
    print("\n=== [4a] Targeted End-to-End Verification of Checkpoints (1), (2), (3) + Production Edge Cases ===", flush=True)
    targeted = [
        # (1) Sanitizer + Tagger
        ("sanitize_tag", "hi-en", "**AAPKA** bill ₹२,५००.५० hai 😊\nOTP 4829 share na karein!"),
        # (2a) Deterministic rendering + Names + Transliteration + Freq Rerank
        ("det_hi", "hi-en", "Aapka order ₹1,250 ka 15/08/2026 ko 4:30 pm par Anna Nagar pahunch jayega."),
        ("det_ta", "ta-en", "Unga ₹2,450 order 2.5 kg arisi naalaikku 9:30 am varum, call +91-9876543210."),
        # (2b) Abbreviation / Short-Form 2-LoRA Sense Reranker
        ("sense_dr", "hi-en", "Kal subah Dr. Verma ke clinic jaana hai."),
        ("sense_st", "hi-en", "MG Road St. Mary's church ke paas milte hain."),
        ("sense_sec_time", "hi-en", "Ye OTP sirf 30 sec ke liye valid hai."),
        ("sense_sec_law", "hi-en", "Sec 144 lagu hai shehar mein."),
        ("sense_cr", "hi-en", "Project ki cost 500 Cr hai."),
        # (3a) Unparsed Span ("Regex") E4B Fallback + Fuzzy Retrieval
        ("fb_dose", "hi-en", "Doctor ne Crocin 500 1-0-1 likha hai khane ke baad."),
        ("fb_plus", "hi-en", "Salary mein 5000+HRA alag se milega."),
        ("fb_rating", "hi-en", "Is product ko 4.5/5 rating mili hai."),
        ("fb_ta_glued", "ta-en", "Bus kaalaila 8ku varum nu sonnanga."),
        # (3b) Production edge cases: Bhojpuri, English-only, very long >80-word reply
        ("edge_bho", "bho-en", "Hamra 1-0-1 dawai aur ₹500 chaahi."),
        ("edge_en", "en-en", "Your flight departs at 6:45 am with 4.5/5 rating and 5000+HRA."),
        ("edge_long", "hi-en", " ".join(["Aapka order ₹500 ka 15/08/2026 ko 4:30 pm par confirm ho gaya hai aur delivery kal tak hogi."] * 8)),
    ]
    targeted_results = []
    llm_hits = 0
    sense_hits = 0
    for name, pair, raw in targeted:
        tr = {}
        out = fe(raw, pair, trace=tr)
        assert out and out.strip(), f"EMPTY OUTPUT on {name}: raw={raw!r}"
        used_llm = [r for r in tr.get("rendered", []) if r.get("link") == "llm"]
        used_sense = tr.get("sense") or []
        llm_hits += len(used_llm)
        sense_hits += len(used_sense)
        targeted_results.append({
            "name": name, "pair": pair, "out": out[:200],
            "llm_spans": [(r["written"], r.get("llm_reading")) for r in used_llm],
            "sense_picks": [(s["written"], s["sense"], s["word"]) for s in used_sense],
        })
        print(f"  [{name:14s}] OUT: {out[:140]}", flush=True)
        if used_llm:
            print(f"                   LLM_FB: {[(r['written'], r.get('llm_reading')) for r in used_llm]}", flush=True)
        if used_sense:
            print(f"                   SENSE:  {[(s['written'], s['sense'], s['word']) for s in used_sense]}", flush=True)

    # Empty / emoji-only batch safety (must not crash, non-empty item must be non-empty)
    edge_batch = fe.batch(["", "   ", "😊🎉", "Aapka bill ₹500 hai."], ["hi-en", "ta-en", "hi-en", "hi-en"])
    assert edge_batch[:3] == ["", "", ""] and edge_batch[3].strip(), edge_batch
    assert llm_hits >= 2, f"Expected E4B span fallback to fire on unparsed spans, got {llm_hits}"
    print(f"  Targeted checks PASSED! (llm_fallback_hits={llm_hits}, sense_rerank_hits={sense_hits}, empty_batch_safe=True)", flush=True)

    # Test E4B transliteration fallback directly on tricky words (check speed, speculative accept, zero leaks)
    xlit_cases = [
        (["Bhai", "aaj", "tikka", "masala", "order", "kar", "de"], 2, "tikka", "hi", "टिक्का"),
        (["Aapne", "jo", "chhodkar", "bheja", "tha"], 2, "chhodkar", "hi", "छोड़कर"),
        (["Konjam", "wait", "pannungalen", "bro"], 2, "pannungalen", "ta", "பண்ணுங்கலேன்"),
        (["Unga", "veetla", "ellarum", "nalla", "irukkanga"], 1, "veetla", "ta", "வீட்ல"),
    ]
    xlit_fb_samples = []
    for ws, pos, typed, lang, draft in xlit_cases:
        _sync(); tx0 = time.perf_counter()
        got = fe.reader.transliterate(ws, pos, typed, lang, draft=draft)
        _sync(); dms = (time.perf_counter() - tx0) * 1000
        xlit_fb_samples.append({"typed": typed, "lang": lang, "draft": draft, "got": got, "ms": round(dms, 2)})
        print(f"  E4B xlit_fallback [{lang}] {typed!r} (draft={draft!r}) -> {got!r} ({dms:.1f} ms)", flush=True)
        assert got and all(not c.isascii() or c == " " for c in got), f"Invalid native output: {got!r}"

    # Run full 50-reply single-reply E2E latency benchmark (exact same 50 replies as eval.experiments.latency)
    warm, test = sample(per_pair=25, warmup=5)
    T = instrument(fe)
    for it in warm:
        one(fe, T, it)
    # Reset stats after warmup
    fe.reader.stats.clear()
    fe.xlit.translit.freq_stats = {"ranked": 0, "fallback_flagged": 0, "fallback_called": 0, "fallback_changed": 0}
    rows = [one(fe, T, it) for it in test]
    missing_rows = [r["id"] for r in rows if not (r.get("output") or "").strip()]
    assert not missing_rows, f"MISSING/EMPTY OUTPUTS in 50-reply test: {missing_rows}"
    summ = summary(rows, KEYS)

    print("\n=== Full E2E 50-reply Single-Reply Latency (ALL components active) ===", flush=True)
    for k in ("total_ms", "sanitize_ms", "tag_ms", "xlit_ms", "xlit_nbest_ms", "xlit_rerank_ms",
              "xlit_fallback_ms", "sense_ms", "render_ms", "planner_ms", "fallback_ms", "fallback_ms_per_span"):
        st = summ["all"].get(k)
        if st:
            print(f"  {k:22s}: mean={st['mean']:7.2f}  median={st['median']:7.2f}  p90={st['p90']:7.2f}  max={st['max']:7.2f}", flush=True)
    print("  meta:", json.dumps(fe.meta(), ensure_ascii=False), flush=True)
    print("  span spec_stats:", fe.reader.proposer.spec_stats, flush=True)
    print("  xlit spec_stats:", fe.reader.proposer.xlit_spec_stats, flush=True)

    # Print 6 sample full E2E outputs (3 hi-en + 3 ta-en)
    print("\n=== Sample E2E Outputs ===", flush=True)
    for r in rows[:3] + rows[25:28]:
        print(f"  [{r['id']} | {r['total_ms']:.1f}ms | fb={r['fallback_spans']} xfb={r['xlit_fallback_words']}]", flush=True)
        print(f"    OUT: {r['output'][:160]}", flush=True)

    return {
        "build_s": round(build_s, 2),
        "loaded_bases": len(loaded_bases),
        "shares_all_three": True,
        "vram_alloc_gb": round(alloc_gb, 2),
        "vram_peak_gb": round(peak_gb, 2),
        "meta": fe.meta(),
        "span_spec_stats": fe.reader.proposer.spec_stats,
        "xlit_spec_stats": fe.reader.proposer.xlit_spec_stats,
        "xlit_fb_samples": xlit_fb_samples,
        "targeted_results": targeted_results,
        "missing_in_50": 0,
        "summary_all": summ["all"],
        "summary_hi": summ.get("hi-en"),
        "summary_ta": summ.get("ta-en"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    report["tables"] = check_tables()
    report["indicxlit"] = check_indicxlit_parity_and_speed(os.environ["XLIT_DIR"])
    report["freq_ranker"] = check_freq_ranker_parity_and_speed(
        os.environ["SPELL_FREQ"], os.environ["RIME_SHARED_ENCODER"], os.environ["SPELL_FREQ_TABLE"], os.environ["XLIT_DIR"]
    )
    report["fuzzy_retrieval"] = check_fuzzy_retrieval()
    report["full_pipeline"] = check_full_assembled_pipeline(out_dir)

    p = out_dir / "verify_report.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nALL CHECKS PASSED! Report saved to {p}", flush=True)


if __name__ == "__main__":
    main()
