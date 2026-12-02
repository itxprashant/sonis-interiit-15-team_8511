# fallback_speed: how fast can one fallback reading be

The fallback reads a span the rules cannot parse with Gemma 4 E4B (prompted, no adapter) under a grammar
(`frontend/fallback`). With `HFProposer.generate` that took 400 ms a span. This experiment times **one span per call**
(what a caller waits for) with the parts of `frontend/fallback/fast.py` switched on one by one, on the same real-chat
spans (the first 60 of `wild_dev` + `wild_train`: real unparsed spans of the tagger corpus; the study that cut them, `fallback_interp`, was removed on 29 Nov, its example check is `frontend/fallback/tests/test_examples.py`), and checks that the readings stay the same.

    MODE=base|fast|loop[+jump][+tail][+static][+compiled][+bg] FB_LLM=<gemma dir> \
        python -m eval.experiments.fallback_speed.speed <out.json> <requests.jsonl> [more ...]
    python -m eval.experiments.fallback_speed.speed table <base.json> <other.json> ...
    submit eval/experiments/fallback_speed/speed.sh          # every setup of RUNS, then the table (debug queue, one GPU)

`base` is `HFProposer`, `fast` is `FastProposer` as shipped (everything on).

## Result (2026-11-11, A100, Gemma 4 E4B bf16, `system` prompt with 26 examples = 6.7k tokens, 60 spans)

| setup | median ms | p90 ms | model passes | model ms | same reading as `base` |
|---|---|---|---|---|---|
| `base`: `generate()`, prefix cache deep-copied, eager attention | 400 | 1520 | - | - | - |
| `loop`: own greedy loop, prefix tensors shared | 378 | 817 | 7.4 | 469 | 59/60 |
| the same with sdpa attention | 368 | 792 | 7.4 | 449 | 60/60 |
| `+jump`: forced tokens appended without a pass | 239 | 373 | 2.9 | 180 | 60/60 |
| `+tail`: only the request's turn is rendered | 232 | 369 | 2.9 | 181 | 60/60 |
| `+static`: preallocated cache, rewound per request | 238 | 373 | 2.9 | 186 | 60/60 |
| `+compiled`: `torch.compile` on the forward | 116 | 186 | 2.9 | 67 | 60/60 |
| the same after the prompt fix below | 78 | 151 | 2.9 | 71 | 60/60 |
| `+bg`: grammar compiled in a thread during the first pass | **65** | **120** | 2.9 | 59 | 60/60 |

median / p90: wall time of `Escalator.read` for one span (options made by code, prompt, model, checks). model
passes: forward passes per span. Jobs 172061 (rows 1-4), 172064 (rows 4-7), 172099 (rows 8-9; its `base` was 359 ms).

What the numbers say:

- Skipping forced tokens is the largest single step and changes no reading: the code locks the numbers, so the model
  decides 2.9 tokens of the 6.4 it "writes".
- A pass cost about 60 ms whether it carried 100 tokens or one, and the static cache did not change that: the time was
  overhead of the uncompiled forward, not cache copying. Compiling brings a pass to about 23 ms.
- 43 ms of every call was our own prompt code: each call rebuilt the 26 example turns through the rule code. They are
  cached now (`prompt._shot`); the prompt text is byte-identical.
- Not usable: vLLM 0.26 in the shared env cannot load Gemma 4 E4B (per-layer head sizes); `torch.compile`
  `mode="reduce-overhead"` crashed (segmentation fault).

Open: the compiled model needs a warm-up after loading (`FastProposer.warm()`, not timed on the A100); `fast` with
every part on is the last row's setup but has not been run under that name; time on a smaller GPU or with a
quantised model is not measured.
