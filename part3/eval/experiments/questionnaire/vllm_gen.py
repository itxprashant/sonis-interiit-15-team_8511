"""Generation with vLLM in the teammate vLLM environment, run as a subprocess by ``job``. Adapted from
``eval/experiments/input_robustness/vllm_gen.py`` (research/part3-input-robustness, from ps_optional at 93bcbd9):
one model load for many prompts with per-prompt sampling (``n``, ``temperature``). flash_attn is hidden as in
``shared/jobs/serve_vllm.py`` (that env's flash_attn build does not match its torch).

    <vllm python> -m eval.experiments.questionnaire.vllm_gen --model M --tok T --inp prompts.jsonl --out answers.jsonl
    input lines: {"key", "prompt", "n", "temperature", "max_tokens"}; output lines: {"key", "texts": [...]}
"""
import importlib.util
import sys
import types
from importlib.machinery import ModuleSpec

_orig = importlib.util.find_spec
importlib.util.find_spec = lambda name, package=None: None if str(name).split(".")[0] == "flash_attn" else _orig(name, package)


class _Hide:
    def find_spec(self, fullname, path=None, target=None):
        return ModuleSpec(fullname, self, is_package=True) if fullname.split(".")[0] == "flash_attn" else None

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _Hide())

import argparse
import collections
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tok", required=True)
    p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--util", type=float, default=0.88)
    a = p.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.tok)
    with open(a.inp, encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    for r in rows:
        r["text"] = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
    llm = LLM(model=a.model, tokenizer=a.tok, dtype="bfloat16", max_model_len=a.max_len, gpu_memory_utilization=a.util,
              seed=4)
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r.get("n", 1), r.get("temperature", 0.0), r.get("max_tokens", 256))].append(i)
    # greedy group first; each group is appended as soon as it finishes (a walltime kill keeps finished groups)
    with open(a.out, "w", encoding="utf-8") as f:
        for (n, t, mt), idx in sorted(groups.items(), key=lambda kv: kv[0][1]):
            sp = SamplingParams(n=n, temperature=t, top_p=0.95 if t > 0 else 1.0, max_tokens=mt, seed=4)
            outs = llm.generate([rows[i]["text"] for i in idx], sp)
            for i, o in zip(idx, outs):
                f.write(json.dumps({"key": rows[i]["key"], "texts": [c.text for c in o.outputs]}, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
