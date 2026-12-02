"""Greedy generation with vLLM in the teammate vLLM environment (the one that served Sarvam-M for the baseline:
``eval/jobs/holy.sh``), run as a subprocess by ``stress``. Copied from ``research/part3-optional-directions``
(``eval/experiments/ps_optional/vllm_gen.py`` at 93bcbd9); ``--max-len`` added. flash_attn is hidden as in
``shared/jobs/serve_vllm.py`` (that env's flash_attn build does not match its torch).

    <vllm python> -m eval.experiments.input_robustness.vllm_gen --model M --tok T --inp prompts.jsonl --out answers.jsonl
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
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tok", required=True)
    p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--max-len", type=int, default=4096)
    a = p.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.tok)
    with open(a.inp, encoding="utf-8") as _fh:
        prompts = [json.loads(l)["prompt"] for l in _fh if l.strip()]
    texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for q in prompts]
    llm = LLM(model=a.model, tokenizer=a.tok, dtype="bfloat16", max_model_len=a.max_len, gpu_memory_utilization=0.88, seed=4)
    outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=4))
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"text": o.outputs[0].text}, ensure_ascii=False) + "\n" for o in outs)


if __name__ == "__main__":
    main()
