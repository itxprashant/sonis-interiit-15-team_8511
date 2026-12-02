"""Ask the live vLLM server to tokenize Tamil, Hindi and spaces and give them back: a tokenizer that drops them must stop
the job before any completion is cached.    python eval/jobs/check_tokenizer.py http://127.0.0.1:PORT"""
import json
import sys
import urllib.request

TEXT = "Honda ஜப்பானுக்கு 2024 सीट hello world"


def post(path, **body):
    req = urllib.request.Request(sys.argv[1] + path, data=json.dumps(dict(model="sarvam-m", **body)).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r: return json.loads(r.read())


tokens = post("/tokenize", prompt=TEXT, add_special_tokens=False)["tokens"]
back = post("/detokenize", tokens=tokens)["prompt"]
print(f"tokenizer check: {len(tokens)} tokens -> {back!r}")
if back.strip() != TEXT: sys.exit(1)
chat = post("/tokenize", messages=[{"role": "user", "content": TEXT}], chat_template_kwargs={"enable_thinking": False})["tokens"]
seen = post("/detokenize", tokens=chat)["prompt"]                # what the model is really given: the chat template around the text
print(f"chat check: {len(chat)} tokens -> {seen[-80:]!r}")
sys.exit(TEXT not in seen)
