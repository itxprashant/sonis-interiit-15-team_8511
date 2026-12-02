"""Emotion tag per sentence with the a team member's exact router (B1 package pipeline.route: Gemma-4-31B-it via vLLM, one
constrained token A/B/C/D = neutral/happy/angry/sad, the package's router_prompt.txt unchanged). Needs B1_ROUTER_URL.
    python emotion_b1/route_tags.py   -> emotion_b1/work/tags.json  {sentence id: tag}
"""
import json
import os
import sys
from pathlib import Path

B1 = Path(os.environ.get("B1_FOLDER", "${B1_FOLDER}"))
sys.path.insert(0, str(B1))
import pipeline as P  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    url = os.environ["B1_ROUTER_URL"]
    sents = json.loads((HERE / "work" / "sentences.json").read_text())
    out = HERE / "work" / "tags.json"
    tags = json.loads(out.read_text()) if out.exists() else {}
    for s in sents:
        if s["id"] not in tags:
            tags[s["id"]] = P.route(s["text"], s["tgt"], url, "gemma31")
            print(s["id"], s["tgt"], tags[s["id"]], f"(intended {s['intended'] or '-'})", flush=True)
            out.write_text(json.dumps(tags, ensure_ascii=False, indent=1))
    from collections import Counter
    print("tags:", dict(Counter(tags.values())), f"({len(tags)} sentences)")
    em = [s for s in sents if s["intended"]]
    print(f"new emotional sentences: router = intended for {sum(tags[s['id']] == s['intended'] for s in em)} / {len(em)}")


if __name__ == "__main__":
    main()
