"""Add the predicted emotion (Gemma-4-31B router, emotion_b1/work/tags.json) as the first line of text.txt in every sentence
folder of a listening folder built from the gold listening set (folder name <tgt>_<rank+1>__<safe(id)>), team decision 2026-12-01.
Idempotent (an existing line is replaced). Bhojpuri folders are not tagged (B1 is not used for Bhojpuri).
    python emotion_b1/add_emotion_to_listen.py <listen root>
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2C = HERE.parent
sys.path.insert(0, str(P2C))
from common import safe  # noqa: E402

TAG = "PREDICTED EMOTION (Gemma-4-31B router, text only): "


def main(root):
    tags = json.loads((HERE / "work" / "tags.json").read_text())
    its = [it for it in json.loads((P2C / "outputs/gold_listen/items.json").read_text()) if it["group"] == "longest"]
    name2id = {f"{it['tgt']}_{it['rank'] + 1:02d}__{safe(it['id'])}": it["id"] for it in its}
    n = miss = 0
    for t in Path(root).rglob("text.txt"):
        sid = name2id.get(t.parent.name)
        if sid is None or sid not in tags:
            miss += 1
            continue
        lines = [l for l in t.read_text().split("\n") if not l.startswith(TAG)]
        t.write_text(TAG + tags[sid] + "\n" + "\n".join(lines))
        n += 1
    print(f"{root}: emotion added to {n} text.txt files ({miss} folders without a tag)")


if __name__ == "__main__":
    main(sys.argv[1])
