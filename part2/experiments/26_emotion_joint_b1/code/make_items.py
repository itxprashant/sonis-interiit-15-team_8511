"""Items for the Joint B1 emotion listening test (team decision, 2026-11-30 23:55; no Bhojpuri).
  A. the 40 listening sentences (outputs/gold_listen/items.json, group "longest"; hi / ta) x their 4 enrollees: same keys
     and seeds as the final listening folder, whose final-pipeline clips are reused.
  B. the 36 new emotional sentences (sentences_emotion.json; hi / ta / en, 3 per emotion) x 2 dev-set enrollees each
     (rotating over the 24 dev enrollees); the final pipeline is generated for them too (stage0_denoise shards listenE_*).
Per item: the bridge's chunks (train/pilots/longform.split_text, <= 10 s at punctuation) with the pause after each, and the
seed per chunk (common.seed_for(key) + i, as the final pipeline). Writes emotion_b1/work/{items,sentences}.json,
emotion_b1/work/b1_<k>.json (B1 shards) and stage0_denoise/work/shards/listenE_<k>.json.
    python emotion_b1/make_items.py
"""
import json
import sys
from pathlib import Path

P2C = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P2C))
from common import safe, seed_for  # noqa: E402
from train.pilots.longform import MAX_W, split_text  # noqa: E402

W = P2C / "emotion_b1" / "work"
DE = P2C / "stage0_denoise"


def main():
    W.mkdir(parents=True, exist_ok=True)
    dev = {Path(d["enroll"]).name: d for d in json.loads((P2C / "outputs/dev24/items.json").read_text())}
    gl = [it for it in json.loads((P2C / "outputs/gold_listen/items.json").read_text()) if it["group"] == "longest"]
    items = []
    for it in gl:
        items.append(dict(set="listening", key=it["key"], id=it["id"], rank=it["rank"], speaker=it["speaker"], tgt=it["tgt"],
                          enroll=it["enroll"], enroll_lang=it["enroll_lang"], enroll_text=it["enroll_text"],
                          text=it["norm"], raw=it["raw"], intended=""))
    enrollees = sorted({(d["speaker"], d["enroll"], d["enroll_text"], d["src"], d["gender"]) for d in dev.values()})
    new = json.loads((P2C / "emotion_b1" / "sentences_emotion.json").read_text())["items"]
    for n, s in enumerate(new):
        for j in range(2):
            spk, enr, etext, src, _ = enrollees[(2 * n + j * 13) % len(enrollees)]
            items.append(dict(set="emotion", key=f"emo|{s['id']}|{spk}", id=s["id"], rank=n, speaker=spk, tgt=s["tgt"],
                              enroll=enr, enroll_lang=src, enroll_text=etext, text=s["text"], raw=s["text"],
                              intended=s["intended"]))
    for it in items:
        it["enroll_clean"] = str(DE / "enroll_clean" / Path(it["enroll"]).name)
        assert Path(it["enroll_clean"]).exists(), it["enroll_clean"]
        ch = split_text(it["text"], MAX_W)
        it["chunks"] = [[c, p] for c, p in ch]
        it["seeds"] = [seed_for(it["key"]) + i for i in range(len(ch))]
        it["safe"] = safe(it["key"])
    (W / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    sents = {}
    for it in items:
        sents.setdefault(it["id"], dict(id=it["id"], tgt=it["tgt"], text=it["text"], intended=it["intended"], set=it["set"]))
    (W / "sentences.json").write_text(json.dumps(list(sents.values()), ensure_ascii=False, indent=1))
    nb = 16
    for k in range(nb):
        (W / f"b1_{k}.json").write_text(json.dumps(items[k::nb], ensure_ascii=False, indent=1))
    emo = [it for it in items if it["set"] == "emotion"]
    gender = {d["speaker"]: d["gender"] for d in dev.values()}
    ne = 6
    for k in range(ne):
        sh = [dict(key=it["key"], evalset="emotion", speaker=it["speaker"], gender=gender[it["speaker"]], src=it["enroll_lang"],
                   tgt=it["tgt"], enroll=it["enroll"], enroll_text=it["enroll_text"], enroll_clean=it["enroll_clean"],
                   text=it["text"], text_alt=it["text"]) for it in emo[k::ne]]
        (DE / "work" / "shards" / f"listenE_{k}.json").write_text(json.dumps(sh, ensure_ascii=False, indent=1))
    print(f"{len(items)} items ({len(gl)} listening + {len(emo)} emotion), {len(sents)} sentences to route, "
          f"{nb} B1 shards, {ne} final-pipeline shards; chunks per item: max {max(len(it['chunks']) for it in items)}")


if __name__ == "__main__":
    main()
