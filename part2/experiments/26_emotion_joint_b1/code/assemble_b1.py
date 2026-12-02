"""Listening folder for Joint B1 (team decision, 2026-11-30). Per sentence (sub-folders listening_set/ and emotion_set/):
    <spk>__0_enrollment_<lang>.wav            original enrollment
    <spk>__0b_enrollment_<lang>_denoised.wav  denoised enrollment (step 0; B1 and the final pipeline both use it)
    <spk>__1_final_pipeline.wav               our final pipeline (c3 ckpt-50000, joined prompt, bridge)
    <spk>__2_joint_b1_<tag>.wav               Joint B1, tag predicted from the text (neutral = plain OmniVoice)
text.txt: text, PREDICTED EMOTION (Gemma-4-31B router) and, for the new sentences, the emotion they were written for.
    python emotion_b1/assemble_b1.py <listen root>
"""
import csv
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2C = HERE.parent
B1A = P2C / "outputs" / "emotion_b1" / "audio"
FINAL = {"listening": P2C / "outputs" / "final_listen" / "audio", "emotion": P2C / "outputs" / "emotion_b1" / "final_audio"}


def main(dst):
    dst = Path(dst)
    items = json.loads((HERE / "work" / "items.json").read_text())
    tags = json.loads((HERE / "work" / "tags.json").read_text())
    n, miss = 0, []
    for it in items:
        sub = "listening_set" if it["set"] == "listening" else "emotion_set"
        name = (f"{it['tgt']}_{it['rank'] + 1:02d}__{it['id'].replace(':', '_')}" if it["set"] == "listening" else f"{it['tgt']}__{it['id']}")
        d = dst / sub / name
        d.mkdir(parents=True, exist_ok=True)
        p, lang, tag = f"{it['speaker']}__", it["enroll_lang"], tags[it["id"]]
        shutil.copy2(it["enroll"], d / f"{p}0_enrollment_{lang}.wav")
        shutil.copy2(it["enroll_clean"], d / f"{p}0b_enrollment_{lang}_denoised.wav")
        for src, out in ((FINAL[it["set"]] / f"{it['safe']}__clean.wav", f"{p}1_final_pipeline.wav"),
                         (B1A / f"{it['safe']}__b1.wav", f"{p}2_joint_b1_{tag}.wav")):
            if src.exists():
                shutil.copy2(src, d / out)
                n += 1
            else:
                miss.append(src.name)
        head = f"PREDICTED EMOTION (Gemma-4-31B router, used by Joint B1): {tag}\n"
        if it["intended"]:
            head += f"written to express: {it['intended']}\n"
        (d / "text.txt").write_text(head + f"\nnormalised text (what every system read):\n{it['text']}\n\nraw text:\n{it['raw']}\n")
    (dst / "README.txt").write_text(
        "JOINT B1 EMOTION TEST (team decision, 2026-11-30; not for Bhojpuri). Per sentence: original + denoised enrollment, our final "
        "pipeline (1_final_pipeline) and Joint B1 (2_joint_b1_<tag>): the emotion tag is predicted from the text by the "
        "a team member's Gemma-4-31B router (neutral / happy / angry / sad; neutral = plain OmniVoice, the package default), then "
        "Joint B1 synthesizes from its predicted prosody plan with the denoised enrollment as reference. Long texts are cut by "
        "our bridge (<= 10 s chunks) for both; both get the aligned smooth join v4. listening_set/ = the 40 listening "
        "sentences x 4 enrollees; emotion_set/ = 36 new sentences written for an emotion (3 per emotion x hi / ta / en) x 2 "
        "enrollees. text.txt names the predicted emotion (and the intended one for the new sentences).\n")
    print(f"{len(items)} items, {n} outputs copied, {len(miss)} missing" + (f": {miss[:4]}" if miss else ""))


if __name__ == "__main__":
    main(sys.argv[1])
