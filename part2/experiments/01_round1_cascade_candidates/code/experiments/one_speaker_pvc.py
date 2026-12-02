"""the test enrollee's enrollment through the prompt-side cascade (pvc_mix), as a system test.

Same enrollment, texts, seeds and settings as notebooks/part2_one_speaker_compare.ipynb on the L4, so the scores can be
compared with that run (ASSETS/test_enrollee/scores_l4.csv). Zero-shot is regenerated too, to separate environment
effects from the cascade. Outputs: OUTPUTS/one_speaker_pvc/.

Stages (env from jobs/env.sh):
  native    omni  rebuild the IndicTTS native clips and references (pipeline/native_refs.py)
  vcjobs    omni  pick the native voices by pitch, write the Seed-VC job list
  (pipeline/seedvc.py jobs, svc env)
  generate  omni  build the pvc_mix prompts, generate zero-shot and pvc_mix
  score     omni  WavLM-SV and Whisper-large-v3 CER, ECAPA via scoring/pair_sim.py, compare with the L4 run
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from common import (ASSETS, GAP, MALE_F0_MAX, MIX_NATIVE_MAX, MODELS, NATIVE_DIR, OUTPUTS, SR, cer,  # noqa: E402
                    load24, seed_for)
from scoring.pair_sim import PAIR_SIM  # noqa: E402

OUT = OUTPUTS / "one_speaker_pvc"
PVC = OUT / "pvc_prompts"
ENROLL = ASSETS / "test_enrollee" / "enroll.wav"
SYSTEMS = ["zeroshot", "pvc_mix"]
ENROLL_TEXT = ("From a theoretical viewpoint, probably approximately correct learning provides a mathematical "
               "and statistical framework for describing machine learning. Most traditional machine learning "
               "and deep learning algorithms can be described as empirical risk minimisation under this framework.")
TEXTS = {
    "hi": [
        "सैद्धांतिक दृष्टिकोण से, प्रोबेबली अप्रॉक्सिमेटली करेक्ट लर्निंग, मशीन लर्निंग का वर्णन करने के लिए एक गणितीय और सांख्यिकीय ढांचा प्रदान करती है।",
        "अधिकांश पारंपरिक मशीन लर्निंग और डीप लर्निंग एल्गोरिदम को इस ढांचे के अंतर्गत अनुभवजन्य जोखिम न्यूनीकरण के रूप में समझा जा सकता है।",
        "नमस्ते, मेरा नाम राहुल है और आज मैं आपको इस परियोजना के बारे में बताऊँगा।",
        "कल सुबह की बैठक दस बजे शुरू होगी, कृपया समय पर पहुँचें।",
        "बारिश के बाद पूरे शहर की सड़कों पर ठंडी हवा चलने लगी।",
    ],
    "ta": [
        "கோட்பாட்டு நோக்கில், நிகழ்தகவு ரீதியாக தோராயமாகச் சரியான கற்றல், இயந்திரக் கற்றலை விவரிப்பதற்கான ஒரு கணித மற்றும் புள்ளியியல் கட்டமைப்பை வழங்குகிறது.",
        "பெரும்பாலான பாரம்பரிய இயந்திரக் கற்றல் மற்றும் ஆழ்ந்த கற்றல் வழிமுறைகளை, இந்தக் கட்டமைப்பின் கீழ் அனுபவ இடர் குறைப்பு என்று விவரிக்கலாம்.",
        "வணக்கம், என் பெயர் ராகுல், இன்று இந்தத் திட்டத்தைப் பற்றி உங்களுக்குச் சொல்லப் போகிறேன்.",
        "நாளை காலை கூட்டம் பத்து மணிக்குத் தொடங்கும், தயவுசெய்து நேரத்துக்கு வாருங்கள்.",
        "மழை பெய்த பிறகு நகரம் முழுவதும் குளிர்ந்த காற்று வீசத் தொடங்கியது.",
    ],
}
ITEMS = [{"key": f"{lang}_{i:02d}", "lang": lang, "text": t}
         for lang, texts in TEXTS.items() for i, t in enumerate(texts)]


def stage_native():
    from pipeline import native_refs
    native_refs.main()


def stage_vcjobs():
    wav = load24(ENROLL)
    f0, voiced, _ = librosa.pyin(librosa.resample(wav, orig_sr=SR, target_sr=16000), fmin=60, fmax=400, sr=16000)
    gender = "male" if float(np.nanmedian(f0[voiced])) < MALE_F0_MAX else "female"
    native_ref = json.loads((NATIVE_DIR / "native_ref.json").read_text())
    clips = {c["id"]: c for c in json.loads((NATIVE_DIR / "clips.json").read_text())}
    (PVC / "clips").mkdir(parents=True, exist_ok=True)
    jobs, prompts = [], {}
    for lang in TEXTS:
        ref = native_ref[f"{lang}_{gender}"]
        mix_ids, total = [], 0.0
        for cid in ref["ids"]:
            if mix_ids and total + clips[cid]["duration"] > MIX_NATIVE_MAX:
                break
            mix_ids.append(cid)
            total += clips[cid]["duration"]
        for cid in mix_ids:
            jobs.append({"src": clips[cid]["path"], "ref": str(ENROLL), "out": str(PVC / "clips" / f"{lang}_{cid}.wav")})
        prompts[lang] = {"lang": lang, "artist": ref["artist"], "native_path": ref["path"], "mix_ids": mix_ids,
                         "mixnat": str(PVC / f"{lang}_mixnat.wav"), "mix": str(PVC / f"{lang}_mix.wav"),
                         "mix_text": ENROLL_TEXT + " " + " ".join(clips[i]["text"].strip() for i in mix_ids)}
    (PVC / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
    (PVC / "pvc_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1))
    print(f"enrollment {len(wav) / SR:.1f} s, native voices: {gender}; {len(jobs)} conversions")


def stage_generate():
    import torch
    from omnivoice import OmniVoice

    prompts = json.loads((PVC / "pvc_prompts.json").read_text())
    for p in prompts.values():
        parts = []
        for cid in p["mix_ids"]:
            parts += [load24(PVC / "clips" / f"{p['lang']}_{cid}.wav"), GAP]
        mixnat = np.concatenate(parts[:-1])
        sf.write(p["mixnat"], mixnat, SR, subtype="PCM_16")
        sf.write(p["mix"], np.concatenate([load24(ENROLL), GAP, mixnat]), SR, subtype="PCM_16")
        print(f"{p['lang']}: pvc_mix prompt {sf.info(p['mix']).duration:.1f} s ({p['mix_ids']})")

    model = OmniVoice.from_pretrained(str(MODELS / "omnivoice"), device_map="cuda", dtype=torch.float16,
                                      load_asr=False)
    cache = {}
    for system in SYSTEMS:
        (OUT / system).mkdir(parents=True, exist_ok=True)
    for it in ITEMS:
        for system in SYSTEMS:
            path = OUT / system / f"{it['key']}.wav"
            if path.exists():
                continue
            if system == "zeroshot":
                audio_path, text = str(ENROLL), ENROLL_TEXT
            else:
                audio_path, text = prompts[it["lang"]]["mix"], prompts[it["lang"]]["mix_text"]
            if audio_path not in cache:
                cache[audio_path] = model.create_voice_clone_prompt(ref_audio=audio_path, ref_text=text)
            torch.manual_seed(seed_for(it["key"]))
            audio = model.generate(text=it["text"], language=it["lang"], voice_clone_prompt=cache[audio_path],
                                   denoise=True, num_step=32)
            sf.write(path, audio[0], SR)
            print("generated", system, it["key"], flush=True)


def stage_score():
    import pandas as pd
    import torch

    from scoring.models import Speaker, Whisper

    asr, spk = Whisper(), Speaker(ecapa=False)
    prompts = json.loads((PVC / "pvc_prompts.json").read_text())
    rows = []
    for it in ITEMS:
        for system in SYSTEMS:
            path = OUT / system / f"{it['key']}.wav"
            hyp = asr(path, it["lang"])
            rows.append({"key": it["key"], "lang": it["lang"], "system": system, "sim": spk.sim(path, ENROLL)[1],
                         "cer": cer(it["text"], hyp), "dur": sf.info(str(path)).duration, "hyp": hyp,
                         "text": it["text"]})
    scores = pd.DataFrame(rows)
    del asr, spk
    torch.cuda.empty_cache()

    pairs = []
    for it in ITEMS:
        for system in SYSTEMS:
            out = str(OUT / system / f"{it['key']}.wav")
            pairs += [{"id": f"{system}::{it['key']}::enroll", "a": out, "b": str(ENROLL)},
                      {"id": f"{system}::{it['key']}::nat", "a": out, "b": prompts[it["lang"]]["native_path"]}]
    for p in prompts.values():
        pairs.append({"id": f"prompt::{p['lang']}::mixnat", "a": p["mixnat"], "b": str(ENROLL)})
    (OUT / "pairs.json").write_text(json.dumps(pairs, indent=1))
    subprocess.run([sys.executable, str(PAIR_SIM), str(OUT / "pairs.json"), str(OUT / "pair_sim.csv")], check=True)
    ps = pd.read_csv(OUT / "pair_sim.csv")
    ps[["kind", "a", "b"]] = ps["id"].str.split("::", expand=True)
    print("converted native clips, ECAPA to the enrollment:",
          ps[ps.kind == "prompt"].set_index("a")["ecapa"].round(3).to_dict())
    ec = ps[ps.kind != "prompt"].pivot_table(index=["kind", "a"], columns="b", values="ecapa").reset_index()
    ec.columns = ["system", "key", "ecapa", "ecapa_nat"]
    scores = scores.merge(ec, on=["system", "key"])
    scores.to_csv(OUT / "scores.csv", index=False)

    cols = ["sim", "ecapa", "ecapa_nat", "cer"]
    here = scores.groupby("system")[cols].mean()
    l4 = pd.read_csv(ASSETS / "test_enrollee" / "scores_l4.csv").groupby("system")[cols].mean().reindex(SYSTEMS)
    table = pd.concat({"cluster": here, "l4": l4}, axis=1).swaplevel(axis=1).sort_index(axis=1)
    print("\nMean over 10 items, cluster against the L4 run (same texts and seeds):")
    print(table.round(3).to_string())
    per = scores.pivot_table(index="key", columns="system", values="cer").join(
        pd.read_csv(ASSETS / "test_enrollee" / "scores_l4.csv").pivot_table(index="key", columns="system", values="cer")[SYSTEMS],
        rsuffix="_l4")
    print("\nCER per item:")
    print(per.round(3).to_string())
    table.to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    {"native": stage_native, "vcjobs": stage_vcjobs, "generate": stage_generate, "score": stage_score}[sys.argv[1]]()
