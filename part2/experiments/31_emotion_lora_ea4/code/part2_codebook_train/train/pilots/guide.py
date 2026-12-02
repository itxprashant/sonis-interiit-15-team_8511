"""Inference pilots A and B (user-approved plan, 2026-11-29).

A. Separate guidance per reference ("guide4"): four rows decoded together on OmniVoice's masked iterative decoder,
   sharing one partially decoded target (as blend_listen.dual_generate):
     E = enrollment prompt + text, D = converted-donor prompt + text, X = text only (no prompt), U = unconditional
   log p = U + w_text (X - U) + w_voice (E - X) + w_donor (D - X)     (all log-softmax; renormalised)
   Equivalences: w_text 3, w_voice 3, w_donor 0 = OmniVoice's own CFG (scale 2) on the enrollment = zero-shot;
   w_text 3, w_voice 1.5, w_donor 1.5 = the current blend 0.5. donor_frac < 1 applies the donor term only in the
   first donor_frac of the decoding steps (pronunciation / prosody early, timbre left to the enrollment late).
B. Adapter blend-back: LoRA scaling multiplied by beta before merging (0 = base OmniVoice, 1 = the trained adapter);
   the deep language prompts' additive terms (layers >= 1) are scaled by beta too, their layer-0 embeddings kept; at
   beta = 0 the prompts are off entirely (exactly the base model).
"""
import math
from pathlib import Path


def load_model_beta(ckpt, beta):
    import torch
    from omnivoice import OmniVoice
    from common import MODELS
    model = OmniVoice.from_pretrained(str(MODELS / "omnivoice"), device_map="cuda", dtype=torch.float16,
                                      load_asr=False)
    if not ckpt or beta == 0:
        return model
    ckpt = Path(ckpt)
    from peft import PeftModel
    pm = PeftModel.from_pretrained(model.llm, str(ckpt / "adapter"))
    n = 0
    for _, m in pm.named_modules():
        if hasattr(m, "scaling") and isinstance(m.scaling, dict):
            for k in m.scaling:
                m.scaling[k] *= beta
            n += 1
    print(f"adapter blend-back: beta {beta} on {n} LoRA modules", flush=True)
    model.llm = pm.merge_and_unload()
    if (ckpt / "prompts").exists():
        from train.omnivoice.prompts import LanguagePrompts, install
        p = LanguagePrompts.load(ckpt / "prompts", model)
        with torch.no_grad():
            p.P[:, 1:] *= beta
        install(model, p)
    return model


def quad_generate(model, text, lang, vcp_e, vcp_d, w_text=3.0, w_voice=1.5, w_donor=1.5, donor_frac=1.0,
                  num_step=32, speed=1.0):
    """speed (2026-11-29, controllable-delivery analysis): target length = estimated length / speed, as OmniVoice's
    own `speed` argument; 1.0 (default) = unchanged behaviour."""
    import torch
    import torch.nn.functional as F
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig, _filter_top_k, _get_time_steps, _gumbel_sample
    cfg = OmniVoiceGenerationConfig.from_dict({"num_step": num_step, "denoise": True})
    use_d = w_donor != 0 and vcp_d is not None
    te = model._preprocess_all(text=[text], language=[lang], voice_clone_prompt=[vcp_e])
    T = te.target_lens[0]
    if use_d:
        td = model._preprocess_all(text=[text], language=[lang], voice_clone_prompt=[vcp_d])
        T = (T + td.target_lens[0]) / 2
    T = int(round(T / float(speed)))
    rows = [model._prepare_inference_inputs(te.texts[0], T, te.ref_texts[0], te.ref_audio_tokens[0], te.langs[0],
                                            te.instructs[0], cfg.denoise)]
    if use_d:
        rows.append(model._prepare_inference_inputs(td.texts[0], T, td.ref_texts[0], td.ref_audio_tokens[0],
                                                    td.langs[0], td.instructs[0], cfg.denoise))
    rows.append(model._prepare_inference_inputs(te.texts[0], T, None, None, te.langs[0], te.instructs[0],
                                                cfg.denoise))                                 # X: text only
    C, mask_id, dev = model.config.num_audio_codebook, model.config.audio_mask_id, model.device
    lens = [r["input_ids"].size(2) for r in rows] + [T]                                      # + U: target only
    R, L = len(lens), max(lens)
    ids = torch.full((R, C, L), mask_id, dtype=torch.long, device=dev)
    am = torch.zeros((R, L), dtype=torch.bool, device=dev)
    att = torch.zeros((R, 1, L, L), dtype=torch.bool, device=dev)
    for r, inp in enumerate(rows):
        ids[r, :, :lens[r]] = inp["input_ids"]
        am[r, :lens[r]] = inp["audio_mask"]
        att[r, :, :lens[r], :lens[r]] = True
    ids[R - 1, :, :T] = rows[0]["input_ids"][..., -T:]
    am[R - 1, :T] = rows[0]["audio_mask"][..., -T:]
    att[R - 1, :, :T, :T] = True
    for r in range(R):
        if L > lens[r]:
            d = torch.arange(lens[r], L, device=dev)
            att[r, :, d, d] = True
    tokens = torch.full((1, C, T), mask_id, dtype=torch.long, device=dev)
    ts = _get_time_steps(t_start=0.0, t_end=1.0, num_step=cfg.num_step, t_shift=cfg.t_shift).tolist()
    total, rem, sched = T * C, T * C, []
    for s in range(cfg.num_step):
        n = rem if s == cfg.num_step - 1 else min(math.ceil(total * (ts[s + 1] - ts[s])), rem)
        sched.append(int(n))
        rem -= int(n)
    layer_ids = torch.arange(C, device=dev).view(1, -1, 1)
    iE, iD, iX, iU = 0, (1 if use_d else None), R - 2, R - 1
    for s in range(cfg.num_step):
        k = sched[s]
        lg = model(input_ids=ids, audio_mask=am, attention_mask=att).logits.to(torch.float32)

        def lp(i):
            return F.log_softmax(lg[i:i + 1, :, lens[i] - T:lens[i], :], -1)
        E, X = lp(iE), lp(iX)
        U = F.log_softmax(lg[iU:iU + 1, :, :T, :], -1)
        z = U + w_text * (X - U) + w_voice * (E - X)
        if use_d and s < donor_frac * cfg.num_step:
            z = z + w_donor * (lp(iD) - X)
        logp = F.log_softmax(z, -1)
        logp[..., mask_id] = -float("inf")
        if cfg.class_temperature > 0.0:
            pred = _gumbel_sample(_filter_top_k(logp, ratio=0.1), cfg.class_temperature).argmax(-1)
        else:
            pred = logp.argmax(-1)
        scores = logp.max(-1)[0] - layer_ids * cfg.layer_penalty_factor
        if cfg.position_temperature > 0.0:
            scores = _gumbel_sample(scores, cfg.position_temperature)
        if k <= 0:
            continue
        scores.masked_fill_(tokens != mask_id, -float("inf"))
        _, idx = torch.topk(scores.flatten(), k)
        flat = tokens.flatten()
        flat[idx] = pred.flatten()[idx]
        tokens.copy_(flat.view_as(tokens))
        for r in range(R - 1):
            ids[r:r + 1, :, lens[r] - T:lens[r]] = tokens
        ids[iU:iU + 1, :, :T] = tokens
    return model._decode_and_post_process(tokens[0], te.ref_rms[0], cfg)
