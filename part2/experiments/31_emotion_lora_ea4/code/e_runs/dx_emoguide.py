"""Emotion guidance at generation time (30 Nov 2026). OmniVoice already pushes each decoding step away from a text-free pass
(text guidance). This adds a second push: at every step the conditional row is also run with the NEUTRAL tag (same text, enrollment and
plan), and the requested-emotion log-probabilities are moved further from the neutral ones:
    log p  <-  log p(emotion) + g * (log p(emotion) - log p(neutral))
g = 0 is the normal model. No training; works on any checkpoint whose tag is applied by the control3c conditioner.
"""
import types

import torch
import torch.nn.functional as F


def attach(model, strength):
    net, ctrl = model.net, model.ctrl
    original = net.forward
    model.guide_strength = strength

    def forward(self, *args, **kw):
        out = original(*args, **kw)
        g = model.guide_strength
        if not g or not ctrl.emotion or kw.get("labels") is not None or "input_ids" not in kw:
            return out
        ids = kw["input_ids"]
        n = ids.shape[0] // 2                                  # rows 0..n-1 conditional, n..2n-1 text-free
        emotion = ctrl.emotion
        ctrl.emotion = 0
        try:
            neutral = original(input_ids=ids[:n], audio_mask=kw["audio_mask"][:n], attention_mask=kw["attention_mask"][:n]).logits
        finally:
            ctrl.emotion = emotion
        lc = F.log_softmax(out.logits[:n].float(), dim=-1)
        ln = F.log_softmax(neutral.float(), dim=-1)
        logits = out.logits.float().clone()
        delta = g * (lc - ln)
        layers = getattr(model, "guide_layers", None)             # None = all 8 codebooks; else only these (coarse layers carry prosody)
        if layers is not None:
            keep = torch.zeros(1, lc.shape[1], 1, 1, device=lc.device)
            keep[:, list(layers)] = 1.
            delta = delta * keep
        logits[:n] = lc + delta
        out.logits = logits
        return out

    net.forward = types.MethodType(forward, net)
    return model
