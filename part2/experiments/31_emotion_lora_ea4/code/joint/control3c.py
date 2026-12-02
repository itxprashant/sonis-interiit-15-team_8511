"""Branch B conditioner: the version-3 conditioner with the emotion tag ALSO added at every target audio frame (28 November 2026).

In versions 2 and 3 the tag vector is added at ONE token (the language-end marker) while the pitch / loudness plan is added at every
target frame; the tag is a much weaker path. Here each emotion also owns a second vector, frame_tag, added at every target frame
(like the plan, and also when there is no plan), so a tag-only clip is conditioned at every frame. The marker tag is kept.
FRAME_TAG_NORM (env, default 1.0) sets the starting size of frame_tag; the plan's residual is about 1.6, the embeddings about 4.3.
"""

import os
import types

import torch
from torch import nn

from frame_tts3 import EMOTIONS, Control as Control3

FRAME_TAG_NORM = float(os.environ.get("FRAME_TAG_NORM", "1.0"))


class Control(Control3):
    def __init__(self, width, joint=True):
        super().__init__(width, joint)
        torch.manual_seed(20261130)
        t = torch.randn(len(EMOTIONS), width)
        t = t / t.norm(dim=1, keepdim=True) * FRAME_TAG_NORM
        t[0] = 0
        self.frame_tag = nn.Parameter(t)
        if os.environ.get("NO_FRAME_TAG") == "1":                 # capacity-only control: no frame-level tag (zero, frozen)
            self.frame_tag.data.zero_()
            self.frame_tag.requires_grad_(False)
        self.count = None

    def tags(self):
        return [self.label, self.frame_tag]

    def attach(self, net):
        original_embed = net._prepare_embed_inputs
        original_prep = net._prepare_inference_inputs
        marker = net.text_tokenizer.convert_tokens_to_ids("<|lang_end|>")

        def prepare(_, text, num_target_tokens, *args, **kwargs):
            self.count = num_target_tokens
            self.curve = self.provider(num_target_tokens) if self.provider is not None else None
            return original_prep(text, num_target_tokens, *args, **kwargs)

        def embed(_, input_ids, audio_mask):
            result = original_embed(input_ids, audio_mask)
            tag = (input_ids[:, 0] == marker) & ~audio_mask
            if self.emotion:
                result = result + tag.unsqueeze(-1) * self.label[self.emotion].to(result.dtype)
            plan = self.curve
            use_frame = bool(self.emotion) and self.count is not None
            if not plan and not use_frame:
                return result
            conditional = tag.any(1).nonzero(as_tuple=True)[0]
            if len(conditional) != 1:
                raise RuntimeError(f"Expected one conditional utterance, found {len(conditional)}")
            idx = int(conditional[0])
            if plan:
                count = len(plan.pitch) if plan.pitch is not None else len(plan.loud)
            else:
                count = self.count
            positions = audio_mask[idx].nonzero(as_tuple=True)[0][-count:]
            if len(positions) != count:
                raise RuntimeError("Conditioning frames do not fit the target audio slots")
            residual = 0
            if plan and plan.pitch is not None:
                c = torch.as_tensor(plan.pitch, device=result.device, dtype=torch.float32)
                f, v = c.unbind(1)
                velocity = torch.cat((f[:1] * 0, (f[1:] - f[:-1]) * v[1:] * v[:-1]))
                residual = residual + self.pitch(torch.stack((f / 8, v, velocity / 4, torch.ones_like(v)), 1))
            if plan and plan.loud is not None:
                if self.loud is None:
                    raise RuntimeError("This conditioner has no loudness projection")
                l = torch.as_tensor(plan.loud, device=result.device, dtype=torch.float32)
                # A learned plan supplies a scalar tensor; expansion preserves its gradient.
                t = torch.as_tensor(plan.tilt, dtype=l.dtype, device=l.device).expand_as(l)
                residual = residual + self.loud(torch.stack((l / 6, t / 6, torch.ones_like(l)), 1))
            if use_frame:
                residual = residual + self.frame_tag[self.emotion].float()          # broadcast over the frames
            output = result.clone()
            output[idx, positions] = output[idx, positions] + residual.to(result.dtype)
            return output

        net._prepare_inference_inputs = types.MethodType(prepare, net)
        net._prepare_embed_inputs = types.MethodType(embed, net)
