"""Token-domain GOP loss for OmniVoice training (the runs a_gop, c3_strong_long, r4_c3_clean).

For every packed sample that has text (drop-cond samples have none), the frozen letter recogniser
(src.training.gop.token_asr) reads the sample's whole audio region: the given tokens where they are visible and
OmniVoice's predictions where they are masked, straight-through (forward: the argmax token, so the recogniser sees
ordinary hard tokens; backward: the softmax). With LL(y) = -CTC(log-probs, y) for the sample's full text y (prompt text
+ target text, matching prompt audio + target audio), the loss per sample is

    L = CTC(y) / |y|  +  mean_{i in K sampled letters} log(1 + sum_{r in R rivals} exp(clip(LL(y[i->r]) - LL(y), 50)))

i.e. a plain intelligibility term plus a GOP term: each sampled letter must be more likely than R same-script
substitutes at the same place (the GOP of the team's Part 4 evaluator, part4/ in this repo, is the log-likelihood
ratio of the intended sound vs its rivals; the softplus form is a smooth -log sigmoid(GOP)). K = 6 letters, R = 4 rivals per sample. Total loss = audio CE +
weight * mean_samples(L), weight 0.1, active from step `start` (1000 = end of warmup).

Data plumbing: the sample processor adds `gop_y` (letter ids of the sample's text) and the packing collator adds
`gop_targets` / `gop_lens` (per packed sample, 0 = no text). Both are popped from the batch before model(**batch).
"""
import random

import torch
import torch.nn.functional as F


def patch_data_pipeline(builder, vocab_chars):
    """Wrap the (already prompt-patched) processor and the packing collator so the letters travel with each sample."""
    from src.training.gop.token_asr import Vocab
    vocab = Vocab(vocab_chars)
    proc_cls = builder.OmniVoiceSampleProcessor
    base_coll = builder.PackingDataCollator

    class GopProcessor(proc_cls):
        def __call__(self, sample):
            out = super().__call__(sample)
            has_text = not bool(out["audio_mask"].all())          # drop-cond samples are audio only
            y = vocab.encode(sample["label"]["text"]) if has_text else []
            out["gop_y"] = torch.tensor(y, dtype=torch.long)
            return out

    class GopCollator(base_coll):
        def __call__(self, processed_samples):
            out = super().__call__(processed_samples)
            ys = [s["gop_y"] for s in processed_samples]
            out["gop_targets"] = torch.cat(ys) if ys else torch.zeros(0, dtype=torch.long)
            out["gop_lens"] = torch.tensor([len(y) for y in ys], dtype=torch.long)
            return out

    builder.OmniVoiceSampleProcessor = GopProcessor
    builder.PackingDataCollator = GopCollator
    return GopProcessor


class GopLoss:
    def __init__(self, asr, vocab, mask_id, k_letters=6, n_rivals=4, clip=50.0, seed=0):
        self.asr, self.vocab, self.mask_id = asr, vocab, mask_id
        self.k, self.r, self.clip = k_letters, n_rivals, clip
        self.rng = random.Random(seed)
        by_script = {}
        for i, s in enumerate(vocab.script):
            if i and s not in (None, "space"):
                by_script.setdefault(s, []).append(i)
        self.rivals = {i: [j for j in by_script.get(vocab.script[i], []) if j != i] for i in range(1, len(vocab))}

    def __call__(self, batch, logits):
        """batch: the packed batch (input_ids [1, C, L], audio_mask, document_ids, gop_targets, gop_lens);
        logits [1, C, L, V] of this step. Returns (loss, stats) or (None, stats) when no sample has text."""
        ids, am, doc = batch["input_ids"][0], batch["audio_mask"][0], batch["document_ids"][0]
        lens_y = batch["gop_lens"].tolist()
        ys = torch.split(batch["gop_targets"], lens_y)
        spans, targets = [], []
        for i, ly in enumerate(lens_y):
            if ly < 2:
                continue
            pos = ((doc == i) & am).nonzero().flatten()
            if pos.numel() < 4 or pos.numel() * 2 < ly:          # CTC needs >= 1 frame per letter (x2 upsampling)
                continue
            spans.append(pos)
            targets.append(ys[i])
        if not spans:
            return None, {"gop_n": 0}
        V = logits.shape[-1]
        probs = []
        for pos in spans:
            tok = ids[:, pos]                                       # [C, T] (mask_id where masked)
            lg = logits[0][:, pos, :].float()                       # [C, T, V]
            lg[..., self.mask_id] = -1e4                            # never predict the mask id
            p = lg.softmax(-1)
            hard = F.one_hot(p.argmax(-1), V).to(p.dtype)
            st = hard + p - p.detach()                              # straight-through
            given = F.one_hot(tok.clamp(max=V - 1), V).to(p.dtype)
            masked = (tok == self.mask_id)[..., None]
            probs.append(torch.where(masked, st, given))
        T = max(p.shape[1] for p in probs)
        x = torch.stack([F.pad(p, (0, 0, 0, T - p.shape[1])) for p in probs])        # [N, C, T, V]
        lens = torch.tensor([p.shape[1] for p in probs], device=x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp, ol = self.asr(self.asr.embed_probs(x), lens)
        lp = lp.float().transpose(0, 1)                             # [T', N, n_out]
        # intended sequences
        tl = torch.tensor([len(y) for y in targets], device=x.device)
        ll = -F.ctc_loss(lp, torch.cat(targets).to(x.device), ol, tl, reduction="none", zero_infinity=True)
        ctc_term = (-ll / tl).mean()
        # rival sequences: K letters x R same-script substitutes per sample
        var_t, var_l, var_b, var_g = [], [], [], []
        for b, y in enumerate(targets):
            yl = y.tolist()
            cand = [i for i, c in enumerate(yl) if self.rivals.get(c)]
            for g, i in enumerate(self.rng.sample(cand, min(self.k, len(cand)))):
                for r in self.rng.sample(self.rivals[yl[i]], min(self.r, len(self.rivals[yl[i]]))):
                    v = yl[:]
                    v[i] = r
                    var_t += v
                    var_l.append(len(v))
                    var_b.append(b)
                    var_g.append(b * self.k + g)
        if var_l:
            vb = torch.tensor(var_b, device=x.device)
            llr = -F.ctc_loss(lp[:, vb], torch.tensor(var_t, device=x.device), ol[vb],
                              torch.tensor(var_l, device=x.device), reduction="none", zero_infinity=True)
            d = (llr - ll[vb]).clamp(-self.clip, self.clip)
            g = torch.tensor(var_g, device=x.device)
            uniq, inv = torch.unique(g, return_inverse=True)
            # per sampled letter: log(1 + sum_r exp(d_r)) = softplus(logsumexp_r d_r)
            m = torch.full((len(uniq),), -float("inf"), device=x.device).scatter_reduce(0, inv, d, "amax")
            s = torch.zeros(len(uniq), device=x.device).index_add(0, inv, (d - m[inv]).exp())
            lse = m + s.log()
            gop_term = F.softplus(lse).mean()
            gop_mean = (-lse).mean().item()                         # higher = intended letters more likely
        else:
            gop_term = torch.zeros((), device=x.device)
            gop_mean = float("nan")
        loss = ctc_term + gop_term
        return loss, {"gop_n": len(targets), "gop_ctc": ctc_term.item(), "gop_rival": gop_term.item(),
                      "gop_score": gop_mean}
