"""The linear-chain CRF every MuRIL tagger here uses (V1/V2 ``muril.py``, m_ind ``mind.py``, final_v7 ``v7.py`` and its trainer).

One class for the three copies that were kept apart: ``nll`` (training loss; was in ``experiments/two_level/train.py``), ``decode``
(Viterbi) and ``marginals`` (forward-backward; was in ``muril.py``). The parameters (``trans``, ``start``, ``end``, zeros at init) are
what every checkpoint stores under ``crf.``.
"""
from __future__ import annotations

import torch
from torch import nn


class CRF(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.trans = nn.Parameter(torch.zeros(k, k)); self.start = nn.Parameter(torch.zeros(k)); self.end = nn.Parameter(torch.zeros(k))

    def nll(self, em, y, mask):
        _B, T, _K = em.shape
        mf = mask.float()
        score = self.start[y[:, 0]] + em[:, 0].gather(1, y[:, :1]).squeeze(1)
        for t in range(1, T):
            s = self.trans[y[:, t - 1], y[:, t]] + em[:, t].gather(1, y[:, t:t + 1]).squeeze(1)
            score = score + s * mf[:, t]
        last = y.gather(1, (mask.sum(1) - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
        score = score + self.end[last]
        alpha = self.start + em[:, 0]
        for t in range(1, T):
            a = torch.logsumexp(alpha.unsqueeze(2) + self.trans.unsqueeze(0), 1) + em[:, t]
            alpha = torch.where(mask[:, t:t + 1], a, alpha)
        logz = torch.logsumexp(alpha + self.end, 1)
        return (logz - score).mean()

    def decode(self, em, mask):
        if em.is_cuda and em.size(0) <= 8:
            em = em.detach().cpu()
            mask = mask.detach().cpu()
            start = self.start.detach().cpu()
            end = self.end.detach().cpu()
            trans = self.trans.detach().cpu()
        else:
            start, end, trans = self.start, self.end, self.trans
        B, T, K = em.shape
        if T == 0:
            return [[] for _ in range(B)]
        score = start + em[:, 0]; back = []
        for t in range(1, T):
            best, idx = (score.unsqueeze(2) + trans.unsqueeze(0)).max(1)
            score = torch.where(mask[:, t:t + 1], best + em[:, t], score)
            back.append(torch.where(mask[:, t:t + 1], idx, torch.arange(K, device=em.device).expand(B, K)))
        score = score + end
        out, lens = [], mask.sum(1).tolist()
        last = score.argmax(1).tolist()                              # the backpointers go to the host once, not one read per word
        bp = torch.stack(back, 1).tolist() if back else [[] for _ in range(B)]   # [B][T-1][K]
        for b in range(B):
            best = last[b]; path = [best]; rows = bp[b]
            for t in range(T - 2, -1, -1):
                best = rows[t][best]; path.append(best)
            path.reverse(); out.append(path[:lens[b]])
        return out

    def marginals(self, em, mask):
        """p(label_t = k | sentence) by forward-backward, (B, T, K); rows past a sequence's end are meaningless."""
        B, T, K = em.shape
        tr = self.trans.unsqueeze(0)
        alpha = [self.start + em[:, 0]]
        for t in range(1, T):
            a = torch.logsumexp(alpha[-1].unsqueeze(2) + tr, 1) + em[:, t]
            alpha.append(torch.where(mask[:, t:t + 1], a, alpha[-1]))
        beta = [None] * T
        beta[T - 1] = self.end.expand(B, K)
        for t in range(T - 2, -1, -1):
            nxt = torch.logsumexp(tr + (em[:, t + 1] + beta[t + 1]).unsqueeze(1), 2)
            beta[t] = torch.where(mask[:, t + 1:t + 2], nxt, self.end.expand(B, K))
        return torch.softmax(torch.stack(alpha, 1) + torch.stack(beta, 1), -1)
