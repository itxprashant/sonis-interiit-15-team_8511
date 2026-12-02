"""tagger/crf.py: the Viterbi decode (backpointers read on the host in one copy) gives the paths of the per-word loop it replaced."""
import pytest

torch = pytest.importorskip("torch")

from tagger.crf import CRF


def old_decode(crf, em, mask):
    """CRF.decode before 1 Dec 2026 (one host read per word)"""
    B, T, K = em.shape
    score = crf.start + em[:, 0]; back = []
    for t in range(1, T):
        best, idx = (score.unsqueeze(2) + crf.trans.unsqueeze(0)).max(1)
        score = torch.where(mask[:, t:t + 1], best + em[:, t], score)
        back.append(torch.where(mask[:, t:t + 1], idx, torch.arange(K, device=em.device).expand(B, K)))
    score = score + crf.end
    out, lens = [], mask.sum(1).tolist()
    for b in range(B):
        best = int(score[b].argmax()); path = [best]
        for t in range(T - 2, -1, -1):
            best = int(back[t][b, best]); path.append(best)
        path.reverse(); out.append(path[:lens[b]])
    return out


@pytest.mark.parametrize("B,T,K", [(1, 1, 5), (1, 40, 9), (7, 23, 18), (3, 2, 2)])
def test_decode_matches_the_per_word_loop(B, T, K):
    g = torch.Generator().manual_seed(4)
    crf = CRF(K)
    with torch.no_grad():
        for p in crf.parameters():
            p.copy_(torch.randn(p.shape, generator=g))
    em = torch.randn(B, T, K, generator=g)
    lens = torch.randint(1, T + 1, (B,), generator=g)
    mask = torch.arange(T).unsqueeze(0) < lens.unsqueeze(1)
    with torch.no_grad():
        assert crf.decode(em, mask) == old_decode(crf, em, mask)


def test_ties_take_the_first_label():
    crf = CRF(4)
    em = torch.zeros(2, 6, 4)
    mask = torch.ones(2, 6, dtype=torch.bool)
    with torch.no_grad():
        assert crf.decode(em, mask) == old_decode(crf, em, mask) == [[0] * 6, [0] * 6]
