"""Per-speaker style inversion at enrollment (svc env): a frozen, automatic recipe.

  python train/seedvc/invert_style.py --enroll assets/test_enrollee/enroll.wav --out runs/styles/test_enrollee.pt \
      [--checkpoint runs/b_ws/ema-70000.pth] [--steps 300] [--lr 1e-2] [--prefix 16]

Optimises only (a) the 192-d CAM++ style vector, initialised at the CAM++ embedding of the enrollment, and (b) K
learned prompt mel frames (zero content) prepended to the reference, by reconstructing the enrollment with the
frozen Seed-VC: each step splits the enrollment at a random point (30-70 %) into prompt and target, conditions the
target on its own content features, and takes the CFM loss on the target. 8 random splits per step.
Output (.pt): {"style": [1, 192], "prefix_mel": [1, 80, K], "enroll": path, "loss": [...], "init_loss": float}
for pipeline/seedvc.py --style. Without --checkpoint the released model is used.
"""
import argparse
import sys
import time
from pathlib import Path

P2C = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P2C))

import librosa  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402

# our `train` package must be imported before third_party/seed-vc goes on sys.path: seed-vc has its own train.py
from train.seedvc.train_seedvc import Frozen, build_dit, load_config  # noqa: E402
from train.seedvc.data import SR  # noqa: E402

DEFAULT_CFG = P2C / "train" / "configs" / "b_ws.yml"


def cfm_loss(cfm, x1, x_lens, prompt_lens, mu, style):
    """CFM.forward's loss with the estimator in eval mode (no dropout, no condition dropping): in eval its 7th
    argument is mask_content, so CFM.forward (which passes prompt_lens there) cannot be used on a frozen model."""
    b = x1.size(0)
    t = torch.rand([b, 1, 1], device=x1.device, dtype=x1.dtype)
    z = torch.randn_like(x1)
    y = (1 - (1 - cfm.sigma_min) * t) * z + t * x1
    u = x1 - (1 - cfm.sigma_min) * z
    prompt = torch.zeros_like(x1)
    mask = torch.arange(x1.size(2), device=x1.device)[None, None, :] < prompt_lens[:, None, None]
    prompt = torch.where(mask, x1, prompt)
    y = torch.where(mask, torch.zeros_like(y), y)
    out = cfm.estimator(y, prompt, x_lens, t.squeeze(1).squeeze(1), style, mu)
    loss = 0
    for i in range(b):
        loss = loss + cfm.criterion(out[i, :, prompt_lens[i]:x_lens[i]], u[i, :, prompt_lens[i]:x_lens[i]])
    return loss / b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enroll", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--prefix", type=int, default=16)
    ap.add_argument("--splits", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)

    st = torch.load(a.checkpoint, map_location="cpu") if a.checkpoint else None
    cfg = st["cfg"] if st else load_config(DEFAULT_CFG)
    fz = Frozen(cfg, dev)
    model = build_dit(cfg, fz.content_dim, dev)
    if st:
        net = st["net"] if "net" in st else st["ema"]
        for k in model:
            model[k].load_state_dict(net[k])
    for k in model:
        model[k].eval().requires_grad_(False)
    model.cfm.estimator.setup_caches(max_batch_size=a.splits, max_seq_length=8192)

    wav = torch.tensor(librosa.load(a.enroll, sr=SR)[0][:SR * 25]).float().to(dev)[None]
    wav = wav / wav.abs().max() * 0.95
    mel = fz.mel(wav)                                          # [1, 80, T]
    w16 = torchaudio.functional.resample(wav, SR, 16000)
    with torch.no_grad():
        S = fz.semantic_fn(w16, torch.tensor([w16.size(1)], device=dev))
        cond = model.length_regulator(S, ylens=torch.tensor([mel.size(2)], device=dev), f0=None)[0]  # [1, T, 512]
        y0 = fz.style(w16, torch.tensor([0]), torch.tensor([w16.size(1)]))                            # [1, 192]
    T, K, B = mel.size(2), a.prefix, a.splits
    style = torch.nn.Parameter(y0.clone())
    prefix = torch.nn.Parameter(mel[:, :, :1].repeat(1, 1, K).clone())   # start as copies of the first frame
    opt = torch.optim.Adam([style, prefix], lr=a.lr)
    zeros = torch.zeros(1, K, cond.size(2), device=dev)
    x_full = None
    losses, t0 = [], time.time()
    for step in range(a.steps + 1):
        x_full = torch.cat([prefix, mel], dim=2).expand(B, -1, -1)
        c_full = torch.cat([zeros, cond], dim=1).expand(B, -1, -1)
        split = (torch.rand(B, device=dev) * 0.4 + 0.3) * T
        plen = (split.long() + K).clamp(max=K + T - 2)
        lens = torch.full((B,), K + T, dtype=torch.long, device=dev)
        loss = cfm_loss(model.cfm, x_full, lens, plen, c_full, style.expand(B, -1))
        if step == 0:
            init = loss.item()
        if step == a.steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f} |style-init| {(style - y0).norm().item():.3f}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"style": style.detach().cpu(), "prefix_mel": prefix.detach().cpu(), "enroll": str(a.enroll),
                "init_loss": init, "final_loss": loss.item(), "loss": losses, "checkpoint": a.checkpoint,
                "seconds": time.time() - t0}, out)
    print(f"saved {out}: loss {init:.4f} -> {loss.item():.4f} in {time.time() - t0:.0f} s "
          f"(note: CFM loss is noisy; compare the mean of the last 50 steps: "
          f"{sum(losses[-50:]) / max(1, len(losses[-50:])):.4f} vs first 50: {sum(losses[:50]) / 50:.4f})")


if __name__ == "__main__":
    main()
