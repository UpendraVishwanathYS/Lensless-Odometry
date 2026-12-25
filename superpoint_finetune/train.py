"""
Fine-tune SuperPoint for lensless reconstructions by distillation from the pretrained model.

  teacher (pretrained, frozen)  <- ORIGINAL frame
  student (initialised = teacher, trained) <- FlatNet RECONSTRUCTION of the same frame

Both images get the same random geometric augmentation (homography, crop, flip), so they stay
pixel-aligned; only the student's input gets photometric augmentation. Losses, per 8x8 cell:
  detector    KL( softmax(teacher logits / T) || softmax(student logits / T) ) over the 65 bins
  descriptor  1 - cos(teacher descriptor, student descriptor), weighted by the teacher's keypoint
              probability (+ a floor), so informative cells count most
  l2sp        optional pull towards the pretrained weights (limits forgetting)
A fraction of batches (--p_original) feeds the student the original instead, so it keeps working
on conventional images.

Validation (before training = pretrained baseline, then every epoch), on held-out pairs:
  repeat / xdom_prec / xdom_correct  student-on-reconstruction vs teacher-on-original
  hom_prec / hom_correct             LightGlue matches, reconstruction vs a warped copy of it
The best epoch (by --select) is saved as superpoint_best.pth: a plain lightglue.SuperPoint
state_dict, used by tum_lensless_slam with --frontends superpoint_ft --sp_weights <file>.

Usage:
  python train.py --data data/mirflickr_unseen --name sp_ft --device cuda:0
  python train.py --data data/mirflickr_unseen --name sp_ft_frozen --freeze conv2 --device cuda:0
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sp_utils as S  # noqa: E402


# --------------------------------------------------------------------------- #
# Augmentation (on the GPU, identical geometry for teacher and student inputs)
# --------------------------------------------------------------------------- #
def geometric(orig, recon, cfg, gen):
    """Resize to the inference scale, then the same homography + crop + flip for each pair."""
    import kornia

    B = orig.shape[0]
    both = torch.cat([orig, recon])
    both = kornia.geometry.transform.resize(both, cfg.resize, side="long", antialias=True)
    Sz = both.shape[-1]
    if cfg.homography > 0:
        H = torch.stack([S.random_homography(Sz, cfg.homography, gen) for _ in range(B)]).to(both.device)
        both = kornia.geometry.transform.warp_perspective(both, torch.cat([H, H]), (Sz, Sz), align_corners=True)
        valid = kornia.geometry.transform.warp_perspective(torch.ones_like(both[:B, :1]), H, (Sz, Sz),
                                                           mode="nearest", align_corners=True)
    else:
        valid = torch.ones_like(both[:B, :1])
    C = min(cfg.crop, Sz) // 8 * 8
    o_out, r_out, v_out = [], [], []
    for b in range(B):
        y = int(torch.randint(0, (Sz - C) // 8 + 1, (1,), generator=gen)) * 8
        x = int(torch.randint(0, (Sz - C) // 8 + 1, (1,), generator=gen)) * 8
        o, r, v = both[b, :, y:y + C, x:x + C], both[B + b, :, y:y + C, x:x + C], valid[b, :, y:y + C, x:x + C]
        if torch.rand(1, generator=gen) < 0.5:
            o, r, v = o.flip(-1), r.flip(-1), v.flip(-1)
        o_out.append(o)
        r_out.append(r)
        v_out.append(v)
    o, r, v = torch.stack(o_out), torch.stack(r_out), torch.stack(v_out)
    cell_valid = (F.avg_pool2d(v, 8) > 0.999).float()[:, 0]  # (B, C/8, C/8)
    return o, r, cell_valid


def photometric(x, gen):
    """Per-image brightness, contrast, gamma, blur and noise (student input only)."""
    import kornia

    B, dev = x.shape[0], x.device
    u = lambda lo, hi: (lo + (hi - lo) * torch.rand(B, 1, 1, 1, generator=gen)).to(dev)
    x = (x - x.mean((1, 2, 3), keepdim=True)) * u(0.75, 1.25) + x.mean((1, 2, 3), keepdim=True) + u(-0.1, 0.1)
    x = x.clamp(1e-4, 1) ** u(0.8, 1.25)
    for b in range(B):
        if torch.rand(1, generator=gen) < 0.3:
            s = float(0.3 + 1.2 * torch.rand(1, generator=gen))
            x[b:b + 1] = kornia.filters.gaussian_blur2d(x[b:b + 1], (7, 7), (s, s))
    x = x + torch.randn(x.shape, generator=gen).to(dev) * u(0.0, 0.03)
    return x.clamp(0, 1)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def distillation_loss(lt, dt, ls, ds, valid, cfg):
    T = cfg.temperature
    lt, ls = lt.float(), ls.float()
    pt = F.softmax(lt / T, 1)
    kl = (pt * (torch.log(pt.clamp_min(1e-8)) - F.log_softmax(ls / T, 1))).sum(1) * T * T  # (B, h, w)
    det = (kl * valid).sum() / valid.sum().clamp_min(1)
    w = ((1 - pt[:, -1]) + cfg.kp_floor) * valid  # keypoint probability = 1 - dustbin
    cos = (dt.float() * ds.float()).sum(1)
    desc = ((1 - cos) * w).sum() / w.sum().clamp_min(1e-6)
    return det, desc


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def validate(student, teacher, matcher, pairs, cfg):
    gen = torch.Generator().manual_seed(1234)  # same warps every time
    keys = ["n_kp", "repeat", "xdom_prec", "xdom_correct", "hom_prec", "hom_correct"]
    acc = {k: [] for k in keys}
    import kornia

    for o_path, r_path in pairs:
        o = S.read_rgb(o_path)[None].to(cfg.device)
        r = S.read_rgb(r_path)[None].to(cfg.device)
        ft = teacher.extract(o, resize=cfg.resize)
        fs = student.extract(r, resize=cfg.resize)
        m = S.cross_domain_metrics(ft, fs, cfg.thr)
        h, w = r.shape[-2:]
        H = S.random_homography(h, 0.1, gen).to(cfg.device)
        r2 = kornia.geometry.transform.warp_perspective(r, H[None], (h, w), align_corners=True)
        fs2 = student.extract(r2, resize=cfg.resize)
        m.update(S.homography_metrics(matcher, fs, fs2, H, cfg.thr))
        for k in keys:
            acc[k].append(m[k])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def fmt_metrics(m):
    return (f"kp {m['n_kp']:6.0f} | repeat {m['repeat']:.3f} | xdom prec {m['xdom_prec']:.3f} "
            f"correct {m['xdom_correct']:6.1f} | LightGlue hom prec {m['hom_prec']:.3f} correct {m['hom_correct']:6.1f}")


# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, nargs="+", default=[S.HERE / "data" / "mirflickr_unseen"],
                   help="folders from make_pairs.py (train pairs are combined; val from the first)")
    p.add_argument("--name", default="sp_ft")
    p.add_argument("--out", type=Path, default=S.HERE / "runs")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--resize", type=int, default=S.SP_RESIZE, help="inference scale (long side); keep = VO's")
    p.add_argument("--crop", type=int, default=512, help="training crop (px, at the --resize scale)")
    p.add_argument("--homography", type=float, default=0.15, help="corner jitter as a fraction of size (0 = off)")
    p.add_argument("--no_photometric", action="store_true")
    p.add_argument("--p_original", type=float, default=0.2, help="fraction of student inputs that are originals")
    p.add_argument("--lambda_desc", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--kp_floor", type=float, default=0.1, help="minimum descriptor weight per cell")
    p.add_argument("--l2sp", type=float, default=0.0, help="weight of ||theta - theta_pretrained||^2")
    p.add_argument("--freeze", choices=list(S.FREEZE_GROUPS), default="none")
    p.add_argument("--max_kp", type=int, default=1024, help="keypoints per image at validation (VO uses 1024)")
    p.add_argument("--n_val", type=int, default=200)
    p.add_argument("--thr", type=float, default=3.0, help="correct-match threshold in pixels (384x384 images)")
    p.add_argument("--select", default="xdom_correct",
                   choices=["xdom_correct", "xdom_prec", "hom_correct", "hom_prec", "repeat"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no_amp", action="store_true", help="disable bf16 autocast")
    p.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt")
    p.add_argument("--seed", type=int, default=0)
    cfg, _ = p.parse_known_args(argv)

    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    run = (cfg.out / cfg.name).resolve()
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(cfg).items()}, indent=2))

    train_pairs = [pr for d in cfg.data for pr in S.read_pairs(Path(d) / "pairs_train.txt")]
    val_pairs = S.read_pairs(Path(cfg.data[0]) / "pairs_val.txt")[:cfg.n_val]
    print(f"train pairs {len(train_pairs)} | val pairs {len(val_pairs)} | run dir {run}")

    teacher = S.load_superpoint(device=cfg.device, max_num_keypoints=cfg.max_kp).eval()
    for q in teacher.parameters():
        q.requires_grad = False
    student = S.load_superpoint(device=cfg.device, max_num_keypoints=cfg.max_kp)
    S.freeze(student, cfg.freeze)
    from lightglue import LightGlue

    matcher = LightGlue(features="superpoint").eval().to(cfg.device)
    params = [q for q in student.parameters() if q.requires_grad]
    print(f"trainable parameters: {sum(q.numel() for q in params) / 1e6:.2f} M (freeze={cfg.freeze})")

    loader = torch.utils.data.DataLoader(S.PairDataset(train_pairs), batch_size=cfg.batch, shuffle=True,
                                         num_workers=cfg.workers, pin_memory=True, drop_last=True,
                                         persistent_workers=cfg.workers > 0)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    use_amp = (not cfg.no_amp) and cfg.device.startswith("cuda")

    start_epoch, best, history = 0, -float("inf"), []
    if cfg.resume and (run / "last.pt").exists():
        try:
            ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch < 1.13
            ck = torch.load(run / "last.pt", map_location="cpu")
        student.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch, best, history = ck["epoch"], ck["best"], ck["history"]
        print(f"[resume] from epoch {start_epoch}")

    if start_epoch == 0:
        print("\nValidating the pretrained SuperPoint (baseline)...")
        m = validate(student, teacher, matcher, val_pairs, cfg)
        print(f"  epoch  0 (pretrained) | {fmt_metrics(m)}")
        history.append({"epoch": 0, "loss": float("nan"), **m})
        best = m[cfg.select]
        S.atomic_save(student.state_dict(), run / "superpoint_best.pth")

    teacher_params = dict(teacher.named_parameters())
    for epoch in range(start_epoch + 1, cfg.epochs + 1):
        student.train()
        t0, run_loss, run_det, run_desc, n = time.time(), 0.0, 0.0, 0.0, 0
        for step, (o, r) in enumerate(loader):
            o = o.to(cfg.device, non_blocking=True)
            r = r.to(cfg.device, non_blocking=True)
            with torch.no_grad():
                o, r, valid = geometric(o, r, cfg, gen)
                s_in = r.clone()
                if cfg.p_original > 0:
                    use_o = (torch.rand(o.shape[0], generator=gen) < cfg.p_original).to(o.device)
                    s_in[use_o] = o[use_o]
                if not cfg.no_photometric:
                    s_in = photometric(s_in, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                with torch.no_grad():
                    lt, dt = S.dense_forward(teacher, o)
                ls, ds = S.dense_forward(student, s_in)
            det, desc = distillation_loss(lt, dt, ls, ds, valid, cfg)
            loss = det + cfg.lambda_desc * desc
            if cfg.l2sp > 0:
                loss = loss + cfg.l2sp * sum(((q - teacher_params[k]) ** 2).sum()
                                             for k, q in student.named_parameters() if q.requires_grad)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run_loss += float(loss)
            run_det += float(det)
            run_desc += float(desc)
            n += 1
            if (step + 1) % 50 == 0 or step + 1 == len(loader):
                print(f"\r  epoch {epoch:2d} step {step + 1}/{len(loader)} | loss {run_loss / n:.4f} "
                      f"(det {run_det / n:.4f}, desc {run_desc / n:.4f}) | lr {sched.get_last_lr()[0]:.2e} | "
                      f"{time.time() - t0:.0f}s", end="", flush=True)
        print()

        student.eval()
        m = validate(student, teacher, matcher, val_pairs, cfg)
        tag = ""
        if m[cfg.select] > best:
            best = m[cfg.select]
            S.atomic_save(student.state_dict(), run / "superpoint_best.pth")
            tag = "  <- best"
        print(f"  epoch {epoch:2d}              | {fmt_metrics(m)}{tag}")
        history.append({"epoch": epoch, "loss": run_loss / max(n, 1), **m})
        S.atomic_save(student.state_dict(), run / "superpoint_last.pth")
        S.atomic_save({"state_dict": student.state_dict(), "optimizer": opt.state_dict(),
                       "scheduler": sched.state_dict(), "epoch": epoch, "best": best, "history": history},
                      run / "last.pt")
        with open(run / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)

    base = history[0]
    best_row = max(history, key=lambda h: h[cfg.select])
    print(f"\nPretrained (epoch 0): {fmt_metrics(base)}")
    print(f"Best (epoch {best_row['epoch']}):      {fmt_metrics(best_row)}")
    print(f"\nWeights: {run / 'superpoint_best.pth'}")
    print("Use in the odometry:  python lensless_slam.py --frontends superpoint superpoint_ft "
          f"--sp_weights {run / 'superpoint_best.pth'}")


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
