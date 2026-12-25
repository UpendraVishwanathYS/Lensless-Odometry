"""
Compare pretrained vs fine-tuned SuperPoint visually.

  keypoints.png  for a few validation pairs: teacher on the original | pretrained on the
                 reconstruction | fine-tuned on the reconstruction (green = within 3 px of a
                 teacher keypoint, red = not)
  matches.png    (with --tum_seq) LightGlue matches between two reconstructed TUM frames, pretrained
                 vs fine-tuned; green = inlier of a RANSAC fundamental matrix, red = outlier

Usage:
  python visualize.py --weights runs/sp_ft/superpoint_best.pth --device cuda:0
  python visualize.py --weights runs/sp_ft/superpoint_best.pth --device cuda:0 \
      --tum_seq ../tum_lensless_slam/tum_data/fr1_xyz/reconstructed --frame 100 --gap 10
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sp_utils as S  # noqa: E402


def to_bgr(t):
    return (t[0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8).copy()


def draw_points(img, pts, ok=None, r=2):
    for i, (x, y) in enumerate(pts):
        c = (0, 200, 0) if ok is None or ok[i] else (0, 0, 230)
        cv2.circle(img, (int(round(x)), int(round(y))), r, c, -1, cv2.LINE_AA)
    return img


def label(img, text):
    bar = np.full((22, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


@torch.no_grad()
def keypoint_figure(teacher, base, ft, pairs, a):
    rows = []
    for o_path, r_path in pairs:
        o = S.read_rgb(o_path)[None].to(a.device)
        r = S.read_rgb(r_path)[None].to(a.device)
        kt = teacher.extract(o, resize=a.resize)["keypoints"][0]
        tiles = [label(draw_points(to_bgr(o), kt.cpu().numpy()), f"original, pretrained ({len(kt)})")]
        for name, net in (("pretrained", base), ("fine-tuned", ft)):
            fr = net.extract(r, resize=a.resize)
            ks = fr["keypoints"][0]
            ok = (torch.cdist(ks, kt).min(1).values <= a.thr).cpu().numpy() if len(kt) and len(ks) else []
            m = S.cross_domain_metrics(teacher.extract(o, resize=a.resize), fr, a.thr)
            tiles.append(label(draw_points(to_bgr(r), ks.cpu().numpy(), ok),
                               f"recon, {name}: {int(np.sum(ok))}/{len(ks)} near, {m['xdom_correct']:.0f} matched"))
        rows.append(np.hstack([np.pad(t, ((0, 4), (0, 4), (0, 0)), constant_values=255) for t in tiles]))
    out = Path(a.out) / "keypoints.png"
    cv2.imwrite(str(out), np.vstack(rows))
    print(f"[saved] {out}")


@torch.no_grad()
def match_figure(base, ft, matcher, a):
    from lightglue.utils import rbd

    seq = Path(a.tum_seq)
    rows_txt = [l.split()[:2] for l in open(seq / "rgb.txt") if l.strip() and not l.startswith("#")]
    p0, p1 = seq / rows_txt[a.frame][1], seq / rows_txt[a.frame + a.gap][1]
    i0, i1 = S.read_rgb(p0)[None].to(a.device), S.read_rgb(p1)[None].to(a.device)
    panels = []
    for name, net in (("pretrained", base), ("fine-tuned", ft)):
        f0, f1 = net.extract(i0, resize=a.resize), net.extract(i1, resize=a.resize)
        m = rbd(matcher({"image0": f0, "image1": f1}))["matches"].cpu().numpy()
        k0, k1 = f0["keypoints"][0].cpu().numpy()[m[:, 0]], f1["keypoints"][0].cpu().numpy()[m[:, 1]]
        inl = np.zeros(len(m), bool)
        if len(m) >= 8:
            _, mask = cv2.findFundamentalMat(k0, k1, cv2.FM_RANSAC, 1.0, 0.999)
            if mask is not None:
                inl = mask.ravel() > 0
        a0, a1 = to_bgr(i0), to_bgr(i1)
        W = a0.shape[1]
        canvas = np.hstack([a0, a1])
        for (x0, y0), (x1, y1), ok in zip(k0, k1, inl):
            cv2.line(canvas, (int(x0), int(y0)), (int(x1) + W, int(y1)), (0, 200, 0) if ok else (0, 0, 230), 1,
                     cv2.LINE_AA)
        panels.append(label(canvas, f"{name}: {len(m)} matches, {inl.sum()} inliers "
                                    f"({100 * inl.mean() if len(m) else 0:.0f}%)  frames {a.frame} -> {a.frame + a.gap}"))
    out = Path(a.out) / f"matches_{seq.parent.name}_{a.frame}_{a.gap}.png"
    cv2.imwrite(str(out), np.vstack(panels))
    print(f"[saved] {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True, help="fine-tuned superpoint_best.pth")
    p.add_argument("--pairs", type=Path, default=S.HERE / "data" / "mirflickr_unseen" / "pairs_val.txt")
    p.add_argument("--n", type=int, default=4, help="validation pairs to show")
    p.add_argument("--tum_seq", type=Path, default=None, help="a tum_data/<seq>/reconstructed folder")
    p.add_argument("--frame", type=int, default=100)
    p.add_argument("--gap", type=int, default=10)
    p.add_argument("--resize", type=int, default=S.SP_RESIZE)
    p.add_argument("--max_kp", type=int, default=1024)
    p.add_argument("--thr", type=float, default=3.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=None, help="default: folder of --weights")
    a, _ = p.parse_known_args(argv)
    a.out = a.out or a.weights.parent

    from lightglue import LightGlue

    teacher = S.load_superpoint(device=a.device, max_num_keypoints=a.max_kp).eval()
    base = teacher  # pretrained network, used on the reconstructions
    ft = S.load_superpoint(a.weights, device=a.device, max_num_keypoints=a.max_kp).eval()
    if a.pairs.exists():
        keypoint_figure(teacher, base, ft, S.read_pairs(a.pairs)[:a.n], a)
    if a.tum_seq:
        matcher = LightGlue(features="superpoint").eval().to(a.device)
        match_figure(base, ft, matcher, a)


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
