"""Cull a Brush splat: drop the Gaussians the training photos barely see.

Same rule as tools/export_scene.py uses on gsplat splats. Every Gaussian gets a contribution score,
its total blending weight over the training frames, and a view count, the number of frames it
visibly shows up in. A Gaussian goes if it is nearly transparent, scores in the lowest --fraction, or
shows up in fewer than --min-views frames. That removes most of the fog and floaters that hang in
front of the cameras, at little cost in the photos.

Only the frames Brush trained on are scored: every --eval-split-every-th frame is left out, so the
held-out PSNR this prints stays a fair test.

Usage (from the repo root):
  python tools/cull_splat.py ethan_table_new_fullres
  python tools/cull_splat.py ethan_table_new_fullres --ply export_10000.ply --fraction 0.5 --min-views 3   # cull harder
  python tools/cull_splat.py ethan_table_new_fullres --sweep        # try several settings, write nothing
Writes outputs/<scene>/brush/splats/<name>_culled.ply.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from gsplat import rasterization

REPO = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder under outputs/ with brush/data and brush/splats")
    p.add_argument("--ply", default=None, help="splat in brush/splats to cull (default: the last export)")
    p.add_argument("--fraction", type=float, default=0.3, help="drop this lowest share by contribution (0.3)")
    p.add_argument("--min-views", type=int, default=3, help="drop Gaussians seen in fewer frames (3)")
    p.add_argument("--min-opacity", type=float, default=0.02, help="drop Gaussians fainter than this (0.02)")
    p.add_argument("--eval-split-every", type=int, default=8,
                   help="the value Brush trained with: these frames are held out (8; 0 if none were)")
    p.add_argument("--sweep", action="store_true", help="score several settings on held-out frames, write nothing")
    return p.parse_args()


def read_ply(path):
    """All float properties of a binary 3DGS PLY, in file order."""
    with open(path, "rb") as f:
        header, names, n = [], [], 0
        while True:
            line = f.readline().decode()
            header.append(line)
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                if line.split()[1] != "float":
                    sys.exit(f"{path}: expected float properties only, got {line.strip()}")
                names.append(line.split()[-1])
            elif line.strip() == "end_header":
                break
        data = np.frombuffer(f.read(n * 4 * len(names)), dtype=np.float32).reshape(n, len(names))
    return header, names, data


def write_ply(path, header, data):
    header = [f"element vertex {len(data)}\n" if h.startswith("element vertex") else h for h in header]
    with open(path, "wb") as f:
        f.write("".join(header).encode())
        f.write(np.ascontiguousarray(data, dtype="<f4").tobytes())


def to_tensors(names, data):
    col = {k: data[:, i] for i, k in enumerate(names)}
    g = lambda *ks: torch.tensor(np.stack([col[k] for k in ks], 1), device="cuda")
    rest = [k for k in names if k.startswith("f_rest_")]
    n_rest = len(rest) // 3
    sh = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
    if n_rest:  # stored channel by channel: all of red's coefficients, then green's, then blue's
        sh = torch.cat([sh, g(*[f"f_rest_{i}" for i in range(3 * n_rest)]).reshape(-1, 3, n_rest).transpose(1, 2)], 1)
    return dict(means=g("x", "y", "z"), quats=g("rot_0", "rot_1", "rot_2", "rot_3"),
                scales=torch.exp(g("scale_0", "scale_1", "scale_2")),
                opacities=torch.sigmoid(g("opacity")[:, 0]), sh=sh,
                degree=int(round(np.sqrt(n_rest + 1))) - 1)


def load_cameras(data_dir):
    rec = pycolmap.Reconstruction(str(data_dir / "sparse" / "0"))
    cams = []
    for im in sorted(rec.images.values(), key=lambda im: im.name):
        cam = rec.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        V = np.eye(4, dtype=np.float32)
        V[:3] = np.asarray(T.matrix())
        cams.append(dict(name=im.name, W=cam.width, H=cam.height,
                         K=torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda"),
                         V=torch.tensor(V, device="cuda")))
    return cams


def contributions(s, cams, min_weight=0.05):
    """Summed blending weight and visible-view count per Gaussian, from half-resolution renders: the
    gradient of a render of a zero per-Gaussian value is each Gaussian's weight in that frame."""
    total = torch.zeros(len(s["means"]), device="cuda")
    views = torch.zeros_like(total)
    for c in cams:
        K = c["K"].clone()
        K[:2] *= 0.5
        probe = torch.zeros(len(total), 1, device="cuda", requires_grad=True)
        image, _, _ = rasterization(s["means"], s["quats"], s["scales"], s["opacities"], probe,
                                    c["V"][None], K[None], c["W"] // 2, c["H"] // 2, packed=False)
        image.sum().backward()
        total += probe.grad[:, 0]
        views += probe.grad[:, 0] > min_weight
    return total.cpu().numpy(), views.cpu().numpy()


def psnr(s, cams, data_dir, keep=None):
    if keep is not None:
        k = torch.as_tensor(keep, device="cuda")
        s = {**{key: v[k] for key, v in s.items() if key != "degree"}, "degree": s["degree"]}
    out = []
    for c in cams:
        with torch.no_grad():
            img, _, _ = rasterization(s["means"], s["quats"], s["scales"], s["opacities"], s["sh"],
                                      c["V"][None], c["K"][None], c["W"], c["H"], sh_degree=s["degree"])
        gt = cv2.imread(str(data_dir / "images" / c["name"]))[:, :, ::-1].astype(np.float32) / 255
        out.append(-10 * np.log10(np.mean((img[0].clamp(0, 1).cpu().numpy() - gt) ** 2)))
    return float(np.mean(out))


def cull(opacity, total, views, fraction, min_views, min_opacity):
    keep = (opacity >= min_opacity) & (views >= min_views)
    if fraction > 0:
        keep &= total > np.quantile(total[opacity >= min_opacity], fraction)
    return keep


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("Culling renders the splat with gsplat, which needs a CUDA GPU.")
    brush = REPO / "outputs" / args.scene / "brush"
    data_dir, splats = brush / "data", brush / "splats"
    plys = sorted(p for p in splats.glob("export_*.ply") if not p.stem.endswith("_culled"))
    ply = splats / args.ply if args.ply else (plys[-1] if plys else None)
    if ply is None or not ply.exists():
        sys.exit(f"No splat to cull in {splats}: run tools/train_brush.py first.")

    header, names, data = read_ply(ply)
    s = to_tensors(names, data)
    cams = load_cameras(data_dir)
    every = args.eval_split_every
    train = [c for i, c in enumerate(cams) if not every or i % every]
    held = [c for i, c in enumerate(cams) if every and i % every == 0]
    total, views = contributions(s, train)
    opacity = s["opacities"].cpu().numpy()
    print(f"{ply.name}: {len(data):,} Gaussians, scored on {len(train)} training frames")

    def report(label, keep):
        line = f"  {label:<34} kept {keep.sum():>9,} ({keep.mean():.0%})"
        if held:
            line += f"   held-out PSNR {psnr(s, held, data_dir, keep):.2f} dB"
        print(line, flush=True)

    if args.sweep:
        report("no culling", np.ones(len(data), bool))
        for fraction, min_views in [(0, 0), (0.3, 3), (0.5, 0), (0.5, 3), (0.6, 3), (0.7, 3)]:
            report(f"fraction {fraction}, views >= {min_views}",
                   cull(opacity, total, views, fraction, min_views, args.min_opacity))
        return

    keep = cull(opacity, total, views, args.fraction, args.min_views, args.min_opacity)
    report("no culling", np.ones(len(data), bool))
    report(f"fraction {args.fraction}, views >= {args.min_views}", keep)
    out = splats / f"{ply.stem}_culled.ply"
    write_ply(out, header, data[keep])
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
