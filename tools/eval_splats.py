"""Score a trained splat on its held-out photos: PSNR, SSIM and LPIPS.

The held-out photos are every 8th registered photo in name order, the ones both the notebook's gsplat
training and tools/train_brush.py leave out of training. Each is rendered with gsplat from its COLMAP
camera and compared with the photo the splat was trained against:

  - a Brush splat (--ply): the undistorted, resized photos in outputs/<scene>/brush/data
  - the notebook's gsplat splat (outputs/<scene>/params.pt, the default): the photos in --images,
    undistorted and shrunk by --data-factor exactly as the notebook's "Prepare Training Views" does

--cull F also scores the splat after tools/cull_splat.py's rule with --fraction F, applied in memory and
scored on the training photos only, so the held-out photos stay a fair test.

Metrics: PSNR in dB over the whole image; SSIM with an 11x11 Gaussian window, as the notebook trains
with; LPIPS with VGG features, as the 3DGS paper reports. Higher PSNR and SSIM are better, lower LPIPS
is better.

Writes outputs/<scene>/eval/metrics.json (one entry per splat, appended to any earlier ones) and
outputs/<scene>/eval/<label>.jpg: each held-out photo next to its render, with that view's scores.

Usage (from the repo root, with the project's .venv; needs a CUDA GPU and `pip install lpips`):
  python tools/eval_splats.py ethan_table --images Images/Ethan_Table --cull 0.5
  python tools/eval_splats.py ethan_table_fullres --ply export_15000.ply --cull 0.5
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import lpips
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import rasterization

from cull_splat import contributions, cull, load_cameras, read_ply, to_tensors

REPO = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder under outputs/")
    p.add_argument("--ply", help="a Brush export in outputs/<scene>/brush/splats (default: the notebook's params.pt)")
    p.add_argument("--images", type=Path, help="the photos COLMAP used, for a notebook splat")
    p.add_argument("--data-factor", type=int, default=2, help="the notebook's DATA_FACTOR (default 2)")
    p.add_argument("--max-side", type=int,
                   help="also score at this size: renders and photos shrunk so the longer side is at most "
                        "this many pixels, to compare splats trained at different resolutions")
    p.add_argument("--cull", type=float, action="append", default=[], metavar="FRACTION",
                   help="also score the splat culled with this --fraction of tools/cull_splat.py (repeatable)")
    p.add_argument("--min-views", type=int, default=3, help="cull_splat.py's --min-views (default 3)")
    p.add_argument("--min-opacity", type=float, default=0.02, help="cull_splat.py's --min-opacity (default 0.02)")
    p.add_argument("--every", type=int, default=8, help="every nth photo is held out (default 8)")
    p.add_argument("--label", help="name in metrics.json and the image file (default: the splat's file name)")
    return p.parse_args()


def notebook_splat(scene_out, images, factor):
    """The notebook's params.pt as cull_splat.to_tensors() returns a .ply, its cameras, and the photos
    prepared as in the notebook's load_view()."""
    saved = torch.load(scene_out / "params.pt", map_location="cuda", weights_only=False)
    p = saved["params"]
    s = dict(means=p["means"], quats=p["quats"], scales=torch.exp(p["scales"]),
             opacities=torch.sigmoid(p["opacities"]), sh=torch.cat([p["sh0"], p["shN"]], 1),
             degree=int(round(np.sqrt(p["shN"].shape[1] + 1))) - 1)
    rec = pycolmap.Reconstruction(str(scene_out / "sparse" / "0"))
    by_name = {im.name: im for im in rec.images.values()}
    cams, photos = [], {}
    for i, name in enumerate(saved["view_names"]):
        camera = rec.cameras[by_name[name].camera_id]
        K = camera.calibration_matrix()
        im = cv2.imread(str(images / name))
        if im is None:
            sys.exit(f"Can't read {images / name}.")
        im = cv2.undistort(im, K, np.array([camera.params[3], 0.0, 0.0, 0.0]))
        w, h = camera.width // factor, camera.height // factor
        photos[name] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        cams.append(dict(name=name, W=w, H=h, K=saved["Ks"][i].float().cuda(), V=saved["viewmats"][i].float().cuda()))
    return s, cams, photos, f"params.pt ({saved['train_steps']} steps)"


_g = torch.exp(-(torch.arange(11, device="cuda") - 5.0) ** 2 / (2 * 1.5 ** 2))
_g /= _g.sum()
_window = (_g[:, None] * _g[None, :]).expand(3, 1, 11, 11).contiguous()


def ssim(a, b):
    """The notebook's SSIM between two [1, 3, H, W] images in [0, 1]."""
    blur = lambda x: F.conv2d(x, _window, padding=5, groups=3)
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))).mean().item()


@torch.no_grad()
def score(s, cams, photos, keep, lpips_net, max_side=None):
    if keep is not None:
        k = torch.as_tensor(keep, device="cuda")
        s = {**{key: v[k] for key, v in s.items() if key != "degree"}, "degree": s["degree"]}
    rows = []
    for c in cams:
        W, H, K = c["W"], c["H"], c["K"]
        gt = photos[c["name"]]
        if max_side and max(W, H) > max_side:
            r = max_side / max(W, H)
            W, H = round(W * r), round(H * r)
            K = K.clone()
            K[0] *= W / c["W"]
            K[1] *= H / c["H"]
            gt = cv2.resize(np.ascontiguousarray(gt), (W, H), interpolation=cv2.INTER_AREA)
        img, _, _ = rasterization(s["means"], s["quats"], s["scales"], s["opacities"], s["sh"],
                                  c["V"][None], K[None], W, H, sh_degree=s["degree"], packed=False)
        out = img[0].clamp(0, 1).permute(2, 0, 1)[None]
        ref = torch.from_numpy(np.ascontiguousarray(gt)).cuda().float().permute(2, 0, 1)[None] / 255
        rows.append(dict(view=c["name"], psnr=(-10 * torch.log10(F.mse_loss(out, ref))).item(),
                         ssim=ssim(out, ref), lpips=lpips_net(out * 2 - 1, ref * 2 - 1).item(),
                         render=(out[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy(), photo=gt))
    return rows


def sheet(rows, path, height=360):
    """Each held-out photo next to its render, scores on the render; one row per view."""
    lines = []
    for r in rows:
        f = height / r["photo"].shape[0]
        photo = cv2.resize(np.ascontiguousarray(r["photo"]), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        render = cv2.resize(r["render"], photo.shape[1::-1], interpolation=cv2.INTER_AREA)
        for im, texts in [(photo, ["photo", r["view"]]),
                          (render, [f"render {r['psnr']:.1f} dB", f"SSIM {r['ssim']:.2f} LPIPS {r['lpips']:.2f}"])]:
            for k, text in enumerate(texts):
                y = 22 + 22 * k
                cv2.putText(im, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
                cv2.putText(im, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
        lines.append(np.hstack([photo, render]))
    width = max(l.shape[1] for l in lines)
    lines = [np.pad(l, ((0, 0), (0, width - l.shape[1]), (0, 0))) for l in lines]
    per_col = int(np.ceil(len(lines) / 2)) if lines[0].shape[1] < lines[0].shape[0] * 1.5 else len(lines)
    cols = [np.vstack(lines[i:i + per_col] + [np.zeros_like(lines[0])] * (per_col - len(lines[i:i + per_col])))
            for i in range(0, len(lines), per_col)]
    cv2.imwrite(str(path), cv2.cvtColor(np.hstack(cols), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("Rendering with gsplat needs a CUDA GPU.")
    scene_out = REPO / "outputs" / args.scene
    if args.ply:
        data = scene_out / "brush" / "data"
        ply = scene_out / "brush" / "splats" / args.ply
        if not ply.exists():
            sys.exit(f"No splat at {ply}.")
        _, names, values = read_ply(ply)
        s = to_tensors(names, values)
        cams = load_cameras(data)
        photos = {c["name"]: cv2.imread(str(data / "images" / c["name"]))[:, :, ::-1] for c in cams}
        source, label = f"Brush {args.ply}", args.label or ply.stem
    else:
        if not args.images:
            sys.exit("A notebook splat needs --images, the folder of photos COLMAP used.")
        s, cams, photos, source = notebook_splat(scene_out, (REPO / args.images).resolve(), args.data_factor)
        label = args.label or "params"
    held = [c for i, c in enumerate(cams) if i % args.every == 0]
    train = [c for i, c in enumerate(cams) if i % args.every]
    n = len(s["means"])
    print(f"{args.scene}, {source}: {n:,} Gaussians; {len(held)} held-out of {len(cams)} photos at "
          f"{held[0]['W']}x{held[0]['H']}", flush=True)

    lpips_net = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    variants = [(label, None, {})]
    if args.cull:
        started = time.perf_counter()
        total, views = contributions(s, train)
        opacity = s["opacities"].cpu().numpy()
        print(f"Contributions over {len(train)} training photos in {time.perf_counter() - started:.0f} s", flush=True)
        for fraction in args.cull:
            keep = cull(opacity, total, views, fraction, args.min_views, args.min_opacity)
            variants.append((f"{label}_culled{fraction:g}", keep,
                             dict(cull_fraction=fraction, min_views=args.min_views, min_opacity=args.min_opacity)))

    out_dir = scene_out / "eval"
    out_dir.mkdir(exist_ok=True)
    results_path = out_dir / "metrics.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    for name, keep, extra in variants:
        sizes = [(None, held[0]["W"], held[0]["H"])]
        if args.max_side and max(held[0]["W"], held[0]["H"]) > args.max_side:
            r = args.max_side / max(held[0]["W"], held[0]["H"])
            sizes.append((args.max_side, round(held[0]["W"] * r), round(held[0]["H"] * r)))
        for max_side, w, h in sizes:
            rows = score(s, held, photos, keep, lpips_net, max_side)
            entry = dict(scene=args.scene, label=name if max_side is None else f"{name}@{max_side}", source=source,
                         gaussians=int(n if keep is None else keep.sum()), resolution=f"{w}x{h}",
                         held_out=len(rows), psnr=float(np.mean([r["psnr"] for r in rows])),
                         ssim=float(np.mean([r["ssim"] for r in rows])),
                         lpips=float(np.mean([r["lpips"] for r in rows])), **extra,
                         per_view=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                                    if k in ("view", "psnr", "ssim", "lpips")} for r in rows])
            results = [e for e in results if e["label"] != entry["label"]] + [entry]
            print(f"  {entry['label']:<30} {entry['gaussians']:>10,} Gaussians  {w}x{h}  "
                  f"PSNR {entry['psnr']:.2f} dB  SSIM {entry['ssim']:.3f}  LPIPS {entry['lpips']:.3f}", flush=True)
            sheet(rows, out_dir / f"{entry['label']}.jpg")
    results_path.write_text(json.dumps(results, indent=1))
    print(f"Wrote {results_path} and the photo/render sheets in {out_dir}")


if __name__ == "__main__":
    main()
