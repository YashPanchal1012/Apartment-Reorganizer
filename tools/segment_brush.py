"""Segment one object in a splat trained by Brush (tools/train_brush.py), for tools/export_scene.py.

export_scene.py reads a gsplat params.pt and the click-based segmentation's selection.pt, which
notebooks/CSCI_5561_Final_Project.ipynb makes for its own gsplat splat. This script makes the same two
files from a Brush export instead:

  1. Reads the .ply and the dataset Brush trained on (outputs/<scene>/brush/data: undistorted photos
     and a PINHOLE COLMAP model) and saves outputs/<scene>/params.pt. It renders every 8th photo
     with gsplat and prints the PSNR, which should match Brush's own held-out score.
  2. Runs the notebook's "Segment One Object" steps unchanged: Segment Anything on the clicks in the
     start photo, then a walk through every photo where the votes so far prompt Segment Anything
     again, and finally the vote threshold and convex-hull fill. It saves
     outputs/<scene>/segmentation/selection.pt, sam_masks.npz, start_mask.jpg, masks_all_views.jpg
     and check.jpg (photo, render, object alone and scene without it in four views).
     With --name NAME they go to outputs/<scene>/segmentation/NAME/ instead, so a scene can hold one
     selection per object; export_scene.py and inpaint_scene.py then find them by the same name.

Clicks are [x, y] pixels in the photos Brush trained on (data/images), not the originals.

A scene can mix image sizes, such as video frames plus photos. Every step here works on one size, so
views of another size are center-cropped to the most common one. Their clicks are still given in
the uncropped data/images photo.

Usage (from the repo root, with the project's .venv):
  .venv/Scripts/python tools/segment_brush.py ethan_table_fullres \\
      --ply outputs/ethan_table_fullres/brush/splats/export_15000.ply \\
      --start-view IMG_1137.JPG --click 465,476 --click 364,644 --click 443,919 --click 177,560
then
  .venv/Scripts/python tools/export_scene.py ethan_table_fullres --object globe

Several objects: segment each one under its own --name, then inpaint and export them together:
  .venv/Scripts/python tools/segment_brush.py ethan_table_new_fullres --name tin --ply ... --start-view ... --click ...
  .venv/Scripts/python tools/segment_brush.py ethan_table_new_fullres --name book --ply ... --start-view ... --click ...
  .venv/Scripts/python tools/inpaint_scene.py ethan_table_new_fullres --object globe --object tin --object book
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from gsplat import rasterization
from scipy.spatial import Delaunay
from segment_anything import SamPredictor, sam_model_registry

from export_scene import camera_up
from inpaint_scene import horizontal, support_plane

REPO = Path(__file__).resolve().parent.parent
SAM_URLS = {"vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
            "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder under outputs/ with brush/data, e.g. ethan_table_fullres")
    p.add_argument("--ply", type=Path, required=True, help="the Brush export to segment")
    p.add_argument("--name", help="save the selection as this object's, in segmentation/NAME/ (default: "
                                  "segmentation/selection.pt, the scene's one unnamed selection)")
    p.add_argument("--start-view", required=True, help="a photo where the whole object is clearly visible")
    p.add_argument("--click", action="append", required=True, metavar="X,Y",
                   help="a pixel on the object in the start view (repeat for 2 to 4 clicks)")
    p.add_argument("--mask-choice", type=int, choices=[0, 1, 2],
                   help="which of Segment Anything's three first masks to use (default: the most confident)")
    p.add_argument("--sam", choices=SAM_URLS, default="vit_b", help="Segment Anything model (default vit_b)")
    p.add_argument("--skip-view", action="append", default=[], metavar="NAME",
                   help="a photo whose mask must not vote, e.g. one where Segment Anything also covers the "
                        "floor or a rug next to the object (repeat for several; see masks_all_views.jpg)")
    # The notebook's settings.
    p.add_argument("--min-pixels", type=int, default=2000)
    p.add_argument("--min-iou", type=float, default=0.5)
    p.add_argument("--min-weight", type=float, default=1.0)
    p.add_argument("--select-fraction", type=float, default=0.6)
    p.add_argument("--base-votes", type=float, default=0.0,
                   help="also take the object's base: Gaussians right under it (within 0.6 object radii of "
                        "its axis, up to 0.15 of its height above the surface it stands on) that this share "
                        "of the votes calls object. A base in deep shadow, like the globe's pedestal in "
                        "the kitchen video, gets too few votes to pass --select-fraction (default 0: off, "
                        "as in the notebook; 0.3 brings the pedestal back)")
    return p.parse_args()


# --- Brush export to gsplat parameters ---------------------------------------------------------

def read_ply(path):
    """A binary little-endian 3DGS .ply as a dict of float32 columns, whatever their order."""
    with open(path, "rb") as f:
        names = []
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            if line.startswith("format") and "binary_little_endian" not in line:
                sys.exit(f"{path}: expected a binary little-endian .ply, got '{line}'.")
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                kind, name = line.split()[1:]
                if kind != "float":
                    sys.exit(f"{path}: expected float properties, got '{line}'.")
                names.append(name)
        data = np.fromfile(f, dtype=np.dtype([(k, "<f4") for k in names]), count=n)
    return {k: data[k] for k in names}


def brush_params(ply):
    """gsplat's parameters (the notebook's `params`) from a Brush export. Both use the original 3DGS
    layout: log scales, logit opacities, (w, x, y, z) quaternions, and f_rest grouped by color."""
    c = read_ply(ply)
    stack = lambda keys: np.stack([c[k] for k in keys], axis=1)
    n_rest = len([k for k in c if k.startswith("f_rest_")])
    rest = stack([f"f_rest_{i}" for i in range(n_rest)]).reshape(len(c["x"]), 3, n_rest // 3)
    p = {"means": stack(["x", "y", "z"]), "quats": stack([f"rot_{i}" for i in range(4)]),
         "scales": stack([f"scale_{i}" for i in range(3)]), "opacities": c["opacity"],
         "sh0": stack([f"f_dc_{i}" for i in range(3)])[:, None, :], "shN": rest.transpose(0, 2, 1)}
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in p.items()}


def load_views(data):
    """Photos, viewmats and intrinsics of the dataset Brush trained on, sorted by name.

    Everything after this works on one image size. When a scene mixes sizes, as video frames plus
    photos do, the views of other sizes are center-cropped to the most common size and their
    principal point is moved by the crop, so they still line up with the splat. Also returns each
    view's crop offset (x, y), which is (0, 0) for an uncropped view."""
    rec = pycolmap.Reconstruction(str(data / "sparse" / "0"))
    images = sorted(rec.images.values(), key=lambda im: im.name)
    names, photos, viewmats, Ks = [], [], [], []
    for im in images:
        cam = rec.cameras[im.camera_id]
        if cam.model.name != "PINHOLE":
            sys.exit(f"Expected Brush's PINHOLE dataset from train_brush.py, got {cam.model.name}.")
        fx, fy, cx, cy = cam.params
        Ks.append([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        V = np.eye(4)
        V[:3] = np.asarray(T.matrix())
        viewmats.append(V)
        photo = cv2.imread(str(data / "images" / im.name))
        photos.append(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
        names.append(im.name)
    sizes = [p.shape[:2] for p in photos]
    H, W = max(set(sizes), key=sizes.count)
    offsets = [(0, 0)] * len(names)
    for i, (h, w) in enumerate(sizes):
        if (h, w) == (H, W):
            continue
        if h < H or w < W:
            sys.exit(f"{names[i]} is {w}x{h}, smaller than the {W}x{H} of most views: can't crop it to match.")
        y0, x0 = (h - H) // 2, (w - W) // 2
        photos[i] = photos[i][y0:y0 + H, x0:x0 + W]
        Ks[i][0][2] -= x0
        Ks[i][1][2] -= y0
        offsets[i] = (x0, y0)
    cropped = sum(o != (0, 0) for o in offsets)
    if cropped:
        print(f"Center-cropped {cropped} views of other sizes to {W}x{H}")
    return names, np.stack(photos), np.array(viewmats), np.array(Ks), offsets


def main():
    args = parse_args()
    scene_out = REPO / "outputs" / args.scene
    data = scene_out / "brush" / "data"
    ply = (REPO / args.ply).resolve()
    seg_dir = scene_out / "segmentation"
    if args.name:
        if not args.name.replace("_", "").replace("-", "").isalnum() or args.name == "inpaint":
            sys.exit(f"Object name {args.name!r}: use letters, digits, - and _ only, and not 'inpaint'.")
        seg_dir = seg_dir / args.name
    seg_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    params_cpu = brush_params(ply)
    view_names, photos, viewmats_np, Ks_np, crop_offsets = load_views(data)
    step = re.search(r"(\d+)$", ply.stem)
    torch.save({"params": params_cpu, "viewmats": torch.tensor(viewmats_np, dtype=torch.float32),
                "Ks": torch.tensor(Ks_np, dtype=torch.float32), "view_names": view_names,
                "train_steps": int(step.group(1)) if step else None, "source": str(ply.relative_to(REPO))},
               scene_out / "params.pt")
    params = {k: v.to(device) for k, v in params_cpu.items()}
    viewmats = torch.tensor(viewmats_np, dtype=torch.float32, device=device)
    Ks = torch.tensor(Ks_np, dtype=torch.float32, device=device)
    gt_images = torch.from_numpy(photos).to(device)
    img_h, img_w = photos.shape[1:3]
    n_gaussians = len(params["means"])
    sh_degree = int(np.sqrt(params["shN"].shape[1] + 1)) - 1
    print(f"{ply.name}: {n_gaussians:,} Gaussians (SH degree {sh_degree}), {len(view_names)} photos at "
          f"{img_w}x{img_h}. Saved {scene_out / 'params.pt'}")

    def render(p, i):
        colors = torch.cat([p["sh0"], p["shN"]], dim=1)
        out, alpha, _ = rasterization(
            means=p["means"], quats=p["quats"], scales=torch.exp(p["scales"]),
            opacities=torch.sigmoid(p["opacities"]), colors=colors, viewmats=viewmats[i:i + 1],
            Ks=Ks[i:i + 1], width=img_w, height=img_h, sh_degree=sh_degree, packed=False)
        return out[0].clamp(0, 1), alpha[0]

    # The conversion is right if gsplat's renders match the photos as well as Brush's did.
    with torch.no_grad():
        psnrs = [(-10 * torch.log10(((render(params, i)[0] - gt_images[i].float() / 255) ** 2).mean())).item()
                 for i in range(0, len(view_names), 8)]
    print(f"gsplat render of the Brush splat: PSNR {np.mean(psnrs):.2f} dB on every 8th photo")

    # --- The notebook's "Segment One Object" cells -----------------------------------------------
    sam_path = REPO / "checkpoints" / SAM_URLS[args.sam].rsplit("/", 1)[-1]
    if not sam_path.exists():
        sam_path.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file(SAM_URLS[args.sam], str(sam_path))
    predictor = SamPredictor(sam_model_registry[args.sam](checkpoint=str(sam_path)).to(device))

    def render_values(values, i, render_mode="RGB"):
        out, alphas, _ = rasterization(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]), colors=values, viewmats=viewmats[i:i + 1],
            Ks=Ks[i:i + 1], width=img_w, height=img_h, sh_degree=None, packed=False, render_mode=render_mode)
        return out[0], alphas[0, ..., 0]

    @torch.no_grad()
    def render_depth(i):
        return render_values(params["means"].new_zeros(n_gaussians, 1), i, "ED")[0][..., 0]

    @torch.no_grad()
    def lift_pixels(xy, i):
        xy = torch.as_tensor(xy, dtype=torch.float32, device=device)
        z = render_depth(i)[xy[:, 1].long(), xy[:, 0].long()]
        pixels = torch.cat([xy + 0.5, torch.ones_like(z)[:, None]], dim=1)
        cam = (torch.linalg.inv(Ks[i]) @ pixels.T).T * z[:, None]
        world = torch.linalg.inv(viewmats[i]) @ torch.cat([cam, torch.ones_like(z)[:, None]], dim=1).T
        return world[:3].T

    @torch.no_grad()
    def project_visible(points, i, depth, margin=0.05):
        cam = (viewmats[i] @ torch.cat([points, torch.ones_like(points[:, :1])], dim=1).T).T[:, :3]
        uv = (Ks[i] @ cam.T).T
        xy = uv[:, :2] / uv[:, 2:].clamp(min=1e-8) - 0.5
        px = xy.round().long()
        inside = (cam[:, 2] > 0) & (px[:, 0] >= 0) & (px[:, 0] < img_w) & (px[:, 1] >= 0) & (px[:, 1] < img_h)
        px_in = px[inside]
        visible = cam[inside, 2] <= depth[px_in[:, 1], px_in[:, 0]] * (1 + margin)
        return xy[inside][visible].cpu().numpy()

    def mask_votes(mask, i):
        probe = torch.zeros(n_gaussians, 2, device=device, requires_grad=True)
        image, _ = render_values(probe, i)
        mask = torch.as_tensor(mask, dtype=torch.float32, device=device)
        (image * torch.stack([mask, 1 - mask], dim=-1)).sum().backward()
        return probe.grad

    def object_fraction(votes):
        total = votes.sum(dim=1)
        return torch.where(total > 0, votes[:, 0] / total.clamp(min=1e-12), torch.zeros_like(total))

    def drop_far_outliers(keep, factor=3.0):
        if keep.sum() < 20:
            return keep
        xyz = params["means"]
        q1, q3 = torch.quantile(xyz[keep], torch.tensor([0.25, 0.75], device=device), dim=0)
        spread = factor * (q3 - q1)
        return keep & ((xyz >= q1 - spread) & (xyz <= q3 + spread)).all(dim=1)

    def object_core(votes, fraction, min_weight):
        return drop_far_outliers((object_fraction(votes) >= fraction) & (votes.sum(dim=1) >= min_weight))

    @torch.no_grad()
    def object_map(core, i):
        return render_values(core.float()[:, None], i)[0][..., 0]

    def largest_region(mask):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if count <= 2:
            return mask
        return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    def prompts_from_map(rough, points_xy):
        region = largest_region(rough)
        ys, xs = np.nonzero(region)
        pad_x, pad_y = 0.05 * (xs.max() - xs.min()), 0.05 * (ys.max() - ys.min())
        box = np.array([max(xs.min() - pad_x, 0), max(ys.min() - pad_y, 0),
                        min(xs.max() + pad_x, img_w - 1), min(ys.max() + pad_y, img_h - 1)])
        dist = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(np.argmax(dist), dist.shape)
        return box, np.concatenate([[[x, y]], points_xy]).astype(np.float32)

    # Pick the object.
    given = [[int(v) for v in c.split(",")] for c in args.click]
    if args.start_view not in view_names:
        sys.exit(f"{args.start_view} is not one of the photos Brush trained on.")
    start = view_names.index(args.start_view)
    # Clicks are in data/images pixels; a start view cropped by load_views() moves them by its crop.
    x0, y0 = crop_offsets[start]
    clicks = [[x - x0, y - y0] for x, y in given]
    for (gx, gy), (x, y) in zip(given, clicks):
        if not (0 <= x < img_w and 0 <= y < img_h):
            sys.exit(f"Click {gx},{gy} is outside the {img_w}x{img_h} part of {args.start_view} that is used "
                     f"(x {x0} to {x0 + img_w - 1}, y {y0} to {y0 + img_h - 1}).")
    predictor.set_image(photos[start])
    masks, scores, _ = predictor.predict(point_coords=np.array(clicks, dtype=np.float32),
                                         point_labels=np.ones(len(clicks)), multimask_output=True)
    choice = int(np.argmax(scores)) if args.mask_choice is None else args.mask_choice
    first_mask = masks[choice]
    panels = []
    for k in range(3):
        im = photos[start].copy()
        im[masks[k]] = (0.45 * im[masks[k]] + [140, 70, 0]).astype(np.uint8)
        for x, y in clicks:
            cv2.drawMarker(im, (x, y), (255, 0, 0), cv2.MARKER_TILTED_CROSS, 24, 3)
        cv2.putText(im, f"mask {k} {scores[k]:.3f}" + (" chosen" if k == choice else ""), (12, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 2)
        panels.append(im)
    cv2.imwrite(str(seg_dir / "start_mask.jpg"), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR))
    print(f"Start mask {choice} on {args.start_view}: score {scores[choice]:.3f}, "
          f"{first_mask.mean():.1%} of the photo")

    # Spread the mask across every view.
    votes = mask_votes(first_mask, start)
    prompt_3d = lift_pixels(clicks, start)
    sam_masks = {view_names[start]: first_mask}
    view_log = {start: ("used", 1.0)}
    started = time.perf_counter()
    for i in list(range(start + 1, len(view_names))) + list(range(start - 1, -1, -1)):
        if view_names[i] in args.skip_view:
            view_log[i] = ("skipped by --skip-view", 0.0)
            continue
        rough = (object_map(object_core(votes, 0.5, args.min_weight), i) > 0.5).cpu().numpy()
        if rough.sum() < args.min_pixels:
            view_log[i] = ("object not in view", 0.0)
            continue
        box, points = prompts_from_map(rough, project_visible(prompt_3d, i, render_depth(i)))
        predictor.set_image(photos[i])
        masks, _, _ = predictor.predict(point_coords=points, point_labels=np.ones(len(points)),
                                        box=box, multimask_output=False)
        iou = float((masks[0] & rough).sum() / max((masks[0] | rough).sum(), 1))
        if iou < args.min_iou:
            view_log[i] = ("skipped because Segment Anything disagreed", iou)
            continue
        votes += mask_votes(masks[0], i)
        sam_masks[view_names[i]] = masks[0]
        view_log[i] = ("used", iou)
    used = sorted(i for i, (status, _) in view_log.items() if status == "used")
    ious = [iou for status, iou in view_log.values() if status == "used"]
    print(f"{len(used)} of {len(view_names)} views voted, in {time.perf_counter() - started:.0f} s. "
          f"IoU with the rendered object: median {np.median(ious):.2f}, lowest {min(ious):.2f}")
    for i, (status, iou) in sorted(view_log.items()):
        if status.startswith("skipped"):
            print(f"  {view_names[i]}: {status}, IoU {iou:.2f}")

    thumbs = []
    for i, name in enumerate(view_names):
        thumb = cv2.resize(photos[i], (img_w // 5, img_h // 5), interpolation=cv2.INTER_AREA)
        if name in sam_masks:
            small = cv2.resize(sam_masks[name].astype(np.uint8), thumb.shape[1::-1],
                               interpolation=cv2.INTER_NEAREST).astype(bool)
            thumb[small] = (0.5 * thumb[small] + [0, 127, 0]).astype(np.uint8)
        elif view_log.get(i, ("",))[0].startswith("skipped"):
            thumb = cv2.copyMakeBorder(thumb[6:-6, 6:-6], 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 0, 0))
        cv2.putText(thumb, name.split(".")[0], (6, thumb.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 0), 2)
        thumbs.append(thumb)
    cols = 12
    thumbs += [np.zeros_like(thumbs[0])] * (-len(thumbs) % cols)
    sheet = np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)])
    cv2.imwrite(str(seg_dir / "masks_all_views.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    # Check and save the result.
    selected = object_core(votes, args.select_fraction, args.min_weight)
    if selected.sum() >= 10:
        xyz = params["means"]
        lo, hi = xyz[selected].min(dim=0).values, xyz[selected].max(dim=0).values
        candidates = (((xyz >= lo) & (xyz <= hi)).all(dim=1) & ~selected).nonzero()[:, 0]
        in_hull = Delaunay(xyz[selected].cpu().numpy()).find_simplex(xyz[candidates].cpu().numpy()) >= 0
        clearly_outside = (votes.sum(dim=1) >= args.min_weight) & (object_fraction(votes) < 0.5)
        added = candidates[torch.from_numpy(in_hull).to(device) & ~clearly_outside[candidates]]
        selected[added] = True
        print(f"Added {len(added):,} Gaussians from inside the object's convex hull.")
    if args.base_votes > 0 and selected.sum() >= 10:
        # The base: dark in most photos, so Segment Anything leaves it out of many masks. Under the
        # object, near its axis and above its surface, only the base is there to get any object votes:
        # the surface around it, shadow included, gets under a tenth.
        sel_np = selected.cpu().numpy()
        xyz_np = params_cpu["means"].numpy().astype(np.float64)
        opacity_np = torch.sigmoid(params_cpu["opacities"]).numpy()
        pl = support_plane(xyz_np, opacity_np, sel_np, sel_np, camera_up(viewmats_np), np.random.default_rng(5561))
        rel = xyz_np - pl["pivot"]
        h = rel @ pl["n"]
        rad = np.linalg.norm(horizontal(rel, pl["n"]), axis=1)
        frac, weight = object_fraction(votes).cpu().numpy(), votes.sum(dim=1).cpu().numpy()
        base = (~sel_np & (frac >= args.base_votes) & (weight >= args.min_weight) & (rad < 0.6 * pl["radius"])
                & (h > 0) & (h < 0.15 * pl["height"]))
        selected |= torch.from_numpy(base).to(device)
        print(f"Added {base.sum():,} Gaussians of the object's base (at least {args.base_votes:.0%} object votes).")
    print(f"Selected {int(selected.sum()):,} of {n_gaussians:,} Gaussians as the object.")

    subset = lambda keep: {k: v[keep] for k, v in params.items()}
    coverage = {i: sam_masks[view_names[i]].mean() for i in used}
    big_views = [i for i in used if coverage[i] >= np.median(list(coverage.values()))]
    rows = []
    with torch.no_grad():
        for i in [big_views[k] for k in np.linspace(0, len(big_views) - 1, 4).round().astype(int)]:
            obj, obj_alpha = render(subset(selected), i)
            row = [gt_images[i].float() / 255, render(params, i)[0], (obj + 1 - obj_alpha).clamp(0, 1),
                   render(subset(~selected), i)[0]]
            row = (torch.cat(row, dim=1) * 255).byte().cpu().numpy()
            cv2.putText(row, view_names[i], (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 2)
            rows.append(cv2.resize(row, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(seg_dir / "check.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))

    torch.save({"selected": selected.cpu(), "votes": votes.cpu(), "view_names": view_names, "name": args.name,
                "start_view": args.start_view, "clicks": given, "view_log": view_log,
                "select_fraction": args.select_fraction, "min_weight": args.min_weight, "base_votes": args.base_votes,
                "source": str(ply.relative_to(REPO))}, seg_dir / "selection.pt")
    np.savez_compressed(seg_dir / "sam_masks.npz", **sam_masks)
    (seg_dir / "settings.json").write_text(json.dumps(
        {"ply": str(ply.relative_to(REPO)), "name": args.name, "start_view": args.start_view, "clicks": given,
         "mask_choice": choice, "sam": args.sam, "skip_views": args.skip_view, "base_votes": args.base_votes,
         "views_used": len(used),
         "selected": int(selected.sum())},
        indent=2))
    print(f"Saved selection.pt, sam_masks.npz, start_mask.jpg, masks_all_views.jpg and check.jpg to {seg_dir}")


if __name__ == "__main__":
    main()
