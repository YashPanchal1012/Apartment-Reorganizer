"""Fill the hole a movable object leaves in the background, with Point'n Move's inpainting
(Huang et al., AAAI 2024, https://arxiv.org/abs/2311.16737, Sec. "Inpainting").

Runs between segment_brush.py and export_scene.py. Reads outputs/<scene>/params.pt and the object
selection, and writes outputs/<scene>_inpainted/, which export_scene.py reads as-is:

  python tools/inpaint_scene.py ethan_table_fullres --object globe
  python tools/export_scene.py ethan_table_fullres_inpainted --object globe

Several objects are inpainted together, each with its own selection (segment_brush.py --name):
  python tools/inpaint_scene.py ethan_table_new_fullres --object globe --object tin --object book \
      --out-scene ethan_table_new_fullres_multi_inpainted

--object takes NAME or NAME=ID, as in export_scene.py. Needs a CUDA GPU and `pip install lpips`.

Additions to the paper, all on by default, for objects that stand on a flat surface:
  - Grown selection (--grow): thin parts a click-based selection misses, like a stand's wire arc, are
    background Gaussians inside the object's outline and right next to its own. They join the object
    (in the output's selection.pt too), so they move with it instead of floating where it stood.
  - Plane depth (--depth plane): the hole's depth comes from the support plane under the object (a
    camera ray meets the plane) instead of LaMa's guess, and the new Gaussians start as flat discs on
    that plane. LaMa's depth is made up and puts new Gaussians off the surface as dark speckles.
  - One fill for all views (--fill texture): LaMa fills every view on its own, the fills disagree, and
    the fine-tune averages them into grain. On a plane one view's pixels map exactly onto another's, so
    the hole is filled once, kept as a texture on the plane, and copied into every other view; LaMa
    only fills what earlier views didn't see. The first fill matters most: of the views that see much
    of the hole, LaMa fills a dozen, and the one whose fill best matches the lit surface around it in
    color and grain wins (LaMa paints a hole with little around it flat grey). The new Gaussians start
    from that texture.
  - Shadow removal (--shadow-ratio): the shadow an object casts is baked into the surface's colour, so
    it stays behind when the object moves. Pixels near the object that look onto the plane and are much
    darker than the lit surface around them are found in every view and join the hole. Cells of the
    plane that look shadowed in most views that see them make up the shadow; the background Gaussians
    just above or under those cells (a dark shadow's Gaussians often sit off the surface) are hidden.
    The hole stays on the surface: shadow pixels past its edge, or behind something in front of it, are
    left as they are. How much darker each cell was is saved (params.pt's "inpaint_shadow"), so
    whatever moves the object can cast the shadow again at its new spot with cast_shadow().
  - Leftovers (--leftovers): bits of an object its selection missed, just past its outline, stay in
    the background. They draw small islands inside each view's hole, which LaMa copies into the fill as
    a smudge, and they float where the object stood once it moves. Small gaps the hole surrounds are
    closed, and background Gaussians near an object that the views see inside the hole nearly every
    time are hidden. Something real next to the object shows up outside the hole in other views and
    stays. A thin, square object like a book, whose corners reach past the grown selection's round
    outline, needs this.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import export_splats, rasterization
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from export_scene import SOLID, camera_up, fit_plane, horizontal, load_objects, object_geometry, selection_path

REPO = Path(__file__).resolve().parent.parent
LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
KEYS = ["means", "quats", "scales", "opacities", "sh0", "shN"]
C0 = 0.28209479177387814  # zeroth spherical harmonic


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder under outputs/ with params.pt and segmentation/")
    p.add_argument("--object", action="append", dest="objects", metavar="NAME[=ID]",
                   help="object whose hole to fill (repeatable; default: selection.pt)")
    p.add_argument("--out-scene", help="output folder under outputs/ (default: <scene>_inpainted)")
    p.add_argument("--contact", type=float, default=0.1,
                   help="object Gaussians within this share of its height of the background count as "
                        "touching it; only their region is inpainted (default 0.1)")
    p.add_argument("--steps", type=int, default=3000, help="fine-tuning steps (default 3000)")
    p.add_argument("--init-views", type=int, default=3,
                   help="views whose inpainted depth seeds the new Gaussians (default 3)")
    p.add_argument("--new-gaussians", type=int, default=60_000, help="new Gaussians at most (default 60000)")
    p.add_argument("--lambda-ssim", type=float, default=0.2)
    p.add_argument("--lambda-depth", type=float, default=1.0)
    p.add_argument("--lambda-lpips", type=float, default=1.0)
    p.add_argument("--depth", choices=["plane", "lama"], default="plane",
                   help="where the hole's depth comes from: the support plane under the object (default) "
                        "or LaMa run on the depth render, as in the paper")
    p.add_argument("--shadow-ratio", type=float, default=0.75,
                   help="surface pixels darker than this share of the lit surface around the object count "
                        "as its shadow and are inpainted too (default 0.75, which takes in the soft edge: "
                        "LaMa spreads any dark rim left at the hole's border across the fill; 0: keep the shadow)")
    p.add_argument("--shadow-radius", type=float, default=2.5,
                   help="look for the shadow within this many object radii of its base (default 2.5)")
    p.add_argument("--fill", choices=["texture", "views"], default="texture",
                   help="fill the hole once and copy it into every view through the support plane "
                        "(default; needs --depth plane), or let LaMa fill each view on its own, as in the paper")
    p.add_argument("--grow", type=float, default=0.15,
                   help="add background Gaussians inside the object's outline, above its base and within "
                        "this many object radii of its own Gaussians, to the object (default 0.15; 0: off)")
    p.add_argument("--leftovers", type=float, default=0.8,
                   help="hide background Gaussians near an object that at least this share of the views "
                        "that see them see inside the hole, and close small gaps the hole surrounds "
                        "(default 0.8; 0: off)")
    p.add_argument("--tune", choices=["new", "all"], default="new",
                   help="which Gaussians the fine-tune changes: only the new ones (default), or the whole "
                        "background as well. The losses only see crops around the hole, so with 'all' "
                        "background Gaussians that reach into a crop drift and smear in the other views")
    p.add_argument("--seed", type=int, default=5561)
    return p.parse_args()


# --- Helpers -----------------------------------------------------------------------------------

def refine_mask(mask):
    """Point'n Move's Algorithm 1: dilate (3x3, 3 times), keep the largest contour, fill it."""
    m = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return out.astype(bool)


def close_gaps(mask, max_area):
    """The mask with every gap it surrounds that is smaller than max_area pixels filled in."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
    h, w = mask.shape
    x, y, bw, bh, area = stats.T
    small = (area < max_area) & (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)  # not touching the border
    small[0] = False
    return mask | small[labels]


def box_around(mask, context, min_side=64):
    """(x0, y0, x1, y1) around a mask, `context` times its size, inside the image."""
    ys, xs = np.nonzero(mask)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    hw = max((xs.max() - xs.min() + 1) * context, min_side) / 2
    hh = max((ys.max() - ys.min() + 1) * context, min_side) / 2
    return (int(max(0, cx - hw)), int(max(0, cy - hh)),
            int(min(mask.shape[1], cx + hw)), int(min(mask.shape[0], cy + hh)))


@torch.no_grad()
def lama_fill(lama, image, hole, device, max_side=1024):
    """Fill `hole` in an HxWx3 float image in [0, 1] with LaMa, on a crop around it."""
    x0, y0, x1, y1 = box_around(hole, 2.5, min_side=96)
    crop, m = image[y0:y1, x0:x1], hole[y0:y1, x0:x1]
    s = min(1.0, max_side / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
    m_small = cv2.resize(m.astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    h, w = small.shape[:2]
    pad = ((0, -h % 8), (0, -w % 8))  # LaMa needs sides that are multiples of 8
    x = torch.from_numpy(np.pad(small, pad + ((0, 0),), mode="symmetric")).float().to(device)
    mt = torch.from_numpy(np.pad(m_small, pad, mode="symmetric")).float().to(device)
    out = lama(x.permute(2, 0, 1)[None], (mt > 0).float()[None, None])[0, :, :h, :w]
    out = out.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    if s < 1:
        out = cv2.resize(out, crop.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    filled = image.copy()
    filled[y0:y1, x0:x1][m] = out[m]
    return filled


def support_plane(xyz, opacity, obj, movable, up, rng):
    """The surface an object stands on, as {n, d (n.x = d), pivot on it, radius, height, footprint}.
    object_geometry fits a plane to what lies right under the object, which for a dark base and its
    shadow is often tilted: refit it to the solid surface out to 5 object radii, with a tight tolerance."""
    g = object_geometry(xyz, opacity, obj, movable, up, rng)
    R, H = g["radius"], g["height"]
    rad = np.linalg.norm(horizontal(xyz - g["pivot"], up), axis=1)
    h = (xyz - g["pivot"]) @ up
    near = ~movable & (opacity >= SOLID) & (rad < 5 * R) & (np.abs(h) < 0.4 * H)
    plane = fit_plane(xyz[near], up, 0.01 * H, rng, iters=2000) if near.sum() >= 30 else None
    n, d = plane if plane is not None else (g["up"], float(g["up"] @ g["pivot"]))
    pivot = g["pivot"] - (g["pivot"] @ n - d) * n
    # Where the surface actually is: cells of the plane (a twentieth of the object's radius) holding
    # Gaussians that lie in it. Past the surface's edge the plane is empty air.
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2, cell, reach = np.cross(n, e1), 0.05 * R, 8 * R
    rel = xyz - pivot
    on = ~movable & (np.abs(rel @ n) < 0.03 * H)
    uv = np.floor((rel[on] @ np.stack([e1, e2], axis=1) + reach) / cell).astype(int)
    size = int(2 * reach / cell)
    uv = uv[((uv >= 0) & (uv < size)).all(axis=1)]
    grid = np.zeros((size, size), dtype=np.uint8)
    grid[uv[:, 0], uv[:, 1]] = 1
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # Fill gaps the surface surrounds (a dark shadow's Gaussians often sit off the plane), then pull
    # the edge in a little so rays that graze past it don't count.
    outside = grid.copy()
    cv2.floodFill(outside, None, (0, 0), 2)
    grid[outside == 0] = 1
    edge = cv2.erode(grid, np.ones((3, 3), np.uint8), iterations=1)
    grid = cv2.erode(grid, np.ones((3, 3), np.uint8), iterations=3)
    return {"n": n, "d": d, "pivot": pivot, "radius": R, "height": H, "footprint": g["footprint_radius"],
            "refit": plane is not None, "axes": np.stack([e1, e2], axis=1), "cell": cell, "reach": reach,
            "grid": grid.astype(bool),
            # Out to the surface's edge: limits what gets inpainted. The tighter grid above is for
            # judging shadows, where a ray that grazes past the edge would see the floor.
            "grid_hole": edge.astype(bool)}


def plane_cells(points, pl):
    """Flat index of the grid cell each point falls in, seen from above the plane; -1 off the grid."""
    uv = np.floor(((points - pl["pivot"]) @ pl["axes"] + pl["reach"]) / pl["cell"]).astype(int)
    size = len(pl["grid"])
    inside = ((uv >= 0) & (uv < size)).all(axis=1)
    return np.where(inside, uv[:, 0] * size + uv[:, 1], -1)


def on_surface(hit, pl, grid="grid"):
    """Whether points of the plane lie on the surface (an occupied cell of pl[grid])."""
    cells = plane_cells(hit, pl)
    return (cells >= 0) & pl[grid].ravel()[np.maximum(cells, 0)]


def plane_hits(V, K, W, H, pl, grid="grid"):
    """Per pixel: depth (camera z) where its ray meets the plane (NaN if it never does in front of the
    camera, or meets it past the surface's edge), how far from the object's pivot that is, in object
    radii, the grid cell (-1: none), and the point itself (H x W x 3)."""
    ys, xs = np.mgrid[0:H, 0:W]
    rays = np.stack([xs + 0.5, ys + 0.5, np.ones_like(xs)], -1).reshape(-1, 3) @ np.linalg.inv(K).T  # z = 1
    dirs = rays @ V[:3, :3]  # camera to world: R^T d
    c = -V[:3, :3].T @ V[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (pl["d"] - c @ pl["n"]) / (dirs @ pl["n"])
    z[~(z > 0)] = np.nan
    hit = c + np.nan_to_num(dirs * z[:, None])
    cells = plane_cells(hit, pl)
    cells[~on_surface(hit, pl, grid) | np.isnan(z)] = -1
    z[cells < 0] = np.nan
    r = np.linalg.norm(horizontal(hit - pl["pivot"], pl["n"]), axis=1) / pl["radius"]
    return z.reshape(H, W), r.reshape(H, W), cells.reshape(H, W), hit.reshape(H, W, 3)


def shadow_pixels(rgb, depth, alpha, z, r, pl, ratio, radius):
    """The object's shadow in one view of the background without it: pixels that look onto the plane
    (rendered depth close to the plane's) within `radius` object radii, darker than `ratio` times the
    lit surface just outside that, and connected to the object's footprint. Returned with every
    surface pixel's brightness as a share of the lit surface's, and which pixels are surface; None if
    the view shows too little of the surface to judge."""
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    # On the surface: not much nearer than the plane (something stands in front), but maybe farther, as
    # the Gaussians of a dark shadow often sit well under the surface.
    zz = np.nan_to_num(z, nan=0.0)
    surface = np.isfinite(z) & (alpha > 0.5) & (depth > zz - 0.05 * zz) & (depth < zz + 0.4 * zz)
    ring = surface & (r > radius) & (r < radius + 1.5)
    if ring.sum() < 200:
        return None
    lit = max(float(np.median(lum[ring])), 1e-3)
    footprint = surface & (r < 1.1 * pl["footprint"] / pl["radius"])  # where it stood: always replaced
    dark = ((surface & (r < radius) & (lum < ratio * lit)) | footprint).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, label = cv2.connectedComponents(dark)
    seeds = np.unique(label[footprint & (dark > 0)])
    mask = np.isin(label, seeds[seeds > 0]).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool), lum / lit, surface


def grow_object(xyz, opacity, biggest, obj, others, pl, reach):
    """Background Gaussians that belong to the object but its selection missed (thin parts, like a
    stand's wire arc): inside its outline seen from above, from just over its base (lower down are the
    surface and whatever lies on it) to its top, within `reach` object radii of its own solid
    Gaussians, and small (a big one there is a floater that only passes by)."""
    R, H = pl["radius"], pl["height"]
    rel = xyz - pl["pivot"]
    h = rel @ pl["n"]
    rad = np.linalg.norm(horizontal(rel, pl["n"]), axis=1)
    cand = np.nonzero(~others & (rad < 1.2 * R) & (h > 0.12 * H) & (h < 1.1 * H) & (biggest < 0.25 * R))[0]
    dist, _ = cKDTree(xyz[obj & (opacity > 0.3)]).query(xyz[cand], distance_upper_bound=reach * R)
    grown = np.zeros(len(xyz), dtype=bool)
    grown[cand[np.isfinite(dist)]] = True
    return grown


def make_texture(pl, half, texel):
    """An empty texture on the plane: a square of side 2 * half around the pivot, in texels of side
    `texel`, with each texel's center in the world and whether it lies on the surface."""
    size = int(np.ceil(2 * half / texel))
    a = (np.arange(size) + 0.5) * texel - half
    centers = pl["pivot"] + a[:, None, None] * pl["axes"][:, 0] + a[None, :, None] * pl["axes"][:, 1]
    on = on_surface(centers.reshape(-1, 3), pl, "grid_hole").reshape(size, size)
    return {"half": half, "texel": texel, "centers": centers, "on": on,
            "rgb": np.zeros((size, size, 3), np.float32), "known": np.zeros((size, size), bool)}


def texture_to_view(tex, pl, hit):
    """Sample a texture at points of its plane (H x W x 3): colors and whether every texel used is known."""
    f = ((hit - pl["pivot"]) @ pl["axes"] + tex["half"]) / tex["texel"] - 0.5
    mx, my = f[..., 1].astype(np.float32), f[..., 0].astype(np.float32)
    rgb = cv2.remap(tex["rgb"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    known = cv2.remap(tex["known"].astype(np.float32), mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
    return rgb, known


def view_to_texture(tex, V, K, image, mask):
    """Fill the texture's unknown surface texels that land on `mask` pixels of a view with its colors."""
    p = tex["centers"] @ V[:3, :3].T + V[:3, 3]
    z = p[..., 2]
    uv = (p @ K.T)[..., :2] / np.where(z > 0, z, 1.0)[..., None] - 0.5  # pixel centers sit at +0.5
    mx, my = uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32)
    hit = cv2.remap(mask.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0) > 0
    new = hit & (z > 0) & tex["on"] & ~tex["known"]
    tex["rgb"][new] = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[new]
    tex["known"] |= new
    return int(new.sum())


def cast_shadow(params, shadow, offset, exclude):
    """Darken the surface where an object, moved by `offset` (world units, along its plane), casts the
    shadow inpainting took away. `shadow` is one entry of params.pt's "inpaint_shadow": the surface's
    brightness per plane cell around where the object stood, as a share of the lit surface's. A shadow
    keeps its place relative to the object when it slides (the light stays where it is); turning the
    object changes it little for a round one. Gaussians in `exclude` (the object) keep their colors.
    `params` holds raw tensors (means, sh0, shN); returns sh0 and shN darkened."""
    dev = params["means"].device
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)
    rel = params["means"] - t(np.asarray(shadow["pivot"]) + np.asarray(offset))
    h = rel @ t(shadow["n"])
    uv = torch.floor((rel @ t(shadow["axes"]) + float(shadow["reach"])) / float(shadow["cell"])).long()
    ratio = shadow["ratio"].to(dev)
    size = len(ratio)
    inside = ((uv >= 0) & (uv < size)).all(dim=1)
    # From under the surface (its semi-transparent layers) to just above it: not what stands on it.
    near = inside & (h > -0.5 * float(shadow["height"])) & (h < 0.05 * float(shadow["height"])) & ~exclude
    k = torch.ones(len(rel), device=dev)
    uv = uv.clamp(0, size - 1)
    k[near] = ratio[uv[near, 0], uv[near, 1]]
    sh0 = ((params["sh0"] * C0 + 0.5) * k[:, None, None] - 0.5) / C0
    return sh0, params["shN"] * k[:, None, None]


def flat_quats(n, count):
    """(w, x, y, z) quaternions that turn a Gaussian's local z axis onto the plane normal n."""
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    x, y, z, w = Rotation.from_matrix(np.stack([e1, np.cross(n, e1), n], axis=1)).as_quat()
    return torch.tensor([[w, x, y, z]], dtype=torch.float32).repeat(count, 1)


def ssim_map(a, b):
    """Per-pixel SSIM of two 1x3xHxW images (11x11 Gaussian window, as in 3DGS)."""
    g = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2))
    win = ((g[:, None] * g[None]) / g.sum() ** 2).expand(3, 1, 11, 11)
    blur = lambda x: F.conv2d(x, win, padding=5, groups=3)
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))


def write_selections(src, dst, n_old, n_new, grown):
    """Copy the selection files, with each object's grown Gaussians added to it (grown: object spec,
    NAME or NAME=ID, to mask), padded so the new Gaussians count as background. An object with its own
    selection (segmentation/NAME/selection.pt) gets its grown Gaussians there, and only there."""
    seg = src / "segmentation"
    files = {name: [] for name in ["selection.pt", "gg_object_ids.pt"] if (seg / name).exists()}
    for spec in grown:
        name, _, gg_id = spec.partition("=")
        path = seg / "gg_object_ids.pt" if gg_id else selection_path(src, name)
        files.setdefault(path.relative_to(seg).as_posix(), []).append(spec)
    written = []
    for rel, specs in files.items():
        saved = torch.load(seg / rel, map_location="cpu", weights_only=False)
        for spec in specs:
            m = torch.from_numpy(grown[spec])
            if spec.partition("=")[2]:
                saved["object_id"][m] = int(spec.partition("=")[2])
            else:
                saved["selected"] = saved["selected"] | m.to(saved["selected"].dtype)
        for key, v in saved.items():
            if torch.is_tensor(v) and v.ndim and len(v) == n_old:
                fill = -1 if key == "object_id" else 0  # -1: no Gaussian Grouping object
                saved[key] = torch.cat([v, torch.full((n_new,) + tuple(v.shape[1:]), fill, dtype=v.dtype)])
        (dst / "segmentation" / rel).parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, dst / "segmentation" / rel)
        written.append(rel)
    return written


# --- Main --------------------------------------------------------------------------------------

def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("Inpainting renders and fine-tunes with gsplat, which needs a CUDA GPU.")
    try:
        import lpips
    except ImportError:
        sys.exit("The inside-mask loss needs LPIPS: pip install lpips")
    device = torch.device("cuda")
    rng = np.random.default_rng(args.seed)

    scene_dir = REPO / "outputs" / args.scene
    out_name = args.out_scene or f"{args.scene}_inpainted"
    out_dir = REPO / "outputs" / out_name
    if out_dir.resolve() == scene_dir.resolve():
        sys.exit("--out-scene must differ from the scene: the input is never overwritten.")
    if not (scene_dir / "params.pt").exists():
        sys.exit(f"{scene_dir / 'params.pt'} not found: run tools/segment_brush.py first.")
    saved = torch.load(scene_dir / "params.pt", map_location="cpu", weights_only=True)
    P = {k: saved["params"][k].float().to(device) for k in KEYS}
    viewmats, Ks = saved["viewmats"].float().to(device), saved["Ks"].float().to(device)
    view_names = saved["view_names"]
    n = len(P["means"])
    sh_degree = int(round(np.sqrt(P["shN"].shape[1] + 1))) - 1
    W, H = int(round(2 * Ks[0, 0, 2].item())), int(round(2 * Ks[0, 1, 2].item()))
    specs = args.objects or ["object"]
    masks = load_objects(scene_dir, specs, n)
    print(f"{args.scene}: {n:,} Gaussians, {len(view_names)} views at {W}x{H}; inpainting under {', '.join(masks)}")

    # --- 0. Support planes, and thin parts the selections missed --------------------------------
    xyz = P["means"].cpu().numpy()
    opacity = torch.sigmoid(P["opacities"]).cpu().numpy()
    up = camera_up(viewmats.cpu().numpy().astype(np.float64))
    biggest = torch.exp(P["scales"]).max(dim=1).values.cpu().numpy()
    taken = np.logical_or.reduce(list(masks.values()))
    planes, grown = [], {}
    for spec, name in zip(specs, list(masks)):
        pl = support_plane(xyz.astype(np.float64), opacity, masks[name], taken, up, rng)
        planes.append(pl)
        g = np.zeros(n, dtype=bool)
        if args.grow > 0:
            g = grow_object(xyz.astype(np.float64), opacity, biggest, masks[name], taken, pl, args.grow)
            taken |= g
            masks[name] = masks[name] | g
        grown[spec] = g
        tilt = np.degrees(np.arccos(np.clip(pl["n"] @ up, -1, 1)))
        print(f"  {name}: support plane {tilt:.1f} deg from level{'' if pl['refit'] else ' (not refit)'}; "
              f"grew by {g.sum():,} Gaussians")
    sel_np = np.logical_or.reduce(list(masks.values()))
    sel = torch.from_numpy(sel_np).to(device)

    def render(p, i, colors=None, mode="RGB", box=None):
        """Render Gaussians `p` (raw parameters) from view i, or the part of it inside box."""
        K, w, h = Ks[i], W, H
        if box is not None:
            x0, y0, x1, y1 = box
            K = K.clone()
            K[0, 2] -= x0
            K[1, 2] -= y0
            w, h = x1 - x0, y1 - y0
        out, alpha, _ = rasterization(
            means=p["means"], quats=p["quats"], scales=torch.exp(p["scales"]),
            opacities=torch.sigmoid(p["opacities"]),
            colors=torch.cat([p["sh0"], p["shN"]], 1) if colors is None else colors,
            sh_degree=sh_degree if colors is None else None, render_mode=mode,
            viewmats=viewmats[i:i + 1], Ks=K[None], width=w, height=h, packed=False)
        return out[0], alpha[0, ..., 0]

    # --- 1. Prune: keep only the object's Gaussians that touch the rest of the scene -------------
    # Exposed regions appear where the object meets the scene; elsewhere other views saw what it hid.
    bg_tree = cKDTree(xyz[~sel_np & (opacity > 0.3)])
    contact = np.zeros(n, dtype=bool)
    spots = []
    for name, m in masks.items():
        idx = np.nonzero(m)[0]
        h = xyz[idx] @ up
        height = np.percentile(h, 99) - np.percentile(h, 1)
        dist, _ = bg_tree.query(xyz[idx], distance_upper_bound=args.contact * height)
        contact[idx[np.isfinite(dist)]] = True
        center = xyz[idx].mean(axis=0)
        flat = np.linalg.norm((xyz[idx] - center) - np.outer((xyz[idx] - center) @ up, up), axis=1)
        spots.append((center, np.percentile(flat, 95), height))
        print(f"  {name}: {np.isfinite(dist).sum():,} of {len(idx):,} Gaussians touch the scene")
    Vs, Kn = viewmats.cpu().numpy().astype(np.float64), Ks.cpu().numpy().astype(np.float64)

    def plane_view(i, grid="grid_hole"):
        """The support planes in view i, where they lie near an object: per pixel the nearest one's depth
        (NaN: none) and index (-1), and every plane's ray hits."""
        best, which, hits = np.full((H, W), np.nan), np.full((H, W), -1), []
        for k, pl in enumerate(planes):
            z, r, _, hit = plane_hits(Vs[i], Kn[i], W, H, pl, grid)
            z = np.where(r < args.shadow_radius + 1.0, z, np.nan)
            closer = np.isfinite(z) & ~(z >= best)  # a NaN best counts as farther
            best[closer], which[closer] = z[closer], k
            hits.append(hit)
        return best.astype(np.float32), which, hits

    # --- 1b. Shadows: find them in the renders, vote on the plane, hide what lies there ----------
    P_orig = P  # unchanged, for the report
    shadow = np.zeros(n, dtype=bool)
    shadow_px = {}  # view -> its shadow pixels, which join that view's hole
    shadow_info = []  # per plane, how dark its shadow was, for cast_shadow()
    if args.shadow_ratio > 0:
        started = time.perf_counter()
        bg_only = {k: v[~sel] for k, v in P.items()}
        seen = [np.zeros(pl["grid"].size) for pl in planes]  # surface pixels per plane cell, all views
        dark = [np.zeros(pl["grid"].size) for pl in planes]  # of which in a shadow
        lum = [np.zeros(pl["grid"].size) for pl in planes]  # their brightness, as a share of the lit surface's
        for i in range(len(view_names)):
            with torch.no_grad():
                rgbd, alpha = render(bg_only, i, mode="RGB+ED")
            rgb, depth = rgbd[..., :3].clamp(0, 1).cpu().numpy(), rgbd[..., 3].cpu().numpy()
            a = alpha.cpu().numpy()
            mask = np.zeros((H, W), dtype=bool)
            for k, pl in enumerate(planes):
                z, r, cells, _ = plane_hits(Vs[i], Kn[i], W, H, pl)
                found = shadow_pixels(rgb, depth, a, z, r, pl, args.shadow_ratio, args.shadow_radius)
                if found is None:
                    continue
                m, share, surface = found
                mask |= m
                look = (cells >= 0) & (r < args.shadow_radius)
                seen[k] += np.bincount(cells[look], minlength=pl["grid"].size)
                dark[k] += np.bincount(cells[look & m], minlength=pl["grid"].size)
                lum[k] += np.bincount(cells[look], weights=np.where(surface, share, 1.0)[look],
                                      minlength=pl["grid"].size)
            if mask.any():
                shadow_px[i] = mask
        for k, pl in enumerate(planes):
            size = len(pl["grid"])
            cells = ((dark[k] >= 0.5 * seen[k]) & (seen[k] > 0)).reshape(size, size).astype(np.uint8)
            cells = cv2.morphologyEx(cells, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).ravel().astype(bool)
            idx = plane_cells(xyz.astype(np.float64), pl)
            h = (xyz - pl["pivot"]) @ pl["n"]
            # From under the surface (where a dark shadow's Gaussians drift) to just above it (a base
            # plate the segmentation missed), and never the objects themselves.
            shadow |= ~sel_np & (idx >= 0) & cells[np.maximum(idx, 0)] & (h > -0.5 * pl["height"]) & (h < 0.15 * pl["height"])
            print(f"  shadow: {cells.sum():,} plane cells ({cells.sum() * pl['cell'] ** 2 / (np.pi * pl['radius'] ** 2):.1f}x "
                  f"the object's footprint area)")
            # How dark: mean brightness share over the shadow's cells, eased out to 1 past its edge.
            share = np.where(seen[k] > 0, lum[k] / np.maximum(seen[k], 1), 1.0).clip(0, 1)
            inner = cv2.dilate(cells.reshape(size, size).astype(np.uint8), np.ones((3, 3), np.uint8))
            ratio = np.where(inner > 0, share.reshape(size, size), 1.0).astype(np.float32)
            ratio = cv2.GaussianBlur(ratio, (0, 0), 1.5).clip(0, 1)
            shadow_info.append({"ratio": torch.from_numpy(ratio), "pivot": torch.from_numpy(pl["pivot"]),
                                "n": torch.from_numpy(pl["n"]), "axes": torch.from_numpy(pl["axes"]),
                                "cell": float(pl["cell"]), "reach": float(pl["reach"]),
                                "height": float(pl["height"])})
        P = dict(P)
        P["opacities"] = P["opacities"].clone()
        P["opacities"][torch.from_numpy(shadow).to(device)] = -9.0  # hidden; indices stay as they were
        del bg_only
        torch.cuda.empty_cache()
        print(f"Shadow found in {len(shadow_px)} views; hid {shadow.sum():,} Gaussians over it "
              f"({time.perf_counter() - started:.0f} s).")
    shadow_bg = {k: v[~sel] for k, v in P_orig.items()}
    shadow_colors = torch.from_numpy(shadow[~sel_np]).float().to(device)[:, None]

    keep_pruned = ~sel_np | contact
    pruned_p = {k: v[torch.from_numpy(keep_pruned).to(device)] for k, v in P.items()}
    touching = [torch.from_numpy((contact & m)[keep_pruned]).float().to(device)[:, None] for m in masks.values()]
    # The surface's layer: background Gaussians from well under the plane (a dark shadow's drift there)
    # to just above it (not a book lying on it), around the objects. A pixel that sees mostly these
    # looks onto the surface.
    layer = np.zeros(n, dtype=bool)
    for pl in planes:
        rel = xyz.astype(np.float64) - pl["pivot"]
        h = rel @ pl["n"]
        rad = np.linalg.norm(horizontal(rel, pl["n"]), axis=1)
        layer |= (h > -pl["height"]) & (h < 0.04 * pl["height"]) & (rad < (args.shadow_radius + 1.5) * pl["radius"])
    layer_colors = torch.from_numpy(layer[~sel_np]).float().to(device)[:, None]
    # What LaMa fills with a texture: the background with the objects all gone. The pruned scene keeps
    # bits of them outside the hole (Algorithm 1 keeps one region), and LaMa copies them into the fill.
    clean_p = {k: v[~sel] for k, v in P.items()}

    # --- 2. Masks, and LaMa on the pruned scene's RGB and depth renders --------------------------
    lama_path = REPO / "checkpoints" / "big-lama.pt"
    if not lama_path.exists():
        lama_path.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file(LAMA_URL, str(lama_path))
    if not hasattr(torch.jit, "load"):
        sys.exit(f"LaMa's weights are TorchScript, which PyTorch {torch.__version__} can't load: "
                 "use the PyTorch version gsplat was installed with.")
    lama = torch.jit.load(str(lama_path), map_location=device).eval()

    # Leftovers: background Gaussians just past an object, above its surface, which the views may
    # only ever see inside the hole.
    loose = np.zeros(n, dtype=bool)
    if args.leftovers > 0:
        for pl in planes:
            rel = xyz.astype(np.float64) - pl["pivot"]
            h = rel @ pl["n"]
            rad = np.linalg.norm(horizontal(rel, pl["n"]), axis=1)
            loose |= (h > 0.04 * pl["height"]) & (h < 1.1 * pl["height"]) & (rad < 1.5 * pl["radius"])
        loose &= ~sel_np & ~shadow
    loose_ids = np.nonzero(loose)[0]
    loose_seen, loose_in = np.zeros(len(loose_ids)), np.zeros(len(loose_ids))

    # 2a. Each view's hole, and the part of it that looks onto the support plane.
    holes, planar, rings, flat_px, texel_px = {}, {}, {}, {}, []
    started = time.perf_counter()
    with torch.no_grad():
        for i in range(len(view_names)):
            rgbd, alpha = render(pruned_p, i, mode="RGB+ED")
            silhouette = render(P, i, colors=sel.float()[:, None])[0][..., 0] > 0.2
            core = np.zeros((H, W), dtype=bool)
            for colors in touching:  # refine per object, so each keeps its own largest region
                # The touching Gaussians, plus holes: pixels the pruned scene leaves see-through.
                m = (render(pruned_p, i, colors=colors)[0][..., 0] > 0.3) | ((alpha < 0.5) & silhouette)
                m = m.cpu().numpy()
                if m.sum() >= 50:
                    core |= refine_mask(m)
            # Pixels that really look onto the surface: in the background (shadow and all, object out of
            # the way) they see mostly its layer. Not past the surface's edge, where the plane's grid can
            # reach a little too far, nor behind anything that stands in front of it.
            zp, _, _ = plane_view(i)
            surface = np.isfinite(zp) & (render(shadow_bg, i, colors=layer_colors)[0][..., 0] > 0.5).cpu().numpy()
            hole = core.copy()
            if shadow.any():  # where the hidden shadow Gaussians drew, with the object out of the way
                cover = (render(shadow_bg, i, colors=shadow_colors)[0][..., 0] > 0.3).cpu().numpy()
                if cover.sum() >= 50:
                    hole |= surface & (cv2.dilate(cover.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0)
            if i in shadow_px:  # grown by 1.5% of the image, past the rest of the soft edge
                grow = max(3, round(0.015 * max(H, W)))
                hole |= surface & (cv2.dilate(shadow_px[i].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=grow) > 0)
            gaps = np.zeros_like(hole)
            if args.leftovers > 0:
                gaps = close_gaps(hole, 0.0025 * H * W) & ~hole
                hole |= gaps
                if len(loose_ids):  # which leftovers this view sees, and whether inside the hole
                    cam = xyz[loose_ids] @ Vs[i][:3, :3].T + Vs[i][:3, 3]
                    uv = cam @ Kn[i].T
                    with np.errstate(divide="ignore", invalid="ignore"):
                        px = np.floor(uv[:, :2] / uv[:, 2:]).astype(np.int64)
                    ok = (cam[:, 2] > 0) & (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
                    depth = rgbd[..., 3].cpu().numpy()
                    ok[ok] &= cam[ok, 2] <= 1.05 * depth[px[ok, 1], px[ok, 0]]  # not behind what the view shows
                    loose_seen += ok
                    loose_in[ok] += hole[px[ok, 1], px[ok, 0]]
            if hole.sum() < 50:
                continue
            holes[i] = hole
            # Where the object stood the surface under it may be missing, but the plane is still there.
            planar[i] = hole & np.isfinite(zp) & (surface | core | gaps)
            flat_px[i] = int(planar[i].sum())
            if flat_px[i] >= 50:  # how big a pixel is on the surface here
                texel_px.append(float(np.median(zp[planar[i]])) / float(Kn[i][0, 0]))
            # The lit surface just around the hole, to judge LaMa's fills by.
            rings[i] = surface & ~hole & (cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=20) > 0)
    if not holes:
        sys.exit("No view shows a region to inpaint: check the selection or raise --contact.")
    leftover = np.zeros(n, dtype=bool)
    leftover[loose_ids[(loose_seen >= 3) & (loose_in >= args.leftovers * loose_seen)]] = True
    if leftover.any():
        P = dict(P)
        P["opacities"] = P["opacities"].clone()
        P["opacities"][torch.from_numpy(leftover).to(device)] = -9.0  # hidden, like the shadow's
        clean_p = {k: v[~sel] for k, v in P.items()}
        pruned_p = {k: v[torch.from_numpy(keep_pruned).to(device)] for k, v in P.items()}
    print(f"Hid {leftover.sum():,} leftover Gaussians the views see only inside the hole "
          f"(of {len(loose_ids):,} near the objects).")

    def fill_score(rgb_f, i):
        """How unlike the lit surface just around the hole LaMa's fill of view i is (lower is better), in
        mean color and in grain (CIELAB): LaMa paints a hole with little around it flat grey."""
        ring = rings[i]
        if ring.sum() < 200 or planar[i].sum() < 200:
            return np.inf
        lab = cv2.cvtColor(rgb_f.astype(np.float32), cv2.COLOR_RGB2Lab)
        a, b = lab[planar[i]], lab[ring]
        grain = abs(np.log((a[:, 0].std() + 1) / (b[:, 0].std() + 1)))
        return float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)) + 10 * grain)

    # 2b. Fill them. With a texture, the first view is the one LaMa fills best of those that see the
    # most of the hole on the plane; then views go from most to least, each copying in what the views
    # before it filled and LaMa filling only the rest.
    textured = args.fill == "texture" and args.depth == "plane" and bool(texel_px)
    textures, first, side = [], {}, 1024
    if textured:
        half = (args.shadow_radius + 1.0) * max(pl["radius"] for pl in planes)
        texel = max(min(texel_px), 2 * half / 2048)  # as fine as the closest view, at most 2048 texels a side
        textures = [make_texture(pl, (args.shadow_radius + 1.0) * pl["radius"], texel) for pl in planes]
        order = sorted(holes, key=lambda i: -flat_px[i])
        candidates = [i for i in order if flat_px[i] >= 0.25 * flat_px[order[0]]][:12]
        tried = []
        with torch.no_grad():
            for i in candidates:
                rgb = render(clean_p, i)[0].clamp(0, 1).cpu().numpy()
                for s in (1024, 512):
                    f = lama_fill(lama, rgb, holes[i], device, max_side=s)
                    tried.append((fill_score(f, i), i, s, f))
        score, best, side, fill = min(tried, key=lambda t: t[0])
        first = {best: fill}
        # Only the candidates write to the texture, best fill first: a fill a later view got wrong would
        # otherwise stay in it for good. The other views copy it and fill only what it lacks.
        writers = [i for _, i, _, _ in sorted((t for t in tried if t[2] == side), key=lambda t: t[0])]
        order = writers + [i for i in order if i not in writers]
        print(f"First fill: {view_names[best]} at {side} px (score {score:.1f}; "
              f"{len(candidates)} views tried, scores {min(t[0] for t in tried):.1f} to {max(t[0] for t in tried):.1f}).")
    else:
        order = sorted(holes)
    targets = {}
    with torch.no_grad():
        for i in order:
            hole = holes[i]
            rgbd, alpha = render(clean_p if textured else pruned_p, i, mode="RGB+ED")
            rgb = rgbd[..., :3].clamp(0, 1).cpu().numpy()
            depth = rgbd[..., 3].cpu().numpy()
            zp, which, hits = plane_view(i)
            if textured:
                base, copied = rgb.copy(), np.zeros((H, W), dtype=bool)
                for k, tex in enumerate(textures):
                    here = planar[i] & (which == k)
                    if not here.any():
                        continue
                    col, known = texture_to_view(tex, planes[k], hits[k])
                    base[here & known] = col[here & known]
                    copied |= here & known
                rest = hole & ~copied
                if i in first:
                    rgb_f = first[i]
                else:
                    rgb_f = lama_fill(lama, base, rest, device, max_side=side) if rest.sum() >= 20 else base
                for k, tex in enumerate(textures):
                    if i in writers:
                        view_to_texture(tex, Vs[i], Kn[i], rgb_f, rest & planar[i] & (which == k))
            else:
                rgb_f = lama_fill(lama, rgb, hole, device)
            known = ~hole & (alpha.cpu().numpy() > 0.5)
            if args.depth == "lama":
                lo, hi = np.percentile(depth[known], [1, 99]) if known.any() else (0.0, 1.0)
                d01 = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
                d_f = lama_fill(lama, np.repeat(d01[..., None], 3, axis=2), hole, device).mean(axis=2)
                d_f = d_f * (hi - lo) + lo
                filled = hole
            else:  # the plane where the hole looks onto it; no depth target where it doesn't
                filled = planar[i]
                d_f = np.where(filled, zp, depth).astype(np.float32)
            x0, y0, x1, y1 = box = box_around(hole, 1.5)
            crop = lambda a: torch.from_numpy(np.ascontiguousarray(a[y0:y1, x0:x1])).to(device)
            targets[i] = {"box": box, "hole": crop(hole), "rgb": crop(rgb_f).float(), "depth": crop(d_f).float(),
                          "depth_ok": crop(known | filled), "full_rgb": rgb_f, "full_depth": d_f,
                          "full_hole": hole, "full_filled": filled}
    del lama
    torch.cuda.empty_cache()
    print(f"Inpainted RGB and depth in {len(targets)} views in {time.perf_counter() - started:.0f} s"
          + (f"; texture of {sum(int(t['known'].sum()) for t in textures):,} texels of "
             f"{textures[0]['texel'] / planes[0]['radius']:.4f} object radii." if textured else "."))

    # --- 3. New Gaussians: from the texture, or reprojected inpainted depth and color of a few views
    if textured:
        init_ids = order[:args.init_views]  # the report shows the views that made the texture
        total = sum(int((t["known"] & t["on"]).sum()) for t in textures)
        stride = max(1, int(np.ceil(np.sqrt(total / args.new_gaussians))))
        new_xyz, new_rgb, new_size = [], [], []
        for tex in textures:
            m = tex["known"] & tex["on"]
            m[np.arange(len(m)) % stride != 0] = False
            m[:, np.arange(len(m)) % stride != 0] = False
            new_xyz.append(tex["centers"][m])
            new_rgb.append(tex["rgb"][m])
            new_size.append(np.full(int(m.sum()), 0.7 * stride * tex["texel"]))
        source = f"the texture (every {stride} texels)"
    else:
        by_size = sorted(sorted(targets, key=lambda i: -targets[i]["full_hole"].sum())[:3 * args.init_views])
        pick = np.linspace(0, len(by_size) - 1, min(args.init_views, len(by_size))).round().astype(int)
        init_ids = sorted({by_size[k] for k in pick})
        per_view = args.new_gaussians // len(init_ids)
        new_xyz, new_rgb, new_size = [], [], []
        for i in init_ids:
            t = targets[i]
            ys, xs = np.nonzero(t["full_filled"])
            stride = max(1, int(np.sqrt(len(ys) / per_view)))
            keep = (ys % stride == 0) & (xs % stride == 0)
            ys, xs = ys[keep], xs[keep]
            z = t["full_depth"][ys, xs].astype(np.float64)
            K = Ks[i].cpu().numpy().astype(np.float64)
            V = viewmats[i].cpu().numpy().astype(np.float64)
            cam = np.linalg.solve(K, np.stack([xs + 0.5, ys + 0.5, np.ones(len(xs))])) * z
            X = (V[:3, :3].T @ (cam - V[:3, 3:])).T
            ok = (z > 0) & np.isfinite(z)
            if args.depth == "lama":  # drop depths LaMa made up far from every object's spot: only floaters
                near = np.zeros(len(X), dtype=bool)
                for center, radius, height in spots:
                    d = X - center
                    near |= (np.linalg.norm(d - np.outer(d @ up, up), axis=1) < 2 * radius) & (np.abs(d @ up) < 1.5 * height)
                ok &= near
            new_xyz.append(X[ok])
            new_rgb.append(t["full_rgb"][ys[ok], xs[ok]])
            new_size.append(0.7 * stride * z[ok] / K[0, 0])
        source = ", ".join(view_names[i] for i in init_ids)
    new_xyz, new_rgb, new_size = map(np.concatenate, (new_xyz, new_rgb, new_size))
    n_new = len(new_xyz)
    if n_new == 0:
        sys.exit("Reprojection gave no new Gaussians near the object.")
    size = torch.tensor(new_size, dtype=torch.float32).clamp(min=1e-7)[:, None]
    if args.depth == "plane":  # flat discs lying in the plane each new Gaussian came from
        which = np.argmin([np.abs(new_xyz @ pl["n"] - pl["d"]) for pl in planes], axis=0)
        quats = torch.zeros(n_new, 4)
        for k, pl in enumerate(planes):
            quats[torch.from_numpy(which == k)] = flat_quats(pl["n"], int((which == k).sum()))
        scales = torch.log(size * torch.tensor([[1.0, 1.0, 0.1]]))
    else:
        quats, scales = torch.tensor([[1.0, 0, 0, 0]]).repeat(n_new, 1), torch.log(size).repeat(1, 3)
    patch = {"means": torch.tensor(new_xyz, dtype=torch.float32), "scales": scales, "quats": quats,
             "opacities": torch.logit(torch.full((n_new,), 0.7)),
             "sh0": torch.tensor((new_rgb - 0.5) / C0, dtype=torch.float32)[:, None, :],
             "shN": torch.zeros(n_new, P["shN"].shape[1], 3)}
    print(f"Made {n_new:,} new Gaussians from {source}.")

    # --- 4. Fine-tune the background (the object stays as it is) -------------------------------
    if args.tune == "all":
        trained = torch.nn.ParameterDict({k: torch.cat([P[k][~sel], patch[k].to(device)]) for k in KEYS})
        current = lambda: trained
    else:  # the original background stays exactly as trained; only the patch learns
        frozen = {k: P[k][~sel] for k in KEYS}
        trained = torch.nn.ParameterDict({k: patch[k].to(device) for k in KEYS})
        current = lambda: {k: torch.cat([frozen[k], trained[k]]) for k in KEYS}
    centers = np.stack([-V[:3, :3].T @ V[:3, 3] for V in viewmats.cpu().numpy()])
    extent = 1.1 * float(np.max(np.linalg.norm(centers - centers.mean(axis=0), axis=1)))
    lrs = {"means": 1.6e-4 * extent, "sh0": 2.5e-3, "shN": 2.5e-3 / 20,  # the 3DGS paper's rates
           "opacities": 0.05, "scales": 5e-3, "quats": 1e-3}
    opt = torch.optim.Adam([{"params": [trained[k]], "lr": lr} for k, lr in lrs.items()], eps=1e-15)
    lpips_net = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    for q in lpips_net.parameters():
        q.requires_grad_(False)
    view_ids = list(targets)
    started = time.perf_counter()
    for step in range(args.steps):
        opt.param_groups[0]["lr"] = lrs["means"] * 0.01 ** (step / max(args.steps - 1, 1))  # 3DGS decay
        i = int(rng.choice(view_ids))
        t = targets[i]
        out, _ = render(current(), i, mode="RGB+ED", box=t["box"])
        rgb, depth = out[..., :3].clamp(0, 1), out[..., 3]
        outside = (~t["hole"]).float()
        # Eq. 8: L1 and SSIM outside the mask.
        a, b = rgb.permute(2, 0, 1)[None], t["rgb"].permute(2, 0, 1)[None]
        l1 = ((rgb - t["rgb"]).abs().mean(-1) * outside).sum() / outside.sum().clamp(min=1)
        d_ssim = ((1 - ssim_map(a, b)[0].mean(0)) * outside).sum() / outside.sum().clamp(min=1)
        loss = (1 - args.lambda_ssim) * l1 + args.lambda_ssim * d_ssim
        # Eq. 9: L1 on depth (divided by the scene's size, so the weight doesn't depend on its units).
        ok = t["depth_ok"].float()
        loss = loss + args.lambda_depth * ((depth - t["depth"]).abs() * ok).sum() / ok.sum().clamp(min=1) / extent
        # Eq. 10: LPIPS on the mask's bounding box.
        ys, xs = torch.nonzero(t["hole"], as_tuple=True)
        ch, cw = t["hole"].shape
        # At least 32 px a side (LPIPS's VGG pools it down five times), inside the crop: a box padded past
        # the crop's edge would be cut to a sliver.
        y1, x1 = min(max(int(ys.max()) + 1, int(ys.min()) + 32), ch), min(max(int(xs.max()) + 1, int(xs.min()) + 32), cw)
        y0, x0 = max(0, min(int(ys.min()), y1 - 32)), max(0, min(int(xs.min()), x1 - 32))
        a, b = a[..., y0:y1, x0:x1] * 2 - 1, b[..., y0:y1, x0:x1] * 2 - 1
        s = min(1.0, 384 / max(a.shape[-2:]))  # LPIPS on at most 384 px, for speed
        s = min(1.0, max(s, 32 / min(a.shape[-2:])))  # but never under 32 px on the short side
        if s < 1:
            a = F.interpolate(a, scale_factor=s, mode="bilinear", align_corners=False)
            b = F.interpolate(b, scale_factor=s, mode="bilinear", align_corners=False)
        loss = loss + args.lambda_lpips * lpips_net(a, b).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 250 == 0 or step == args.steps - 1:
            print(f"Step {step:5d}: loss {loss.item():.4f}, {time.perf_counter() - started:.0f} s", flush=True)
    del lpips_net, opt

    # --- Save: original order with the tuned background, new Gaussians last --------------------
    n_bg = int((~sel).sum())
    with torch.no_grad():
        bg = current()
        kept = torch.sigmoid(bg["opacities"][n_bg:]) > 0.02  # drop new Gaussians that faded out
        result = {}
        for k in KEYS:
            v = P[k].clone()
            v[~sel] = bg[k][:n_bg].detach()
            result[k] = torch.cat([v, bg[k][n_bg:].detach()[kept]]).cpu()
    n_patch = int(kept.sum())
    print(f"Fine-tuned in {time.perf_counter() - started:.0f} s; kept {n_patch:,} of {n_new:,} new Gaussians.")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    report = out_dir / "segmentation" / "inpaint"
    report.mkdir(parents=True)
    patch_mask = torch.cat([torch.zeros(n, dtype=torch.bool), torch.ones(n_patch, dtype=torch.bool)])
    hidden = torch.cat([torch.from_numpy(shadow | leftover), torch.zeros(n_patch, dtype=torch.bool)])
    torch.save({**saved, "params": result, "inpaint_patch": patch_mask, "inpaint_hidden": hidden,
                "inpaint_shadow": shadow_info,
                "inpainted_from": args.scene},
               out_dir / "params.pt")
    written = write_selections(scene_dir, out_dir, n, n_patch, grown)

    # Check image: background before, LaMa's target, background after, in the init views.
    bg_rows = torch.cat([~torch.from_numpy(sel_np), torch.ones(n_patch, dtype=torch.bool)])
    after = {k: v[bg_rows].to(device) for k, v in result.items()}
    before = {k: v[~sel] for k, v in P_orig.items()}
    rows = []
    with torch.no_grad():
        for i in init_ids:
            row = [render(before, i)[0], torch.from_numpy(targets[i]["full_rgb"]).float().to(device), render(after, i)[0]]
            row = (torch.cat(row, dim=1).clamp(0, 1) * 255).byte().cpu().numpy()
            for k, label in enumerate(["background before", "LaMa target", "background after"]):
                cv2.putText(row, label, (12 + k * W, int(40 * W / 1280)), cv2.FONT_HERSHEY_SIMPLEX,
                            1.1 * W / 1280, (255, 255, 0), max(1, round(2 * W / 1280)))
            rows.append(cv2.resize(row, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(report / "before_after.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    export_splats(**{k: v.cpu() for k, v in after.items()}, format="ply",
                  save_to=str(report / "background_inpainted.ply"))
    (report / "settings.json").write_text(json.dumps(
        {**{k: v for k, v in vars(args).items() if k != "out_scene"}, "objects": list(masks),
         "inpainted_views": len(targets), "init_views": [view_names[i] for i in init_ids],
         "new_gaussians_kept": n_patch, "shadow_gaussians_hidden": int(shadow.sum()),
         "leftover_gaussians_hidden": int(leftover.sum()),
         "grown_gaussians": {s: int(g.sum()) for s, g in grown.items()}, "textured": textured}, indent=2))
    print(f"Wrote {out_dir} (params.pt, {', '.join(written)}, inpaint/before_after.jpg)")
    print(f"Next: python tools/export_scene.py {out_name} {' '.join('--object ' + o for o in args.objects or [])}".rstrip())


if __name__ == "__main__":
    main()
