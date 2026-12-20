"""Export a trained scene for the web viewer in web/.

Reads outputs/<scene>/params.pt and one or more object selections, and writes web/scenes/<scene>/:
  background.spz      every Gaussian that is not a movable object
  <object>.spz        one file per movable object
  collision.dat       obstacles for the viewer's collision check (see tools/collision.py)
  scene.json          where everything goes in the viewer, the support plane, photo cameras, each
                      object's collision body and the surface it can stand on, and, for a scene that
                      tools/inpaint_scene.py inpainted, the shadow each object casts
It also adds the scene to web/scenes/index.json, the list the viewer's scene picker reads.

params.pt comes from tools/segment_brush.py for a Brush splat, from tools/inpaint_scene.py for an
inpainted scene, or from notebooks/CSCI_5561_Final_Project.ipynb for the notebook's gsplat splat.

The background is also culled: Gaussians the training photos barely see, mostly floaters that smear
across views away from the photos, are dropped. On ethan_table that halves the background with no
loss on the held-out photos. Movable objects lose the wisps that float apart from their solid body,
which are mostly bits of nearby things that the segmentation's masks pulled in. The background loses
the pieces of each object that the segmentation missed, which would otherwise hang in mid-air where
the object stood once it is moved.

The splat files stay in COLMAP coordinates; scene.json holds the transforms that place them in the
viewer's frame (origin at the first object's pivot, y up along its support plane's normal). Keeping
the files untransformed means view-dependent color (spherical harmonics) never has to be rotated.

Usage (from the repo root, with the project's .venv):
  python tools/export_scene.py ethan_table --object globe
  python tools/export_scene.py ethan_table --object globe=17 --object lamp=93
  # the same scene twice, unculled and culled, as two entries in the viewer:
  python tools/export_scene.py ethan_table --object globe --cull 0 --min-views 0 --min-opacity 0
  python tools/export_scene.py ethan_table --object globe --name ethan_table_culled

  # an inpainted scene (tools/inpaint_scene.py writes outputs/<scene>_inpainted):
  python tools/export_scene.py ethan_table_new_fullres_inpainted --object globe

--object NAME uses outputs/<scene>/segmentation/NAME/selection.pt (the click-based segmentation,
saved by tools/segment_brush.py --name NAME), or segmentation/selection.pt if there is none, so a
scene with several objects gives each its own selection:
  python tools/export_scene.py ethan_table_new_fullres_multi_inpainted --object globe --object tin --object book
--object NAME=ID uses Gaussian Grouping's outputs/<scene>/segmentation/gg_object_ids.pt.
"""
import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from gsplat import export_splats
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from collision import BISECTION_STEPS, BODY_MARGIN, CONTACT_TOL, SIGMA_SCALE, collision_data

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
SOLID = 0.3  # Gaussians at least this opaque count as solid for the geometry below (as in the notebook)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder name under outputs/, e.g. ethan_table")
    p.add_argument("--object", action="append", dest="objects", metavar="NAME[=ID]",
                   help="a movable object (repeatable). Default: one object named 'object' from selection.pt")
    p.add_argument("--title", help="name shown in the viewer's scene picker")
    p.add_argument("--name", help="folder under web/scenes and id in the viewer (default: the scene name). "
                                  "Use it to export one scene several ways, e.g. with and without culling")
    p.add_argument("--min-opacity", type=float, default=0.02,
                   help="drop background Gaussians below this opacity (default 0.02: no visible change)")
    p.add_argument("--cull", type=float, default=0.5,
                   help="drop this share of the background Gaussians that contribute least to the training "
                        "photos (default 0.5; 0 turns culling off). Needs a CUDA GPU")
    p.add_argument("--min-views", type=int, default=3,
                   help="drop background Gaussians that visibly contribute to fewer photos than this "
                        "(default 3): mostly floaters, seen once or twice and smeared everywhere else")
    p.add_argument("--max-sh", type=int, default=3, choices=[0, 1, 2, 3],
                   help="spherical-harmonic degree kept for view-dependent color (default 3, all of it: "
                        "degree 1 loses highlights and glass, 3 dB worse on the globe in the photos, and "
                        "saves only a quarter of the file)")
    p.add_argument("--object-margin", type=float, default=0.03,
                   help="drop an object's Gaussians farther than this share of its height from its solid "
                        "body (default 0.03), and background Gaussians closer than that above its surface: "
                        "wisps picked up from nearby things, and pieces of the object the segmentation "
                        "missed. 0 turns both off")
    p.add_argument("--solid", type=float, default=SOLID,
                   help=f"opacity from which a Gaussian counts as solid for an object's size, support plane "
                        f"and body (default {SOLID}). Lower it for a splat made mostly of see-through "
                        f"Gaussians: if few of an object's Gaussians are solid, its body falls apart into "
                        f"pieces and --object-margin keeps only the largest one")
    p.add_argument("--no-collision", action="store_true",
                   help="leave out the collision data: the viewer then lets objects move anywhere")
    p.add_argument("--views", type=int, default=8, help="photo cameras offered as preset views (default 8)")
    p.add_argument("--out", type=Path, default=REPO / "web" / "scenes", help="default: web/scenes")
    return p.parse_args()


# --- Geometry: the same steps as the notebook's "Implementing Collision Check" cell ----------------

def unit(x):
    return x / np.linalg.norm(x)


def camera_up(viewmats):
    """Phones are held level, so every camera's right axis is horizontal: up is orthogonal to all."""
    R = viewmats[:, :3, :3]
    up = np.linalg.svd(R[:, 0, :])[2][-1]
    return up if up @ -R[:, 1, :].mean(axis=0) > 0 else -up


def fit_plane(X, normal_hint, tol, rng, iters=600, max_tilt_deg=25):
    """RANSAC plane with its normal within max_tilt_deg of normal_hint, refined by least squares."""
    best = None
    for _ in range(iters):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n = unit(n)
        n = n if n @ normal_hint > 0 else -n
        if n @ normal_hint < np.cos(np.deg2rad(max_tilt_deg)):
            continue
        inliers = np.abs((X - a) @ n) < tol
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < 30:
        return None
    Xi = X[best]
    c = Xi.mean(axis=0)
    n = np.linalg.svd(Xi - c, full_matrices=False)[2][-1]  # only Vt: the full U would be N x N
    n = n if n @ normal_hint > 0 else -n
    return n, float(n @ c)


def horizontal(v, up):
    return v - np.outer(v @ up, up)


def object_geometry(xyz, opacity, obj, movable, up, rng, solid=SOLID):
    """Support plane under the object, its pivot (center of its base, on the plane) and its size."""
    P = xyz[obj & (opacity >= solid)]
    h = P @ up
    base_h, top_h = np.percentile(h, [1, 99])
    height = top_h - base_h
    center = P.mean(axis=0)
    radius = np.percentile(np.linalg.norm(horizontal(P - center, up), axis=1), 95)

    Q = xyz[~movable & (opacity >= solid)]
    Qr = np.linalg.norm(horizontal(Q - center, up), axis=1)
    near = Q[(np.abs(Q @ up - base_h) < 0.15 * height) & (Qr < 3 * radius)]
    plane = fit_plane(near, up, 0.02 * height, rng) if len(near) >= 30 else None
    if plane is None:
        print("  no clear surface under it: using a level plane through its base")
        plane_d = base_h
    else:
        up, plane_d = plane

    h = P @ up
    bottom = P[h < np.percentile(h, 1) + 0.15 * height]
    pivot = bottom.mean(axis=0)
    pivot = pivot - (pivot @ up - plane_d) * up
    footprint = max(np.percentile(np.linalg.norm(horizontal(bottom - pivot, up), axis=1), 95), 0.1 * radius)
    return {"up": up, "pivot": pivot, "height": float(np.percentile(h, 99) - plane_d),
            "radius": float(radius), "footprint_radius": float(footprint), "plane_found": plane is not None}


# --- Culling -----------------------------------------------------------------------------------

def contributions(params, viewmats, Ks, min_weight=0.05):
    """Each Gaussian's total blending weight over all training photos, and the number of photos it
    visibly contributes to. A rendered pixel is a weighted sum of Gaussian values, so the gradient of a
    render of a dummy per-Gaussian value gives every Gaussian's summed weight in that photo. Photos
    are rendered at half resolution, which is plenty to rank Gaussians."""
    from gsplat import rasterization
    dev = "cuda"
    p = {k: v.to(dev) for k, v in params.items()}
    scales, opacities = torch.exp(p["scales"]), torch.sigmoid(p["opacities"])
    Ks = Ks.to(dev).clone()
    Ks[:, :2] *= 0.5
    W, H = int(round(2 * Ks[0, 0, 2].item())), int(round(2 * Ks[0, 1, 2].item()))
    viewmats = viewmats.to(dev)
    total = torch.zeros(len(scales), device=dev)
    views = torch.zeros(len(scales), device=dev)
    for i in range(len(viewmats)):
        probe = torch.zeros(len(scales), 1, device=dev, requires_grad=True)
        image, _, _ = rasterization(p["means"], p["quats"], scales, opacities, probe, viewmats[i:i + 1],
                                    Ks[i:i + 1], W, H, sh_degree=None, packed=False)
        image.sum().backward()
        total += probe.grad[:, 0]
        views += probe.grad[:, 0] > min_weight
    return total.cpu().numpy(), views.cpu().numpy()


def cull_background(params, saved, candidates, fraction, min_views):
    """Of the candidate background Gaussians, keep those above the `fraction` quantile of contribution
    that also show up in at least `min_views` photos."""
    if fraction <= 0 and min_views <= 0:
        return candidates
    if not torch.cuda.is_available():
        print("No CUDA GPU, so the background is not culled (pass --cull 0 --min-views 0 to silence this).")
        return candidates
    total, views = contributions(params, saved["viewmats"].float(), saved["Ks"].float())
    keep = candidates & (views >= min_views)
    if fraction > 0:
        keep &= total > np.quantile(total[candidates], fraction)
    print(f"Culled {candidates.sum() - keep.sum():,} background Gaussians that the photos barely see "
          f"(lowest {fraction:.0%} by contribution, or seen in fewer than {min_views} photos)")
    return keep


def drop_object_floaters(xyz, opacity, mask, height, margin, solid=SOLID):
    """Keep the Gaussians of an object that hang together with its solid body: the largest connected
    piece of its solid Gaussians (linked when closer than 8% of its height), plus every Gaussian of the
    object joined to it through a chain of the object's Gaussians at most `margin * height` apart. Wisps
    of nearby things that the segmentation's masks pulled in float apart from the body and go.

    Only the solid Gaussians are too few to go by alone: on the globe 12% of the Gaussians are solid,
    and most of what the photos show of it is see-through Gaussians farther than the margin from any
    solid one. Keeping only those near a solid one left the globe hollow (8 dB worse on it in the
    training photos); following the chains keeps all of it (0.01 dB)."""
    if margin <= 0:
        return mask
    solid_ids = np.where(mask & (opacity >= solid))[0]
    pairs = cKDTree(xyz[solid_ids]).query_pairs(0.08 * height, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(solid_ids),) * 2)
    _, piece = connected_components(graph, directed=False)
    body = solid_ids[piece == np.bincount(piece).argmax()]
    # Chains through all of the object's Gaussians: grid cells `margin * height` wide, joined to their 26
    # neighbours, so links up to about twice that.
    members = np.where(mask)[0]
    lo = xyz[members].min(axis=0)
    cell = max(margin * height, float(np.ptp(xyz[members], axis=0).max()) / 400)
    ijk = np.floor((xyz[members] - lo) / cell).astype(np.int64)
    filled = np.zeros(ijk.max(axis=0) + 1, dtype=bool)
    filled[tuple(ijk.T)] = True
    labels, _ = label(filled, structure=np.ones((3, 3, 3), dtype=bool))
    cell_label = labels[tuple(ijk.T)]
    body_labels = np.unique(labels[tuple(np.floor((xyz[body] - lo) / cell).astype(np.int64).T)])
    keep = np.zeros_like(mask)
    keep[members[np.isin(cell_label, body_labels)]] = True
    return keep


def object_leftovers(xyz, opacity, keep, g, margin, solid=SOLID):
    """Gaussians outside the object that sit within `margin * height` of its solid body and above the
    surface it stands on: pieces of the object the segmentation missed. Left in the background they
    would hang in mid-air once the object is moved away."""
    if margin <= 0:
        return np.zeros_like(keep)
    dist, _ = cKDTree(xyz[keep & (opacity >= solid)]).query(xyz, distance_upper_bound=margin * g["height"])
    above_surface = (xyz - g["pivot"]) @ g["up"] > 0.04 * g["height"]
    return ~keep & np.isfinite(dist) & above_surface


# --- Inputs ------------------------------------------------------------------------------------

def selection_path(scene_dir, name):
    """The click-based selection of object NAME: its own (segment_brush.py --name), else the scene's one."""
    own = scene_dir / "segmentation" / name / "selection.pt"
    return own if own.exists() else scene_dir / "segmentation" / "selection.pt"


def load_objects(scene_dir, specs, n):
    masks = {}
    for spec in specs:
        name, _, gg_id = spec.partition("=")
        if not name.replace("_", "").replace("-", "").isalnum():
            sys.exit(f"Object name {name!r}: use letters, digits, - and _ only (it becomes a file name).")
        if gg_id:
            path = scene_dir / "segmentation" / "gg_object_ids.pt"
            mask = torch.load(path, map_location="cpu", weights_only=False)["object_id"].numpy() == int(gg_id)
        else:
            path = selection_path(scene_dir, name)
            mask = torch.load(path, map_location="cpu", weights_only=False)["selected"].numpy().astype(bool)
        if len(mask) != n:
            sys.exit(f"{path} has {len(mask)} Gaussians but params.pt has {n}: they come from different runs.")
        if not mask.any():
            sys.exit(f"Object {name!r} selects no Gaussians.")
        for other, m in masks.items():
            if (m & mask).any():
                sys.exit(f"Objects {other!r} and {name!r} share Gaussians: give each a different selection.")
        masks[name] = mask
    return masks


def start_view_name(scene_dir, name):
    path = selection_path(scene_dir, name)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False).get("start_view")
    return None


# --- Outputs -----------------------------------------------------------------------------------

def write_spz(params, keep, path, max_sh, tmp):
    ply = tmp / (path.stem + ".ply")
    export_splats(**{k: v[keep] for k, v in params.items()}, format="ply", save_to=str(ply))
    subprocess.run(["node", str(TOOLS / "ply_to_spz.mjs"), str(ply), str(path), str(max_sh)], check=True)
    return path.stat().st_size


def ensure_node_tools():
    if shutil.which("node") is None:
        sys.exit("Node.js is needed to write .spz files: install it from https://nodejs.org")
    if not (TOOLS / "node_modules" / "@sparkjsdev" / "spark").exists():
        print("Installing the .spz converter (tools/node_modules) ...")
        subprocess.run(["npm", "install", "--no-audit", "--no-fund"], cwd=TOOLS, check=True,
                       shell=sys.platform == "win32")


def pose(R, t):
    """A rotation matrix and translation as the viewer's {position, quaternion (x, y, z, w)}."""
    return {"position": np.round(t, 6).tolist(),
            "quaternion": np.round(Rotation.from_matrix(R).as_quat(), 8).tolist()}


def inpaint_shadows(saved, scene_dir):
    """The shadows tools/inpaint_scene.py took away, by object name: each one's entry of params.pt's
    "inpaint_shadow" (in the order of the objects the inpainting ran with)."""
    settings = scene_dir / "segmentation" / "inpaint" / "settings.json"
    if "inpaint_shadow" not in saved or not settings.exists():
        return {}
    return dict(zip(json.loads(settings.read_text())["objects"], saved["inpaint_shadow"]))


def shadow_for_viewer(shadow, g, M):
    """One inpainting shadow for the viewer, which casts it again wherever the object goes (as
    inpaint_scene.cast_shadow does): the plane cells darker than the lit surface, cropped, with the
    cell grid's axes in the viewer frame and its origin relative to the object's pivot. None if
    nothing in it is darker."""
    ratio = shadow["ratio"].numpy()
    rows, cols = np.nonzero(ratio < 0.995)
    if not len(rows):
        return None
    i0, j0 = max(rows.min() - 1, 0), max(cols.min() - 1, 0)
    i1, j1 = min(rows.max() + 2, len(ratio)), min(cols.max() + 2, len(ratio))
    crop = np.round(ratio[i0:i1, j0:j1].clip(0, 1) * 255).astype(np.uint8)
    axes, H = shadow["axes"].numpy(), float(shadow["height"])
    r = lambda v: np.round(v, 6).tolist()
    return {"origin": r(M @ (shadow["pivot"].numpy() - g["pivot"])), "u": r(M @ axes[:, 0]),
            "v": r(M @ axes[:, 1]), "n": r(M @ shadow["n"].numpy()), "cell": float(shadow["cell"]),
            "reach": float(shadow["reach"]), "start": [int(i0), int(j0)], "rows": int(i1 - i0),
            "cols": int(j1 - j0), "band": [round(-0.5 * H, 6), round(0.05 * H, 6)],
            "ratio": base64.b64encode(crop.tobytes()).decode()}


def main():
    args = parse_args()
    scene_dir = REPO / "outputs" / args.scene
    params_path = scene_dir / "params.pt"
    if not params_path.exists():
        sys.exit(f"{params_path} not found: tools/segment_brush.py writes it for a Brush splat, "
                 "tools/inpaint_scene.py for an inpainted scene, and notebooks/CSCI_5561_Final_Project.ipynb "
                 "for its gsplat splat.")
    ensure_node_tools()

    saved = torch.load(params_path, map_location="cpu", weights_only=True)
    params = {k: v.float() for k, v in saved["params"].items()}
    xyz = params["means"].numpy().astype(np.float64)
    opacity = torch.sigmoid(params["opacities"]).numpy()
    viewmats, Ks, view_names = saved["viewmats"].numpy().astype(np.float64), saved["Ks"].numpy(), saved["view_names"]
    n = len(xyz)
    print(f"{args.scene}: {n:,} Gaussians, {len(view_names)} photos")

    masks = load_objects(scene_dir, args.objects or ["object"], n)
    movable = np.logical_or.reduce(list(masks.values()))
    rng = np.random.default_rng(5561)
    up0 = camera_up(viewmats)
    geometry = {}
    for name, mask in masks.items():
        print(f"Object {name!r}: {mask.sum():,} Gaussians")
        geometry[name] = object_geometry(xyz, opacity, mask, movable, up0, rng, args.solid)

    # Viewer frame: origin at the first object's pivot, y along its support plane's normal.
    first = geometry[next(iter(masks))]
    up = first["up"]
    e1 = unit(np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0]))
    M = np.stack([e1, up, np.cross(e1, up)])  # rows: viewer x, y, z in COLMAP coordinates
    origin = first["pivot"]
    to_view = lambda p: M @ (p - origin)

    web_name = args.name or args.scene
    if not web_name.replace("_", "").replace("-", "").isalnum():
        sys.exit(f"Scene name {web_name!r}: use letters, digits, - and _ only (it becomes a folder name).")
    out = args.out / web_name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    scene = {"name": web_name, "title": args.title or web_name.replace("_", " ").title(),
             "units": "COLMAP units (arbitrary scale)", "objects": [], "cameras": []}
    keep_obj = {name: drop_object_floaters(xyz, opacity, mask, geometry[name]["height"], args.object_margin,
                                           args.solid)
                for name, mask in masks.items()}
    leftovers = np.zeros(n, dtype=bool)
    for name, keep in keep_obj.items():
        leftovers |= ~movable & object_leftovers(xyz, opacity, keep, geometry[name], args.object_margin,
                                                 args.solid)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        faint = ~movable & (opacity < args.min_opacity)
        culled = cull_background(params, saved, ~movable & ~faint, args.cull, args.min_views)
        # Gaussians tools/inpaint_scene.py added fill the spot the object leaves: they sit right where
        # object_leftovers looks and few photos see them, so exempt them from both cuts.
        patch = saved["inpaint_patch"].numpy() if "inpaint_patch" in saved else np.zeros(n, dtype=bool)
        culled |= patch & ~faint
        leftovers &= ~patch
        keep_bg = culled & ~leftovers
        size = write_spz(params, torch.from_numpy(keep_bg), out / "background.spz", args.max_sh, tmp)
        print(f"background.spz: {keep_bg.sum():,} of {(~movable).sum():,} Gaussians ({faint.sum():,} faint "
              f"ones and {(culled & leftovers).sum():,} missed pieces of the objects dropped), "
              f"{size / 1e6:.1f} MB")
        scene["background"] = {"file": "background.spz", **pose(M, -M @ origin)}

        shadows = inpaint_shadows(saved, scene_dir)
        scene["inpainted"] = bool(patch.any())
        for name, mask in masks.items():
            g = geometry[name]
            keep = keep_obj[name]
            size = write_spz(params, torch.from_numpy(keep), out / f"{name}.spz", args.max_sh, tmp)
            print(f"{name}.spz: {keep.sum():,} Gaussians ({mask.sum() - keep.sum():,} floating away from "
                  f"its body dropped), {size / 1e6:.1f} MB")
            # The file's Gaussians go into the object's own frame (pivot at 0, y up); the viewer then
            # places that frame at `pivot` and turns it about y.
            scene["objects"].append({
                "name": name, "file": f"{name}.spz", "local": pose(M, -M @ g["pivot"]),
                "pivot": np.round(to_view(g["pivot"]), 6).tolist(),
                "height": round(g["height"], 6), "radius": round(g["radius"], 6),
                "footprint_radius": round(g["footprint_radius"], 6), "plane_found": g["plane_found"]})
            if name in shadows:
                scene["objects"][-1]["shadow"] = shadow_for_viewer(shadows[name], g, M)

        if not args.no_collision:
            obstacles, blocks, surfaces, per_object, voxel = collision_data(
                xyz, params["quats"].numpy().astype(np.float64), params["scales"].numpy().astype(np.float64),
                opacity, keep_bg, [(name, keep_obj[name], geometry[name]) for name in masks], M, origin, args.solid,
                surface_only=patch)
            # float32 (N, 9), then uint8 (N,). Not .bin: some web filters answer a .bin download with an
            # empty 204 instead of the file.
            (out / "collision.dat").write_bytes(obstacles.tobytes() + blocks.tobytes())
            scene["collision"] = {"file": "collision.dat", "obstacles": len(obstacles), "voxel": round(voxel, 6),
                                  "sigma_scale": SIGMA_SCALE, "contact_tol": CONTACT_TOL,
                                  "body_margin": BODY_MARGIN, "bisection_steps": BISECTION_STEPS,
                                  "surfaces": surfaces}
            for o, c in zip(scene["objects"], per_object):
                o["body"] = c["body"]
                print(f"{o['name']}: {len(c['body'])} body ellipsoids; {c['obstacles_ignored']:,} obstacles that "
                      f"touch it or lie inside its outline where it stands are ignored")
            print(f"collision.dat: {len(obstacles):,} obstacles (Gaussians merged per {voxel:.3f} voxel), "
                  f"{len(surfaces)} surfaces, {(out / 'collision.dat').stat().st_size / 1e6:.1f} MB")

    # Photo cameras for preset views: the start photo, then others spread over the walk that see the
    # first object. COLMAP cameras look down +z with y down; three.js cameras look down -z with y up.
    target = first["pivot"] + 0.5 * first["height"] * up
    sees = []
    for i, V in enumerate(viewmats):
        p = V[:3, :3] @ target + V[:3, 3]
        u, v = (Ks[i] @ p)[:2] / p[2]
        if p[2] > 0 and 0 <= u < 2 * Ks[i][0, 2] and 0 <= v < 2 * Ks[i][1, 2]:
            sees.append(i)
    start = start_view_name(scene_dir, next(iter(masks)))
    start = view_names.index(start) if start in view_names else (sees[0] if sees else 0)
    spread = ([sees[k] for k in np.linspace(0, len(sees) - 1, min(args.views, len(sees))).round().astype(int)]
              if sees else [])
    for i in list(dict.fromkeys([start] + spread))[: args.views]:
        R, t = viewmats[i][:3, :3], viewmats[i][:3, 3]
        W, H = 2 * Ks[i][0, 2], 2 * Ks[i][1, 2]
        scene["cameras"].append({
            "name": Path(view_names[i]).stem, **pose(M @ R.T @ np.diag([1.0, -1, -1]), to_view(-R.T @ t)),
            "fov": round(float(np.degrees(2 * np.arctan(H / (2 * Ks[i][1, 1])))), 3),
            "aspect": round(float(W / H), 5)})
    (out / "scene.json").write_text(json.dumps(scene, indent=2))

    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"scenes": []}
    index["scenes"] = [s for s in index["scenes"] if s["name"] != web_name]
    index["scenes"].append({"name": web_name, "title": scene["title"]})
    index_path.write_text(json.dumps(index, indent=2))
    print(f"Wrote {out} ({len(scene['cameras'])} photo views) and updated {index_path}")


if __name__ == "__main__":
    main()
