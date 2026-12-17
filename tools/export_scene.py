"""Export a trained scene for the web viewer in web/.

Reads outputs/<scene>/params.pt (trained by CSCI_5561_Final_Project.ipynb) and one or more object
selections, and writes web/scenes/<scene>/:
  background.spz      every Gaussian that is not a movable object
  <object>.spz        one file per movable object
  scene.json          where everything goes in the viewer, the support plane, and photo cameras
It also adds the scene to web/scenes/index.json, the list the viewer's scene picker reads.

The splat files stay in COLMAP coordinates; scene.json holds the transforms that place them in the
viewer's frame (origin at the first object's pivot, y up along its support plane's normal). Keeping
the files untransformed means view-dependent color (spherical harmonics) never has to be rotated.

Usage (from the repo root, with the project's .venv):
  python tools/export_scene.py ethan_table --object globe
  python tools/export_scene.py ethan_table --object globe=17 --object lamp=93

--object NAME uses outputs/<scene>/segmentation/selection.pt (the click-based segmentation).
--object NAME=ID uses Gaussian Grouping's outputs/<scene>/segmentation/gg_object_ids.pt.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from gsplat import export_splats
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
SOLID = 0.3  # Gaussians at least this opaque count as solid for the geometry below (as in the notebook)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder name under outputs/, e.g. ethan_table")
    p.add_argument("--object", action="append", dest="objects", metavar="NAME[=ID]",
                   help="a movable object (repeatable). Default: one object named 'object' from selection.pt")
    p.add_argument("--title", help="name shown in the viewer's scene picker")
    p.add_argument("--min-opacity", type=float, default=0.02,
                   help="drop background Gaussians below this opacity (default 0.02: no visible change)")
    p.add_argument("--max-sh", type=int, default=1, choices=[0, 1, 2, 3],
                   help="spherical-harmonic degree kept for view-dependent color (default 1)")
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
    n = np.linalg.svd(Xi - c)[2][-1]
    n = n if n @ normal_hint > 0 else -n
    return n, float(n @ c)


def horizontal(v, up):
    return v - np.outer(v @ up, up)


def object_geometry(xyz, opacity, obj, movable, up, rng):
    """Support plane under the object, its pivot (center of its base, on the plane) and its size."""
    P = xyz[obj & (opacity >= SOLID)]
    h = P @ up
    base_h, top_h = np.percentile(h, [1, 99])
    height = top_h - base_h
    center = P.mean(axis=0)
    radius = np.percentile(np.linalg.norm(horizontal(P - center, up), axis=1), 95)

    Q = xyz[~movable & (opacity >= SOLID)]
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


# --- Inputs ------------------------------------------------------------------------------------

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
            path = scene_dir / "segmentation" / "selection.pt"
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


def start_view_name(scene_dir):
    path = scene_dir / "segmentation" / "selection.pt"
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


def main():
    args = parse_args()
    scene_dir = REPO / "outputs" / args.scene
    params_path = scene_dir / "params.pt"
    if not params_path.exists():
        sys.exit(f"{params_path} not found: train the scene in CSCI_5561_Final_Project.ipynb first.")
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
        geometry[name] = object_geometry(xyz, opacity, mask, movable, up0, rng)

    # Viewer frame: origin at the first object's pivot, y along its support plane's normal.
    first = geometry[next(iter(masks))]
    up = first["up"]
    e1 = unit(np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0]))
    M = np.stack([e1, up, np.cross(e1, up)])  # rows: viewer x, y, z in COLMAP coordinates
    origin = first["pivot"]
    to_view = lambda p: M @ (p - origin)

    out = args.out / args.scene
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    scene = {"name": args.scene, "title": args.title or args.scene.replace("_", " ").title(),
             "units": "COLMAP units (arbitrary scale)", "objects": [], "cameras": []}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        keep_bg = ~movable & (opacity >= args.min_opacity)
        size = write_spz(params, torch.from_numpy(keep_bg), out / "background.spz", args.max_sh, tmp)
        print(f"background.spz: {keep_bg.sum():,} Gaussians ({(~movable).sum() - keep_bg.sum():,} faint ones "
              f"dropped), {size / 1e6:.1f} MB")
        scene["background"] = {"file": "background.spz", **pose(M, -M @ origin)}

        for name, mask in masks.items():
            g = geometry[name]
            size = write_spz(params, torch.from_numpy(mask), out / f"{name}.spz", args.max_sh, tmp)
            print(f"{name}.spz: {mask.sum():,} Gaussians, {size / 1e6:.1f} MB")
            # The file's Gaussians go into the object's own frame (pivot at 0, y up); the viewer then
            # places that frame at `pivot` and turns it about y.
            scene["objects"].append({
                "name": name, "file": f"{name}.spz", "local": pose(M, -M @ g["pivot"]),
                "pivot": np.round(to_view(g["pivot"]), 6).tolist(),
                "height": round(g["height"], 6), "radius": round(g["radius"], 6),
                "footprint_radius": round(g["footprint_radius"], 6), "plane_found": g["plane_found"]})

    # Photo cameras for preset views: the start photo, then others spread over the walk that see the
    # first object. COLMAP cameras look down +z with y down; three.js cameras look down -z with y up.
    target = first["pivot"] + 0.5 * first["height"] * up
    sees = []
    for i, V in enumerate(viewmats):
        p = V[:3, :3] @ target + V[:3, 3]
        u, v = (Ks[i] @ p)[:2] / p[2]
        if p[2] > 0 and 0 <= u < 2 * Ks[i][0, 2] and 0 <= v < 2 * Ks[i][1, 2]:
            sees.append(i)
    start = start_view_name(scene_dir)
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
    index["scenes"] = [s for s in index["scenes"] if s["name"] != args.scene]
    index["scenes"].append({"name": args.scene, "title": scene["title"]})
    index_path.write_text(json.dumps(index, indent=2))
    print(f"Wrote {out} ({len(scene['cameras'])} photo views) and updated {index_path}")


if __name__ == "__main__":
    main()
