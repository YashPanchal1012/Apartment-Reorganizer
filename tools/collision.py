"""Collision data for the web viewer: the notebook's "Implementing Collision Check" cell, done once at
export time so the browser only has to run the ellipsoid test (web/collision.js).

Splat-Nav (Chen et al. 2024, arXiv:2403.02751) treats every solid scene Gaussian as its 1-sigma
ellipsoid and bounds the moving body by ellipsoids; two ellipsoids are disjoint iff K(s) > 1 for some s
in (0, 1). The notebook covers the object with k-means parts, each bounded by an ellipsoid, and checks
it against the Gaussians above the surface it slides on. The viewer also lifts objects and puts them
down on other surfaces, so this module writes the whole room, per scene:

  obstacles   every solid background Gaussian, merged per voxel into one bounding ellipsoid (built like
              the object's parts) to keep the file small, or as itself if it is larger than a voxel (a
              flat floor or wall Gaussian bounded by a ball would fill the room), in the viewer frame;
              each with a bit per
              object that it blocks. The viewer treats whatever lies under an object's base as what it
              stands on, not as an obstacle. An obstacle the object already touches where it stands (a
              leftover of the segmentation or part of its surface) does not block that object, as in
              the notebook; nor does one inside its outline there: thin parts the segmentation missed,
              like a globe stand's wire arc, which its bounding ellipsoids leave out
              (tools/inpaint_scene.py's grow_object finds the same ones).
  surfaces    level surfaces an object can stand on (the one each object stands on, the floor, other
              tables, stools, ...): a height and a grid over the viewer's x-z plane of where it is
  body        per object, its bounding ellipsoids in its own frame (pivot at 0, y up)

export_scene.py calls collision_data() and writes the result to collision.dat and scene.json.
"""
import base64

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.ndimage import binary_dilation, gaussian_filter1d, label
from scipy.signal import find_peaks
from scipy.spatial import Delaunay

SIGMA_SCALE = 1.0   # scene Gaussians become their 1-sigma ellipsoids, as in Splat-Nav (Remark 1)
BODY_PARTS = 24     # bounding ellipsoids that cover an object
MAX_PARTS = 128     # ...or more, up to this many, until none is wider than
PART_SIZE = 0.2     # this share of the object's size (its height or radius, the larger)
BODY_MARGIN = 0.03  # extra clearance around the object, as a share of each ellipsoid's size
CONTACT_TOL = 0.04  # what lies within this share of an object's height above its base is what it stands on
SURFACE_DEPTH = 0.3  # the surface's Gaussians: from this share of the object's height under its plane
                     # (a splat's surface is a layer, mostly under the fitted top) up to CONTACT_TOL
OUTLINE = 1.25      # obstacles in its outline seen from above, grown this much, and under its top,
                    # where it stands, are part of it
VOXEL = 0.15        # obstacles merge per voxel of this many radii of the smallest object...
MAX_OBSTACLES = 60_000  # ...or larger voxels, so there are at most this many
OBSTACLE_SOLID = 0.3  # scene Gaussians from this opacity on are obstacles and make up surfaces, even when
                      # --solid is lower for an object's shape: below it a splat is mostly faint haze
SURFACE_BIN = 0.02  # height histogram bins for finding surfaces, in heights of the smallest object
BISECTION_STEPS = 10


def quat_to_rotmat(q):
    """(N, 4) quaternions (w, x, y, z), as gsplat stores them, to (N, 3, 3) rotation matrices."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def covariances(quats, log_scales, sigma=SIGMA_SCALE):
    """Each Gaussian's `sigma`-sigma ellipsoid as a covariance R diag(s^2) R^T."""
    R = quat_to_rotmat(quats)
    return np.einsum("nij,nj,nkj->nik", R, (np.exp(log_scales) * sigma) ** 2, R)


@torch.no_grad()
def splatnav_max_K(mu_a, S_a, mu_b, S_b, steps=BISECTION_STEPS):
    """Splat-Nav's ellipsoid-ellipsoid test, batched over pairs (static form of the notebook's
    splatnav_max_K). Returns max over s of K(s); a pair collides iff it is <= 1."""
    L = torch.linalg.cholesky(S_b)
    A = torch.linalg.solve_triangular(L, torch.linalg.solve_triangular(L, S_a, upper=False).transpose(-1, -2),
                                      upper=False)
    lam, Q = torch.linalg.eigh(0.5 * (A + A.transpose(-1, -2)))
    lam = lam.clamp(min=0.0)
    y = torch.linalg.solve_triangular(L, (mu_b - mu_a).unsqueeze(-1), upper=False)
    v2 = ((Q.transpose(-1, -2) @ y)[..., 0]) ** 2
    lo, hi = torch.zeros_like(v2[..., 0]), torch.ones_like(v2[..., 0])
    for _ in range(steps):
        s = (0.5 * (lo + hi)).unsqueeze(-1)
        den = 1 + s * (lam - 1)
        rising = ((((1 - 2 * s) - s * s * (lam - 1)) / (den * den)) * v2).sum(-1) > 0
        lo, hi = torch.where(rising, s[..., 0], lo), torch.where(rising, hi, s[..., 0])
    s = (0.5 * (lo + hi)).unsqueeze(-1)
    return (s * (1 - s) / (1 + s * (lam - 1)) * v2).sum(-1)


def body_ellipsoids(points, own_radius, size, parts=BODY_PARTS, margin=BODY_MARGIN):
    """The object as a union of bounding ellipsoids (the notebook's step 2): k-means splits its solid
    Gaussians into parts; each part gets an ellipsoid around their centers, grown by their own 1-sigma
    radius so it contains the Gaussians too. A part wider than PART_SIZE * size splits in two again,
    up to MAX_PARTS: k-means spends its parts where the Gaussians are dense (a table's top), and one
    part over the sparse rest (all four legs) bounds a ball around the whole table.
    Gaussians wider than a part are left out: faint haze around the object (with --solid low), which
    would make every part a ball its size. Returns centers (k, 3) and covariances (k, 3, 3)."""
    eps = (0.02 * size) ** 2
    limit = PART_SIZE * size
    fine = own_radius <= limit
    if fine.sum() >= 20:
        points, own_radius = points[fine], own_radius[fine]

    def bound(idx):
        pts = points[idx]
        c = pts.mean(axis=0)
        lam, V = np.linalg.eigh(np.cov((pts - c).T) + eps * np.eye(3))
        mahal = np.sqrt(((((pts - c) @ V) ** 2) / lam).sum(axis=1))
        semi = (np.percentile(mahal, 99.5) * np.sqrt(lam) + np.percentile(own_radius[idx], 99)) * (1 + margin)
        return c, V @ np.diag(semi ** 2) @ V.T, semi.max()

    def split(idx, k):
        _, lab = kmeans2(points[idx], k, seed=5561, minit="++")
        return [idx[lab == j] for j in range(k) if (lab == j).sum() >= 4]

    groups = split(np.arange(len(points)), max(1, min(parts, len(points) // 20)))
    found = [(g, *bound(g)) for g in groups]
    while len(found) < MAX_PARTS:
        wide = [i for i, f in enumerate(found) if f[3] > limit and len(f[0]) >= 16]
        if not wide:
            break
        worst = max(wide, key=lambda i: found[i][3])
        halves = split(found[worst][0], 2)
        if len(halves) < 2:
            found[worst] = (found[worst][0][:0], None, None, 0.0)  # can't split: a few strays, dropped below
            continue
        found[worst:worst + 1] = [(h, *bound(h)) for h in halves]
    # A handful of Gaussians spread wider than a part: strays, not part of the body. (If MAX_PARTS ran
    # out first, wide parts with more Gaussians stay: loose, but they contain the object.)
    found = [f for f in found if len(f[0]) >= 4 and not (f[3] > limit and len(f[0]) < 16)]
    return np.array([f[1] for f in found]), np.array([f[2] for f in found])


def inside_outline(mu_b, S_b, points):
    """Which points lie inside the body's outline seen from above: the convex hull of its ellipsoids'
    x-z shadows, grown by OUTLINE about its middle (a table's whole top, corners included)."""
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = []
    for mu, S in zip(mu_b, S_b):
        lam, V = np.linalg.eigh(S[np.ix_([0, 2], [0, 2])])
        circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        rim.append(mu[[0, 2]] + (circle * np.sqrt(np.maximum(lam, 0))) @ V.T)
    rim = np.concatenate(rim)
    mid = rim.mean(axis=0)
    hull = Delaunay(mid + OUTLINE * (rim - mid))
    return hull.find_simplex(points[:, [0, 2]]) >= 0


def merge_obstacles(P, S, voxel):
    """Gaussians (centers P, covariances S) merged per voxel into one ellipsoid each, the way an
    object's parts are bounded: around the centers, out to the farthest one, grown by the largest
    Gaussian's own 1-sigma radius, so it contains every Gaussian in the voxel. A Gaussian larger than
    the voxel stays as it is: grown by its radius in every direction, a flat one would become a ball."""
    big = np.sqrt(np.linalg.eigvalsh(S)[:, -1]) > voxel
    if big.any() and not big.all():
        c, cov = merge_obstacles(P[~big], S[~big], voxel)
        return np.concatenate([c, P[big]]), np.concatenate([cov, S[big]])
    _, group = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_inverse=True)
    group = group.ravel()
    k = group.max() + 1
    n = np.bincount(group, minlength=k).astype(np.float64)
    c = np.stack([np.bincount(group, P[:, i], k) for i in range(3)], axis=1) / n[:, None]
    d = P - c[group]
    cov = np.zeros((k, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = np.bincount(group, d[:, i] * d[:, j], k) / n
    cov += (0.05 * voxel) ** 2 * np.eye(3)
    lam, V = np.linalg.eigh(cov)
    mahal = np.sqrt(((np.einsum("nij,ni->nj", V[group], d) ** 2) / lam[group]).sum(axis=1))
    alpha = np.zeros(k)
    np.maximum.at(alpha, group, mahal)
    own = np.zeros(k)
    np.maximum.at(own, group, np.sqrt(np.linalg.eigvalsh(S)[:, -1]))
    semi = alpha[:, None] * np.sqrt(lam) + own[:, None]
    return c, np.einsum("nij,nj,nkj->nik", V, semi ** 2, V)


def touching(mu_obs, S_obs, mu_body, S_body, max_pairs=1_000_000):
    """Which obstacles overlap any body ellipsoid (pairs pruned with axis-aligned boxes first)."""
    half_obs = np.sqrt(np.diagonal(S_obs, axis1=1, axis2=2))
    hit = np.zeros(len(mu_obs), dtype=bool)
    for mu, S in zip(mu_body, S_body):
        half = np.sqrt(np.diag(S))
        cand = np.nonzero((np.abs(mu_obs - mu) <= half_obs + half).all(axis=1) & ~hit)[0]
        for c in range(0, len(cand), max_pairs):
            ii = cand[c:c + max_pairs]
            t = lambda a: torch.as_tensor(a, dtype=torch.float64)
            K = splatnav_max_K(t(mu_obs[ii]), t(S_obs[ii]), t(mu).expand(len(ii), 3), t(S).expand(len(ii), 3, 3))
            hit[ii[(K <= 1).numpy()]] = True
    return hit


def surface_grid(points_xz, y, reach, footprint=None):
    """A surface at height y: a grid over the viewer's x-z plane of the cells within `reach` (the
    notebook's support distance) of one of its Gaussians, plus the spot `footprint` = (x, z, radius)
    an object stands on, where the surface may be missing, hidden under it. The viewer counts the
    share of an object's footprint samples on such cells."""
    cell = reach / 2
    lo, hi = points_xz.min(axis=0) - reach, points_xz.max(axis=0) + reach
    if footprint is not None:
        lo = np.minimum(lo, np.array(footprint[:2]) - footprint[2] - reach)
        hi = np.maximum(hi, np.array(footprint[:2]) + footprint[2] + reach)
    nx, nz = np.ceil((hi - lo) / cell).astype(int) + 1
    grid = np.zeros((nz, nx), dtype=bool)
    ix, iz = np.floor((points_xz - lo) / cell).astype(int).T
    grid[iz, ix] = True
    if footprint is not None:
        gz, gx = np.mgrid[0:nz, 0:nx]
        centers = np.stack([gx, gz], axis=-1) * cell + lo + cell / 2
        grid |= np.linalg.norm(centers - footprint[:2], axis=-1) < 1.1 * footprint[2]
    r = int(np.ceil(reach / cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    grid = binary_dilation(grid, structure=(xx * xx + yy * yy) * cell * cell <= reach * reach)
    return {"y": round(float(y), 6), "origin": np.round(lo, 6).tolist(), "cell": round(float(cell), 6),
            "cols": int(nx), "rows": int(nz), "bits": base64.b64encode(np.packbits(grid.ravel())).decode()}


def find_surfaces(P, height, reach, min_area, max_surfaces=40):
    """Level surfaces in the room (viewer frame, y up): heights where solid Gaussians pile up (peaks of
    their height histogram: floors, table tops, seats), each split into its connected pieces. A piece
    must be large enough for an object to stand on."""
    bin_ = SURFACE_BIN * height
    lo, hi = np.percentile(P[:, 1], [0.5, 99.5])
    lo, hi = lo - 10 * bin_, hi + 10 * bin_  # room for a peak at the end: the floor is often the lowest
    counts, edges = np.histogram(P[:, 1], bins=max(10, int((hi - lo) / bin_)), range=(lo, hi))
    smooth = gaussian_filter1d(counts.astype(float), 1.5)
    peaks, _ = find_peaks(smooth, prominence=max(100.0, 0.002 * len(P)), distance=max(1, int(0.15 / SURFACE_BIN)))
    surfaces = []
    for p in peaks:
        y = 0.5 * (edges[p] + edges[p + 1])
        layer = P[np.abs(P[:, 1] - y) < 2 * bin_][:, [0, 2]]
        cell = reach / 2
        lo2 = layer.min(axis=0)
        ix, iz = np.floor((layer - lo2) / cell).astype(int).T
        occ = np.zeros((iz.max() + 1, ix.max() + 1), dtype=bool)
        occ[iz, ix] = True
        pieces, n = label(binary_dilation(occ, iterations=2))
        sizes = np.bincount(pieces.ravel())
        for piece in range(1, n + 1):
            if sizes[piece] * cell * cell < min_area:
                continue
            mine = pieces[iz, ix] == piece
            surfaces.append((sizes[piece], surface_grid(layer[mine], y, reach)))
    surfaces.sort(key=lambda s: -s[0])
    return [s for _, s in surfaces[:max_surfaces]]


def collision_data(xyz, quats, log_scales, opacity, keep_bg, objects, M, origin, solid, surface_only=None):
    """Everything the viewer needs to keep objects out of the scene and on a surface.

    objects: list of (name, mask of its Gaussians, geometry from export_scene.object_geometry).
    M, origin: the viewer frame (p_viewer = M (p - origin)).
    surface_only: Gaussians that make up surfaces but never block, such as the ones tools/inpaint_scene.py
    added to fill the spot an object left. The fine-tune lifts some of them a little off the surface,
    enough to stop another object that slides over the spot.
    Returns (obstacles as float32 (N, 9): center xyz and covariance xx xy xz yy yz zz in the viewer
    frame, blocks as uint8 (N,): bit k set if the obstacle blocks object k, surfaces, per-object dicts)."""
    if len(objects) > 8:
        raise ValueError("Collision data holds at most 8 movable objects (one bit each).")
    view = lambda p: (p - origin) @ M.T
    solid_bg = keep_bg & (opacity >= max(solid, OBSTACLE_SOLID))
    blocking = solid_bg & ~surface_only if surface_only is not None else solid_bg
    P = view(xyz[blocking])
    S = M @ covariances(quats[blocking], log_scales[blocking]) @ M.T
    R_min = min(g["radius"] for _, _, g in objects)
    H_min = min(g["height"] for _, _, g in objects)
    voxel = VOXEL * R_min
    while True:
        mu_o, S_o = merge_obstacles(P, S, voxel)
        if len(mu_o) <= MAX_OBSTACLES:
            break
        voxel *= 1.25

    blocks = np.zeros(len(mu_o), dtype=np.uint8)
    per_object, surfaces = [], []
    for k, (name, mask, g) in enumerate(objects):
        up, pivot, H, R = g["up"], g["pivot"], g["height"], g["radius"]
        Pm = mask & (opacity >= solid)
        own = np.sqrt(np.linalg.eigvalsh(covariances(quats[Pm], log_scales[Pm]))[:, -1])
        mu_b, S_b = body_ellipsoids(xyz[Pm], own, max(H, R))
        mu_b, S_b = view(mu_b), M @ S_b @ M.T
        p = view(pivot[None])[0]
        # What it touches, or what lies inside its outline, where it stands: part of it or of its surface.
        rel = mu_o - p
        top = float((mu_b[:, 1] + np.sqrt(S_b[:, 1, 1])).max() - p[1])
        ignore = touching(mu_o, S_o, mu_b, S_b) | (inside_outline(mu_b, S_b, mu_o) & (rel[:, 1] < top))
        blocks[~ignore] |= np.uint8(1 << k)

        # The surface it stands on, as in the notebook: its solid Gaussians around the fitted plane.
        rel = xyz - pivot
        h = rel @ up
        rad = np.linalg.norm(rel - np.outer(h, up), axis=1)
        mine = solid_bg & (h > -SURFACE_DEPTH * H) & (h <= CONTACT_TOL * H) & (rad < 30 * R)
        fp = g["footprint_radius"]
        surfaces.append(surface_grid(view(xyz[mine])[:, [0, 2]], p[1], max(0.35 * fp, 0.1 * R), (p[0], p[2], fp)))
        per_object.append({
            "body": np.round(np.concatenate([mu_b - p, sym6(S_b)], axis=1), 6).tolist(),
            "obstacles_ignored": int(ignore.sum())})

    # Every other level surface in the room, with the finest support distance any object needs.
    fp_min = min(g["footprint_radius"] for _, _, g in objects)
    # Half a footprint: the viewer needs half of it over a surface (SUPPORT_MIN in collision.js).
    surfaces += find_surfaces(view(xyz[solid_bg]), H_min, max(0.35 * fp_min, 0.1 * R_min), 0.5 * np.pi * fp_min ** 2)
    obstacles = np.concatenate([mu_o, sym6(S_o)], axis=1).astype(np.float32)
    return obstacles, blocks, surfaces, per_object, voxel


def sym6(S):
    """(N, 3, 3) symmetric matrices as (N, 6): xx xy xz yy yz zz."""
    return S[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
