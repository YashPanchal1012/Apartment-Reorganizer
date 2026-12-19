"""Collision data for the web viewer: the notebook's "Implementing Collision Check" cell, done once at
export time so the browser only has to run the ellipsoid test (web/collision.js).

Splat-Nav (Chen et al. 2024, arXiv:2403.02751) treats every solid scene Gaussian as its 1-sigma
ellipsoid and bounds the moving body by ellipsoids; two ellipsoids are disjoint iff K(s) > 1 for some s
in (0, 1). The notebook covers the object with k-means parts, each bounded by an ellipsoid. This module
writes, per scene:

  obstacles   solid background Gaussians above each object's support surface and below its top, near
              enough to reach, as viewer-frame (center, covariance); each with a bit per object that it
              blocks. An obstacle the object already touches where it stands (a leftover of the
              segmentation or part of what it rests on) does not block that object, as in the notebook;
              nor does one inside its outline there: thin parts the segmentation missed, like a globe
              stand's wire arc, which its bounding ellipsoids leave out (tools/inpaint_scene.py's
              grow_object finds the same ones).
  body        per object, its bounding ellipsoids in its own frame (pivot at 0, y up)
  support     per object, a grid over the viewer's x-z plane of where there is surface to stand on

export_scene.py calls collision_data() and writes the result to collision.dat and scene.json.
"""
import base64

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.ndimage import binary_dilation

SIGMA_SCALE = 1.0   # scene Gaussians become their 1-sigma ellipsoids, as in Splat-Nav (Remark 1)
BODY_PARTS = 24     # bounding ellipsoids that cover an object
BODY_MARGIN = 0.03  # extra clearance around the object, as a share of each ellipsoid's size
CONTACT_TOL = 0.04  # Gaussians within this share of the object's height above its plane are the surface
SURFACE_DEPTH = 0.3  # the surface's Gaussians: from this share of the object's height under its plane
                     # (a splat's surface is a layer, mostly under the fitted top) up to CONTACT_TOL
SUPPORT_REACH = 30  # how far from where an object stands to map surface and obstacles, in object radii
OUTLINE = 1.2       # obstacles this many object radii from its axis, where it stands, are part of it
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


def body_ellipsoids(points, own_radius, height, parts=BODY_PARTS, margin=BODY_MARGIN):
    """The object as a union of bounding ellipsoids (the notebook's step 2): k-means splits its solid
    Gaussians into parts; each part gets an ellipsoid around their centers, grown by their own 1-sigma
    radius so it contains the Gaussians too. Returns centers (k, 3) and covariances (k, 3, 3)."""
    parts = max(1, min(parts, len(points) // 20))
    _, labels = kmeans2(points, parts, seed=5561, minit="++")
    eps = (0.02 * height) ** 2
    mus, covs = [], []
    for j in range(parts):
        pts = points[labels == j]
        if len(pts) < 4:
            continue
        c = pts.mean(axis=0)
        lam, V = np.linalg.eigh(np.cov((pts - c).T) + eps * np.eye(3))
        mahal = np.sqrt(((((pts - c) @ V) ** 2) / lam).sum(axis=1))
        semi = (np.percentile(mahal, 99.5) * np.sqrt(lam) + np.percentile(own_radius[labels == j], 99)) * (1 + margin)
        mus.append(c)
        covs.append(V @ np.diag(semi ** 2) @ V.T)
    return np.array(mus), np.array(covs)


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


def support_grid(points_xz, footprint_xz, footprint_radius, width):
    """Where an object can stand, over the viewer's x-z plane: cells within the notebook's support
    distance, max(0.35 footprint radius, 5% of its width), of a surface Gaussian, plus the spot it
    stands on (the surface there may be missing, hidden under it). The viewer counts the share of
    footprint samples on such cells."""
    reach = max(0.35 * footprint_radius, 0.05 * width)
    cell = reach / 2
    lo = np.minimum(points_xz.min(axis=0), footprint_xz - footprint_radius) - reach
    hi = np.maximum(points_xz.max(axis=0), footprint_xz + footprint_radius) + reach
    nx, nz = np.ceil((hi - lo) / cell).astype(int) + 1
    grid = np.zeros((nz, nx), dtype=bool)
    ix, iz = np.floor((points_xz - lo) / cell).astype(int).T
    grid[iz, ix] = True
    gz, gx = np.mgrid[0:nz, 0:nx]
    centers = np.stack([gx, gz], axis=-1) * cell + lo + cell / 2
    grid |= np.linalg.norm(centers - footprint_xz, axis=-1) < 1.1 * footprint_radius
    r = int(np.ceil(reach / cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    grid = binary_dilation(grid, structure=(xx * xx + yy * yy) * cell * cell <= reach * reach)
    return {"origin": np.round(lo, 6).tolist(), "cell": round(float(cell), 6), "cols": int(nx), "rows": int(nz),
            "bits": base64.b64encode(np.packbits(grid.ravel())).decode()}


def collision_data(xyz, quats, log_scales, opacity, keep_bg, objects, M, origin, solid):
    """Everything the viewer needs to keep objects out of the scene and on their surface.

    objects: list of (name, mask of its Gaussians, geometry from export_scene.object_geometry).
    M, origin: the viewer frame (p_viewer = M (p - origin)).
    Returns (obstacles as float32 (N, 9): center xyz and covariance xx xy xz yy yz zz in the viewer
    frame, blocks as uint8 (N,): bit k set if the obstacle blocks object k, per-object dicts)."""
    if len(objects) > 8:
        raise ValueError("Collision data holds at most 8 movable objects (one bit each).")
    solid_bg = keep_bg & (opacity >= solid)
    candidates = np.zeros(len(xyz), dtype=bool)
    per_object, wanted = [], []
    for name, mask, g in objects:
        up, pivot, H, R = g["up"], g["pivot"], g["height"], g["radius"]
        rel = xyz - pivot
        h = rel @ up
        rad = np.linalg.norm(rel - np.outer(h, up), axis=1)

        P = mask & (opacity >= solid)
        own = np.sqrt(np.linalg.eigvalsh(covariances(quats[P], log_scales[P]))[:, -1])
        mu_b, S_b = body_ellipsoids(xyz[P], own, H)
        top = float(((mu_b - pivot) @ up + np.sqrt(np.einsum("i,nij,j->n", up, S_b, up))).max())

        # Obstacles for this object: above the surface it rests on, and low enough to reach its body.
        near = solid_bg & (h > CONTACT_TOL * H) & (h < top + 0.5 * H) & (rad < (SUPPORT_REACH + 2) * R)
        idx = np.nonzero(near)[0]
        S = covariances(quats[idx], log_scales[idx])
        low = h[idx] - np.sqrt(np.einsum("i,nij,j->n", up, S, up))
        keep = low < top
        idx, S = idx[keep], S[keep]
        start_hits = touching(xyz[idx], S, mu_b, S_b) | (rad[idx] < OUTLINE * R)
        wanted.append(idx[~start_hits])
        candidates[idx] = True

        surface = solid_bg & (h > -SURFACE_DEPTH * H) & (h <= CONTACT_TOL * H) & (rad < SUPPORT_REACH * R)
        to_xz = lambda p: ((p - origin) @ M.T)[:, [0, 2]]
        per_object.append({
            # Body ellipsoids in the object's own frame: pivot at 0, viewer axes.
            "body": np.round(np.concatenate([(mu_b - pivot) @ M.T, sym6(M @ S_b @ M.T)], axis=1), 6).tolist(),
            "support": support_grid(to_xz(xyz[surface]), to_xz(pivot[None])[0], g["footprint_radius"], 2 * R),
            "obstacles_ignored": int(start_hits.sum()), "obstacles": int(len(idx) - start_hits.sum())})

    ids = np.nonzero(candidates)[0]
    row = np.full(len(xyz), -1)
    row[ids] = np.arange(len(ids))
    blocks = np.zeros(len(ids), dtype=np.uint8)
    for k, idx in enumerate(wanted):
        blocks[row[idx]] |= np.uint8(1 << k)
    ids, blocks = ids[blocks > 0], blocks[blocks > 0]
    S = M @ covariances(quats[ids], log_scales[ids]) @ M.T
    obstacles = np.concatenate([(xyz[ids] - origin) @ M.T, sym6(S)], axis=1).astype(np.float32)
    return obstacles, blocks, per_object


def sym6(S):
    """(N, 3, 3) symmetric matrices as (N, 6): xx xy xz yy yz zz."""
    return S[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
