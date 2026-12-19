// Collision checks for the viewer: the notebook's "Implementing Collision Check" (Splat-Nav, Chen et al.
// 2024, arXiv:2403.02751), run in the browser on the data tools/collision.py exports.
//
// Every obstacle is a bounding ellipsoid of the solid scene Gaussians in one voxel (each Gaussian its
// 1-sigma ellipsoid), or one Gaussian larger than a voxel as it is; each object is a union of bounding
// ellipsoids in its own frame. What lies under an
// object's base (up to a small contact tolerance) is what it stands on, not an obstacle, so it can rest
// on any surface. Two ellipsoids a (fixed) and b are disjoint iff, for some s in (0, 1),
//   K(s) = d^T M(s)^-1 d > 1,   M(s) = S_a / (1 - s) + S_b / s,   d = mu_b - mu_a    (Theorem 1).
// K is concave in s, so bisection on the sign of dK/ds = -x^T (S_a / (1-s)^2 - S_b / s^2) x, x = M^-1 d,
// finds its maximum (Algorithm 1). When b slides by w, the worst point of the slide for a given s is
// d + t w with t = -(w^T M^-1 d) / (w^T M^-1 w) clamped to [0, 1] (Corollary 2). The paper diagonalizes
// M to batch many pairs on a GPU; one pair at a time, a 3x3 solve per step is simpler and gives the
// same K. Stopping the bisection early can only under-estimate K: a near miss may count as a hit, a
// real hit is never missed. And any one s with K(s) > 1 already proves a pair apart, so the check
// stops there: most pairs whose boxes overlap are settled at the first step.

const SUPPORT_MIN = 0.5; // share of the footprint that must have surface under it (as in the notebook)
const ROTATE_STEP = (5 * Math.PI) / 180; // turns are checked every 5 degrees
const SWEEP_PIECE = 0.1; // a move is checked in pieces at most this many object radii long
const SEARCH_STEPS = 10; // binary-search steps for how far a slide gets before it touches something
const ON_SURFACE = 0.3; // an object stands on a surface within this share of its height of its base
const SETTLE = 0.05; // on landing, it may stop this share of its height above the surface (on its grain);
                    // higher up, it is resting on something else there, and it is refused

// Points spread evenly over a unit disk (the footprint), for the support check: as in the notebook.
const FOOTPRINT = [[0, 0]];
for (let a = 0; a < 12; a++) {
  for (let r = 0; r < 6; r++) {
    const radius = Math.sqrt(0.05 + (0.95 * r) / 5);
    const angle = (2 * Math.PI * a) / 12;
    FOOTPRINT.push([radius * Math.cos(angle), radius * Math.sin(angle)]);
  }
}

// --- Small 3x3 symmetric helpers: a symmetric matrix is [xx, xy, xz, yy, yz, zz] -------------------
function solveSym(m, v, out) {
  // out = m^-1 v, by the adjugate.
  const a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5];
  const A = d * f - e * e, B = c * e - b * f, C = b * e - c * d;
  const det = a * A + b * B + c * C;
  const D = a * f - c * c, E = b * c - a * e, F = a * d - b * b;
  out[0] = (A * v[0] + B * v[1] + C * v[2]) / det;
  out[1] = (B * v[0] + D * v[1] + E * v[2]) / det;
  out[2] = (C * v[0] + E * v[1] + F * v[2]) / det;
  return out;
}

function quadSym(m, x) {
  // x^T m x
  return m[0] * x[0] * x[0] + m[3] * x[1] * x[1] + m[5] * x[2] * x[2]
    + 2 * (m[1] * x[0] * x[1] + m[2] * x[0] * x[2] + m[4] * x[1] * x[2]);
}

const M = new Float64Array(6), dM = new Float64Array(6);
const x = new Float64Array(3), mw = new Float64Array(3), dd = new Float64Array(3);

/**
 * max over s of K for fixed ellipsoid (Sa) and ellipsoid (Sb) at offset d, sliding by w (or not).
 * Returns early, with the first K(s) found above `stopAbove`, once the answer is clear.
 */
export function maxK(Sa, Sb, d, w, steps = 10, stopAbove = Infinity) {
  let lo = 0, hi = 1;
  for (let i = 0; ; i++) {
    const s = 0.5 * (lo + hi), a = 1 / (1 - s), b = 1 / s;
    for (let k = 0; k < 6; k++) M[k] = a * Sa[k] + b * Sb[k];
    dd[0] = d[0]; dd[1] = d[1]; dd[2] = d[2];
    if (w) {
      solveSym(M, w, mw);
      const ww = mw[0] * w[0] + mw[1] * w[1] + mw[2] * w[2];
      if (ww > 0) {
        const t = Math.min(1, Math.max(0, -(mw[0] * d[0] + mw[1] * d[1] + mw[2] * d[2]) / ww));
        dd[0] += t * w[0]; dd[1] += t * w[1]; dd[2] += t * w[2];
      }
    }
    solveSym(M, dd, x);
    const K = x[0] * dd[0] + x[1] * dd[1] + x[2] * dd[2];
    if (i === steps || K > stopAbove) return K;
    for (let k = 0; k < 6; k++) dM[k] = a * a * Sa[k] - b * b * Sb[k];
    if (-quadSym(dM, x) > 0) lo = s; else hi = s;
  }
}

function rotateSym(S, c, s, out) {
  // R S R^T for R a turn by yaw about y: [[c, 0, s], [0, 1, 0], [-s, 0, c]].
  const [xx, xy, xz, yy, yz, zz] = S;
  out[0] = c * c * xx + 2 * c * s * xz + s * s * zz;
  out[1] = c * xy + s * yz;
  out[2] = c * s * (zz - xx) + (c * c - s * s) * xz;
  out[3] = yy;
  out[4] = c * yz - s * xy;
  out[5] = s * s * xx - 2 * c * s * xz + c * c * zz;
  return out;
}

function decodeBits(b64) {
  const raw = atob(b64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

// --- The checker ---------------------------------------------------------------------------------
export class Collider {
  /**
   * info: scene.json's "collision"; buffer: collision.dat; objects: the viewer's objects, each with
   * info (its scene.json entry, with body and support) and holder (its THREE.Group: position, rotation.y).
   */
  constructor(info, buffer, objects) {
    const n = info.obstacles;
    this.steps = info.bisection_steps ?? 10;
    this.objects = objects;
    this.enabled = true;
    this.obs = new Float32Array(buffer, 0, n * 9);
    this.blocks = new Uint8Array(buffer, n * 36, n);
    this.Sa = new Float64Array(6);

    // Axis-aligned boxes around the obstacles, and a grid over x-z that lists the ones in each cell.
    this.lo = new Float32Array(n * 3);
    this.hi = new Float32Array(n * 3);
    let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
    for (let i = 0; i < n; i++) {
      const o = this.obs.subarray(i * 9, i * 9 + 9);
      const half = [Math.sqrt(o[3]), Math.sqrt(o[6]), Math.sqrt(o[8])];
      for (let k = 0; k < 3; k++) {
        this.lo[3 * i + k] = o[k] - half[k];
        this.hi[3 * i + k] = o[k] + half[k];
      }
      x0 = Math.min(x0, this.lo[3 * i]); x1 = Math.max(x1, this.hi[3 * i]);
      z0 = Math.min(z0, this.lo[3 * i + 2]); z1 = Math.max(z1, this.hi[3 * i + 2]);
    }
    const radius = Math.min(...objects.map((o) => o.info.radius));
    const cell = Math.max(0.25 * radius, (x1 - x0) / 512, (z1 - z0) / 512, 1e-6);
    const grid = { x0, z0, cell, nx: Math.max(1, Math.ceil((x1 - x0) / cell)), nz: Math.max(1, Math.ceil((z1 - z0) / cell)) };
    const range = (i) => [this.cellOf(grid, this.lo[3 * i], this.lo[3 * i + 2]), this.cellOf(grid, this.hi[3 * i], this.hi[3 * i + 2])];
    const counts = new Uint32Array(grid.nx * grid.nz + 1);
    for (let i = 0; i < n; i++) {
      const [[ax, az], [bx, bz]] = range(i);
      for (let z = az; z <= bz; z++) for (let xx = ax; xx <= bx; xx++) counts[z * grid.nx + xx + 1]++;
    }
    for (let c = 1; c < counts.length; c++) counts[c] += counts[c - 1];
    grid.start = counts;
    grid.items = new Uint32Array(counts[counts.length - 1]);
    const fill = counts.slice(0, -1);
    for (let i = 0; i < n; i++) {
      const [[ax, az], [bx, bz]] = range(i);
      for (let z = az; z <= bz; z++) for (let xx = ax; xx <= bx; xx++) grid.items[fill[z * grid.nx + xx]++] = i;
    }
    this.grid = grid;
    this.seen = new Uint32Array(n);
    this.stamp = 0;

    this.contactTol = info.contact_tol ?? 0.04;
    this.bodies = objects.map((o) => (o.info.body ?? []).map((b) => ({ mu: b.slice(0, 3), S: Float64Array.from(b.slice(3)) })));
    this.surfaces = (info.surfaces ?? []).map((s) => ({ ...s, bits: decodeBits(s.bits) }));
  }

  cellOf(grid, xw, zw) {
    const cx = Math.min(grid.nx - 1, Math.max(0, Math.floor((xw - grid.x0) / grid.cell)));
    const cz = Math.min(grid.nz - 1, Math.max(0, Math.floor((zw - grid.z0) / grid.cell)));
    return [cx, cz];
  }

  /** Object k's body ellipsoids at a pose {x, y, z, yaw}: world centers, covariances and half sizes. */
  bodyAt(k, pose) {
    const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
    return this.bodies[k].map(({ mu, S }) => {
      const Sw = rotateSym(S, c, s, new Float64Array(6));
      return {
        mu: [c * mu[0] + s * mu[2] + pose.x, mu[1] + pose.y, -s * mu[0] + c * mu[2] + pose.z],
        S: Sw, half: [Math.sqrt(Sw[0]), Math.sqrt(Sw[3]), Math.sqrt(Sw[5])],
      };
    });
  }

  poseOf(k) {
    const h = this.objects[k].holder;
    return { x: h.position.x, y: h.position.y, z: h.position.z, yaw: h.rotation.y };
  }

  /**
   * What object k hits at `pose`, or anywhere on the straight move from there by (dx, dy, dz) at the
   * same yaw: {kind: "obstacle", at: [x, y, z]}, {kind: "object", name, at}, or null if nothing.
   * Obstacles centered below the lowest base along the move (plus the contact tolerance) are what it
   * stands on, and do not count.
   */
  hit(k, pose, dx = 0, dz = 0, dy = 0) {
    const w = dx || dy || dz ? [dx, dy, dz] : null;
    const bit = 1 << k;
    const floor = pose.y + Math.min(0, dy) + this.contactTol * this.objects[k].info.height;
    const d = [0, 0, 0];
    const others = this.objects.map((_, m) => (m === k ? null : this.bodyAt(m, this.poseOf(m))));
    for (const b of this.bodyAt(k, pose)) {
      const lo = [0, 1, 2].map((i) => Math.min(b.mu[i], b.mu[i] + [dx, dy, dz][i]) - b.half[i]);
      const hi = [0, 1, 2].map((i) => Math.max(b.mu[i], b.mu[i] + [dx, dy, dz][i]) + b.half[i]);
      // The other movable objects, where they stand now.
      for (let m = 0; m < others.length; m++) {
        for (const a of others[m] ?? []) {
          if (a.mu.some((v, i) => v + a.half[i] < lo[i] || v - a.half[i] > hi[i])) continue;
          for (let i = 0; i < 3; i++) d[i] = b.mu[i] - a.mu[i];
          if (maxK(a.S, b.S, d, w, this.steps, 1) <= 1) return { kind: "object", name: this.objects[m].info.name, at: a.mu };
        }
      }
      // The scene in the grid cells the move passes over.
      const g = this.grid;
      const [ax, az] = this.cellOf(g, lo[0], lo[2]);
      const [bx, bz] = this.cellOf(g, hi[0], hi[2]);
      const stamp = ++this.stamp;
      const o = this.obs;
      for (let cz = az; cz <= bz; cz++) {
        for (let cx = ax; cx <= bx; cx++) {
          const c = cz * g.nx + cx;
          for (let j = g.start[c]; j < g.start[c + 1]; j++) {
            const i = g.items[j];
            if (this.seen[i] === stamp || !(this.blocks[i] & bit)) continue;
            this.seen[i] = stamp;
            const i3 = 3 * i, i9 = 9 * i;
            if (o[i9 + 1] < floor) continue; // what it stands on
            if (this.hi[i3] < lo[0] || this.lo[i3] > hi[0] || this.hi[i3 + 1] < lo[1] || this.lo[i3 + 1] > hi[1]
                || this.hi[i3 + 2] < lo[2] || this.lo[i3 + 2] > hi[2]) continue;
            for (let q = 0; q < 6; q++) this.Sa[q] = o[i9 + 3 + q];
            d[0] = b.mu[0] - o[i9]; d[1] = b.mu[1] - o[i9 + 1]; d[2] = b.mu[2] - o[i9 + 2];
            if (maxK(this.Sa, b.S, d, w, this.steps, 1) <= 1) return { kind: "obstacle", at: [o[i9], o[i9 + 1], o[i9 + 2]] };
          }
        }
      }
    }
    return null;
  }

  /** Share of object k's footprint, centered at (x, z), over surface s. */
  coverage(k, s, xw, zw) {
    const r = this.objects[k].info.footprint_radius;
    let on = 0;
    for (const [u, v] of FOOTPRINT) {
      const cx = Math.floor((xw + u * r - s.origin[0]) / s.cell);
      const cz = Math.floor((zw + v * r - s.origin[1]) / s.cell);
      if (cx < 0 || cz < 0 || cx >= s.cols || cz >= s.rows) continue;
      const bit = cz * s.cols + cx;
      on += (s.bits[bit >> 3] >> (7 - (bit & 7))) & 1;
    }
    return on / FOOTPRINT.length;
  }

  /** Whether object k, with its base at height y, stands on a surface at (x, z). */
  supported(k, xw, zw, y) {
    if (!this.surfaces.length) return true;
    const tol = ON_SURFACE * this.objects[k].info.height;
    return this.surfaces.some((s) => Math.abs(s.y - y) <= tol && this.coverage(k, s, xw, zw) >= SUPPORT_MIN);
  }

  /** The highest surface object k could come down on from height y at (x, z), or null. */
  surfaceBelow(k, xw, zw, y) {
    const tol = ON_SURFACE * this.objects[k].info.height;
    let best = null;
    for (const s of this.surfaces) {
      if (s.y <= y + tol && (!best || s.y > best.y) && this.coverage(k, s, xw, zw) >= SUPPORT_MIN) best = s;
    }
    return best;
  }

  /**
   * Move object k in a straight line by (dx, dy, dz), as far as it goes before touching something.
   * Returns {t, blocked}: the share of the move made, and what stopped it (or null). It stops just short
   * of contact, as in the notebook; one that already overlaps something (with checks just turned on)
   * may move anywhere it no longer does.
   */
  sweep(k, pose, dx, dy, dz) {
    const length = Math.hypot(dx, dy, dz);
    if (length < 1e-9) return { t: 1, blocked: null };
    if (this.hit(k, pose)) {
      const blocked = this.hit(k, { ...pose, x: pose.x + dx, y: pose.y + dy, z: pose.z + dz });
      return { t: blocked ? 0 : 1, blocked };
    }
    // In short pieces: the swept test is safe but loose over a long move (it takes the worst point of
    // the move for each s on its own), and would stop things that the path never comes near.
    const pieces = Math.max(1, Math.ceil(length / (SWEEP_PIECE * this.objects[k].info.radius)));
    for (let j = 0; j < pieces; j++) {
      const t0 = j / pieces, u = 1 / pieces;
      const from = { ...pose, x: pose.x + t0 * dx, y: pose.y + t0 * dy, z: pose.z + t0 * dz };
      const blocked = this.hit(k, from, u * dx, u * dz, u * dy);
      if (!blocked) continue;
      let lo = 0, hi = u;
      for (let i = 0; i < SEARCH_STEPS; i++) {
        const mid = 0.5 * (lo + hi);
        if (this.hit(k, from, mid * dx, mid * dz, mid * dy)) hi = mid; else lo = mid;
      }
      // Back off a hair (1% of the object's width) so it isn't left touching.
      return { t: Math.max(0, t0 + lo - (0.02 * this.objects[k].info.radius) / length), blocked };
    }
    return { t: 1, blocked: null };
  }

  /**
   * Slide object k along its surface toward (tx, tz). Returns {x, z, blocked}: where it got to, and
   * what stopped it (a hit() result, {kind: "edge"} past the surface's edge, or null). One off any
   * surface (lifted with checks off) may slide anywhere.
   */
  slide(k, tx, tz) {
    const pose = this.poseOf(k);
    const dx = tx - pose.x, dz = tz - pose.z;
    let { t, blocked } = this.sweep(k, pose, dx, 0, dz);
    const at = (u) => [pose.x + u * dx, pose.z + u * dz];
    if (this.supported(k, pose.x, pose.z, pose.y) && !this.supported(k, ...at(t), pose.y)) {
      let lo = 0, hi = t;
      for (let i = 0; i < SEARCH_STEPS; i++) {
        const mid = 0.5 * (lo + hi);
        if (this.supported(k, ...at(mid), pose.y)) lo = mid; else hi = mid;
      }
      t = lo;
      blocked = { kind: "edge" };
    }
    const [x, z] = at(t);
    return { x, z, blocked };
  }

  /**
   * Move object k toward (tx, tz) like slide(), but when something stops it, carry on along whatever
   * part of the move is still free (first along x, then along z), so it glides along walls and edges.
   */
  move(k, tx, tz) {
    const h = this.objects[k].holder;
    const first = this.slide(k, tx, tz);
    h.position.x = first.x; h.position.z = first.z;
    if (!first.blocked) return first;
    for (const axis of ["x", "z"]) {
      const target = axis === "x" ? [tx, h.position.z] : [h.position.x, tz];
      const r = this.slide(k, ...target);
      h.position.x = r.x; h.position.z = r.z;
    }
    return { x: h.position.x, z: h.position.z, blocked: first.blocked };
  }

  /**
   * Move object k freely in 3D toward (tx, ty, tz), as the move gizmo does: up off its surface, over
   * things, down onto another. Stops before contact and carries on along the free axes, like move();
   * no surface needed under it until drop().
   */
  lift(k, tx, ty, tz) {
    const h = this.objects[k].holder;
    const pose = this.poseOf(k);
    const first = this.sweep(k, pose, tx - pose.x, ty - pose.y, tz - pose.z);
    h.position.set(pose.x + first.t * (tx - pose.x), pose.y + first.t * (ty - pose.y), pose.z + first.t * (tz - pose.z));
    if (!first.blocked) return { blocked: null };
    for (const axis of ["x", "y", "z"]) {
      const p = this.poseOf(k);
      const delta = { x: 0, y: 0, z: 0 };
      delta[axis] = { x: tx, y: ty, z: tz }[axis] - p[axis];
      const r = this.sweep(k, p, delta.x, delta.y, delta.z);
      h.position[axis] = p[axis] + r.t * delta[axis];
    }
    return { blocked: first.blocked };
  }

  /**
   * Let object k come down onto the highest surface under it. Returns {y, blocked}: the height its base
   * lands at, or null with why it can't land there ({kind: "nothing"}: no surface under it; or what is
   * in the way). It may settle a little above the surface, on the splat's uneven grain.
   */
  drop(k) {
    const pose = this.poseOf(k);
    const s = this.surfaceBelow(k, pose.x, pose.z, pose.y);
    if (!s) return { y: null, blocked: { kind: "nothing" } };
    const dy = s.y - pose.y;
    const { t, blocked } = this.sweep(k, pose, 0, dy, 0);
    const y = pose.y + t * dy;
    if (blocked && y - s.y > SETTLE * this.objects[k].info.height) return { y: null, blocked };
    return { y, blocked: null };
  }

  /** Turn object k by `angle` (radians) about y, checked every 5 degrees; stops before contact. */
  turn(k, angle) {
    const pose = this.poseOf(k);
    if (this.hit(k, pose)) return { yaw: pose.yaw + angle, blocked: null };
    const steps = Math.max(1, Math.ceil(Math.abs(angle) / ROTATE_STEP));
    let yaw = pose.yaw;
    for (let i = 1; i <= steps; i++) {
      const next = pose.yaw + (angle * i) / steps;
      const blocked = this.hit(k, { ...pose, yaw: next });
      if (blocked) return { yaw, blocked };
      yaw = next;
    }
    return { yaw, blocked: null };
  }
}
