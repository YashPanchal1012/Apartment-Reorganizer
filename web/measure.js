// Origin frame and tape measure, drawn as a 2D overlay over the canvas (so lines stay crisp and always
// show, even inside a splat). The scene's frame comes from tools/export_scene.py: the origin is the first
// object's pivot on its support surface, y is that surface's normal, and lengths are in COLMAP units,
// which have no real-world scale. Measure one thing whose real length you know and the viewer turns
// every length into centimeters (kept per scene in localStorage).
import * as THREE from "three";

const SVG = "http://www.w3.org/2000/svg";
// tick: which way the tick marks stick out; nudge: where the tick numbers sit, in pixels.
const AXES = [
  { name: "X", dir: new THREE.Vector3(1, 0, 0), tick: new THREE.Vector3(0, 1, 0), nudge: [0, 13], color: "#ff6159" },
  { name: "Y", dir: new THREE.Vector3(0, 1, 0), tick: new THREE.Vector3(1, 0, 0), nudge: [18, 0], color: "#4cd964" },
  { name: "Z", dir: new THREE.Vector3(0, 0, 1), tick: new THREE.Vector3(0, 1, 0), nudge: [0, 13], color: "#4c9bff" },
];
const scaleKey = (scene) => `apartment-reorganizer:cm-per-unit:${scene}`;

/** 1, 2 or 5 times a power of ten, near x. */
function niceStep(x) {
  const p = 10 ** Math.floor(Math.log10(x));
  const m = x / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

const trim = (x) => String(+x.toPrecision(3));

/** A length in scene units, in centimeters (or meters) once the scale is known. */
export function formatLength(u, cmPerUnit) {
  if (!cmPerUnit) return `${trim(u)} u`;
  const cm = u * cmPerUnit;
  return cm >= 100 ? `${(cm / 100).toFixed(2)} m` : `${cm.toFixed(1)} cm`;
}

/** Where scene points land on screen, with segments cut at the camera's near plane. */
class Overlay {
  constructor(stage, camera) {
    this.stage = stage;
    this.camera = camera;
    this.svg = document.createElementNS(SVG, "svg");
    this.svg.classList.add("overlay");
    this.tags = document.createElement("div");
    this.tags.classList.add("tags");
    stage.append(this.svg, this.tags);
  }

  begin() {
    this.camera.updateMatrixWorld();
    this.w = this.stage.clientWidth;
    this.h = this.stage.clientHeight;
    this.zNear = -this.camera.near * 1.01;
  }

  toScreen(v) { // v in view space, in front of the camera
    const p = v.clone().applyMatrix4(this.camera.projectionMatrix);
    return [((p.x + 1) / 2) * this.w, ((1 - p.y) / 2) * this.h];
  }

  view(p) { return p.clone().applyMatrix4(this.camera.matrixWorldInverse); }

  screenPoint(p) {
    const v = this.view(p);
    return v.z < this.zNear ? this.toScreen(v) : null;
  }

  screenSegment(a, b) {
    let [va, vb] = [this.view(a), this.view(b)];
    if (va.z >= this.zNear && vb.z >= this.zNear) return null;
    if (va.z >= this.zNear) va = va.clone().lerp(vb, (this.zNear - va.z) / (vb.z - va.z));
    if (vb.z >= this.zNear) vb = vb.clone().lerp(va, (this.zNear - vb.z) / (va.z - vb.z));
    return [...this.toScreen(va), ...this.toScreen(vb)];
  }

  make(tag, cls, parent = this.svg) {
    const el = parent === this.svg ? document.createElementNS(SVG, tag) : document.createElement(tag);
    el.setAttribute("class", cls);
    parent.append(el);
    return el;
  }

  line(cls, color) {
    const el = this.make("line", cls);
    if (color) el.style.stroke = color;
    return el;
  }

  dot(cls) { return this.make("circle", cls); }
  tag(cls) { return this.make("div", cls, this.tags); }

  setLine(el, a, b) {
    const s = this.screenSegment(a, b);
    el.style.display = s ? "" : "none";
    if (s) ["x1", "y1", "x2", "y2"].forEach((k, i) => el.setAttribute(k, s[i].toFixed(1)));
  }

  setDot(el, p) {
    const s = this.screenPoint(p);
    el.style.display = s ? "" : "none";
    if (s) { el.setAttribute("cx", s[0].toFixed(1)); el.setAttribute("cy", s[1].toFixed(1)); }
  }

  setTag(el, p, html, [dx, dy] = [0, 0]) {
    const s = this.screenPoint(p);
    el.style.display = s ? "" : "none";
    if (s) el.style.transform = `translate(${(s[0] + dx).toFixed(1)}px, ${(s[1] + dy).toFixed(1)}px) translate(-50%, -50%)`;
    if (html !== undefined && el.dataset.html !== html) el.innerHTML = el.dataset.html = html;
  }
}

/** A measured point: on an object (in its frame, so it moves with it) or fixed in the scene. */
function worldPoint(end) {
  return end.obj ? end.obj.holder.localToWorld(end.local.clone()) : end.local.clone();
}

export class Measure {
  constructor(stage, camera) {
    this.overlay = new Overlay(stage, camera);
    this.scene = null;
    this.cmPerUnit = null;
    this.axesShown = true;
    this.axisLength = 1;
    this.axes = []; // overlay elements of the origin frame, with where they go: [{ el, kind, at, to?, html? }]
    this.list = []; // finished measurements: { a, b, line, dots, tag }
    this.pending = null; // { end, dot } after the first click
  }

  /** A new scene: its saved scale, and an origin frame sized to its objects. */
  setScene(name, axisLength) {
    this.clear();
    this.scene = name;
    this.axisLength = axisLength;
    const saved = Number(localStorage.getItem(scaleKey(name)));
    this.cmPerUnit = saved > 0 ? saved : null;
    this.buildAxes();
  }

  get unit() { return this.cmPerUnit ? "cm" : "u"; }
  get last() { return this.list.at(-1) ?? null; }
  length(m) { return worldPoint(m.a).distanceTo(worldPoint(m.b)); }

  // --- Origin frame ------------------------------------------------------------------------------
  buildAxes() {
    for (const a of this.axes) a.el.remove();
    this.axes = [];
    const o = this.overlay;
    const f = this.cmPerUnit ?? 1; // displayed units per scene unit
    const shown = niceStep((this.axisLength * f) / 4); // tick spacing in displayed units
    const n = Math.max(1, Math.round((this.axisLength * f) / shown));
    const meters = this.cmPerUnit && shown >= 100;
    const unit = this.cmPerUnit ? (meters ? "m" : "cm") : "u";
    const label = (i) => trim((i * shown) / (meters ? 100 : 1));
    const step = shown / f; // in scene units
    const origin = new THREE.Vector3();
    for (const axis of AXES) {
      const end = axis.dir.clone().multiplyScalar(n * step);
      this.axes.push({ el: o.line("axis", axis.color), kind: "line", at: origin, to: end });
      for (let i = 1; i <= n; i++) {
        const at = axis.dir.clone().multiplyScalar(i * step);
        const half = axis.tick.clone().multiplyScalar(0.12 * step);
        this.axes.push({ el: o.line("tick", axis.color), kind: "line", at: at.clone().sub(half), to: at.clone().add(half) });
        this.axes.push({ el: o.tag("tag tick-label"), kind: "tag", at, nudge: axis.nudge, html: label(i) });
      }
      const tag = o.tag("tag axis-label");
      tag.style.color = axis.color;
      this.axes.push({ el: tag, kind: "tag", at: axis.dir.clone().multiplyScalar((n + 0.3) * step),
                       html: `${axis.name} <span>${unit}</span>` });
    }
    this.axes.push({ el: o.dot("origin"), kind: "dot", at: origin });
    this.axes.push({ el: o.tag("tag origin-label"), kind: "tag", at: origin, nudge: [-11, 11], html: "O" });
  }

  showAxes(on) {
    this.axesShown = on;
    for (const a of this.axes) a.el.style.visibility = on ? "" : "hidden";
  }

  // --- Measurements --------------------------------------------------------------------------------
  /** The first point of a measurement, or the second, which finishes it (returned). */
  addPoint(end) {
    const o = this.overlay;
    if (!this.pending) {
      this.pending = { end, dot: o.dot("end pending") };
      return null;
    }
    const m = { a: this.pending.end, b: end, line: o.line("measure"), dots: [this.pending.dot, o.dot("end")],
                tag: o.tag("tag measure-label") };
    m.dots[0].setAttribute("class", "end");
    this.pending = null;
    this.list.push(m);
    return m;
  }

  cancelPending() {
    if (!this.pending) return false;
    this.pending.dot.remove();
    this.pending = null;
    return true;
  }

  clear() {
    this.cancelPending();
    for (const m of this.list) [m.line, ...m.dots, m.tag].forEach((el) => el.remove());
    this.list = [];
  }

  /** Calibrate: the last measurement is really `cm` long. */
  setRealLength(cm) {
    const m = this.last;
    if (!m || !(cm > 0)) return false;
    this.cmPerUnit = cm / this.length(m);
    localStorage.setItem(scaleKey(this.scene), String(this.cmPerUnit));
    this.buildAxes();
    this.showAxes(this.axesShown);
    return true;
  }

  unsetScale() {
    this.cmPerUnit = null;
    localStorage.removeItem(scaleKey(this.scene));
    this.buildAxes();
    this.showAxes(this.axesShown);
  }

  describe(m) {
    const [a, b] = [worldPoint(m.a), worldPoint(m.b)];
    const d = b.clone().sub(a);
    const fmt = (u) => formatLength(u, this.cmPerUnit);
    return { total: fmt(d.length()), along: fmt(Math.hypot(d.x, d.z)), height: fmt(Math.abs(d.y)) };
  }

  // --- Every frame ---------------------------------------------------------------------------------
  update() {
    const o = this.overlay;
    o.begin();
    if (this.axesShown) {
      for (const a of this.axes) {
        if (a.kind === "line") o.setLine(a.el, a.at, a.to);
        else if (a.kind === "dot") o.setDot(a.el, a.at);
        else o.setTag(a.el, a.at, a.html, a.nudge);
      }
    }
    if (this.pending) o.setDot(this.pending.dot, worldPoint(this.pending.end));
    this.list.forEach((m, i) => {
      const [a, b] = [worldPoint(m.a), worldPoint(m.b)];
      o.setLine(m.line, a, b);
      o.setDot(m.dots[0], a);
      o.setDot(m.dots[1], b);
      const { total, along, height } = this.describe(m);
      const latest = i === this.list.length - 1;
      m.line.classList.toggle("latest", latest);
      m.tag.classList.toggle("latest", latest);
      o.setTag(m.tag, a.clone().lerp(b, 0.5),
        `<b>${i + 1}</b> ${total}<small>&harr; ${along} &middot; &varr; ${height}</small>`);
    });
  }
}
