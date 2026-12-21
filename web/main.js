// Apartment Reorganizer web viewer: load a prebuilt scene (from tools/export_scene.py) and let the
// visitor slide and turn its objects on their support surface. Everything renders in the browser.
// Objects stop at whatever they would hit and at the edge of their surface (collision.js), and in an
// inpainted scene each one casts its shadow again wherever it goes.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { SparkRenderer, SplatMesh, dyno } from "@sparkjsdev/spark";
import { Collider } from "./collision.js";
import { Measure, formatLength } from "./measure.js";

const SCENES = "scenes/";
const TURN_STEP = THREE.MathUtils.degToRad(15);
const ORBIT_FOV = { wide: 50, tall: 70 }; // vertical field of view, landscape vs portrait windows
const MAX_FOV = { wide: 60, tall: 80 };
// Clicks for measuring hit splats this opaque or more. These scenes build solid surfaces out of many faint
// splats, which Spark's default (0.2) looks straight through; a lone floater is ignored instead (pickPoint).
const PICK_OPACITY = 0.03;
const RING = { ok: 0x34c759, obstacle: 0xff453a, object: 0xff453a, edge: 0xff9f0a, nothing: 0xff9f0a };

const $ = (id) => document.getElementById(id);
const ui = {
  stage: $("stage"), scene: $("scene"), view: $("view"), status: $("status"), collide: $("collide"),
  note: $("note"), loading: $("loading"), loadingText: $("loading-text"), loadingBar: $("loading-bar"),
  measure: $("measure"), axes: $("axes"), measurePanel: $("measure-panel"), realLen: $("real-len"),
  scaleInfo: $("scale-info"),
};

// --- Renderer, camera, controls ------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x16181c);
ui.stage.appendChild(renderer.domElement);
const canvas = renderer.domElement;

const world = new THREE.Scene();
// Brush trains like gsplat's "classic" mode: every splat blurred by 0.3 px² on screen, its opacity left
// as is. Spark's default (blurAmount 0.3) also lowers the opacity of small splats to make up for the
// blur, as for splats trained with anti-aliasing; on these scenes that thins out whatever is far away
// or finely detailed, so blur them the way they were trained.
const spark = new SparkRenderer({ renderer, preBlurAmount: 0.3, blurAmount: 0 });
world.add(spark);
const camera = new THREE.PerspectiveCamera(ORBIT_FOV.wide, 1, 0.01, 500);
const shape = () => (camera.aspect < 1 ? "tall" : "wide");

// Move gizmo on the selected object, as in Blender: drag an arrow to move it along x, y (up) or z, or a
// square to move it in that plane. It lifts objects off their surface and puts them down on another.
// Created before the other pointer handlers, so a press on a handle starts the gizmo and nothing else.
const gizmo = new TransformControls(camera, canvas);
gizmo.setMode("translate");
gizmo.setSpace("world");
gizmo.size = 0.8;
const handle = new THREE.Object3D(); // what the gizmo moves: the selected object's center
world.add(handle);
world.add(gizmo.getHelper());
gizmo.attach(handle);
let lifting = null; // { obj, from } while the gizmo is dragged

// Object dragging. Registered before OrbitControls so a press on an object never reaches it.
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let drag = null;
canvas.addEventListener("pointerdown", onPointerDown);
canvas.addEventListener("pointermove", onPointerMove);
canvas.addEventListener("pointerup", onPointerUp);
canvas.addEventListener("pointercancel", (e) => { click = null; endDrag(e); });

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.maxPolarAngle = THREE.MathUtils.degToRad(88); // stay above the floor
controls.addEventListener("start", () => { ui.view.value = "-1"; }); // orbiting leaves the photo view
gizmo.addEventListener("dragging-changed", (e) => {
  controls.enabled = !e.value;
  if (e.value) startLift(); else endLift();
});
gizmo.addEventListener("objectChange", onLift);

function resize() {
  const { clientWidth: w, clientHeight: h } = ui.stage;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(ui.stage);
resize();

// Origin axes and the tape measure, drawn over the canvas.
const measure = new Measure(ui.stage, camera);
let measuring = false; // measure mode: a click places a point instead of grabbing an object
let click = null; // where a left press started in measure mode, to tell a click from an orbit

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(world, camera);
  measure.update();
});

// A small red marker on whatever stopped the last move.
const marker = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12),
  new THREE.MeshBasicMaterial({ color: RING.obstacle, depthTest: false, transparent: true, opacity: 0.85 }));
marker.renderOrder = 2;
marker.visible = false;
world.add(marker);
let markerTimer = 0;

// --- Shadows (inpainted scenes) ------------------------------------------------------------------
// tools/inpaint_scene.py takes each object's shadow out of the surface, so the spot where it stood is
// clean once it moves, and saves how much darker every cell of the surface was. The background's
// splats are darkened by that much, around wherever the object is now: the light stays where it is,
// so the shadow slides with the object but does not turn with it (as inpaint_scene.cast_shadow does).

function decodeBytes(b64) {
  const raw = atob(b64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

function shadowCaster(objInfo) {
  const s = objInfo.shadow;
  const map = new THREE.DataTexture(decodeBytes(s.ratio), s.cols, s.rows, THREE.RedFormat, THREE.UnsignedByteType);
  map.minFilter = map.magFilter = THREE.LinearFilter;
  map.unpackAlignment = 1;
  map.needsUpdate = true;
  const v3 = (a) => new THREE.Vector3(...a);
  return {
    local: v3(s.origin), map,
    origin: dyno.dynoVec3(v3(objInfo.pivot).add(v3(s.origin))),
    uniforms: {
      map: dyno.dynoSampler2D(map), u: dyno.dynoVec3(v3(s.u)), v: dyno.dynoVec3(v3(s.v)), n: dyno.dynoVec3(v3(s.n)),
      grid: dyno.dynoVec4(new THREE.Vector4(1 / s.cell, s.reach, s.start[1], s.start[0])),
      size: dyno.dynoVec2(new THREE.Vector2(s.cols, s.rows)), band: dyno.dynoVec2(new THREE.Vector2(...s.band)),
    },
  };
}

function shadowModifier(casters) {
  return dyno.dynoBlock({ gsplat: dyno.Gsplat }, { gsplat: dyno.Gsplat }, ({ gsplat }) => {
    for (const c of casters) {
      gsplat = new dyno.Dyno({
        inTypes: { gsplat: dyno.Gsplat, origin: "vec3", map: "sampler2D", u: "vec3", v: "vec3", n: "vec3",
                   grid: "vec4", size: "vec2", band: "vec2" },
        outTypes: { gsplat: dyno.Gsplat },
        inputs: { gsplat, origin: c.origin, ...c.uniforms },
        // grid: (1 / cell size, reach, first column, first row) of the cropped plane-cell grid.
        statements: ({ inputs: i, outputs: o }) => dyno.unindentLines(`
          ${o.gsplat} = ${i.gsplat};
          vec3 rel = ${i.gsplat}.center - ${i.origin};
          float h = dot(rel, ${i.n});
          vec2 cell = (vec2(dot(rel, ${i.v}), dot(rel, ${i.u})) + ${i.grid}.y) * ${i.grid}.x - ${i.grid}.zw;
          if (h > ${i.band}.x && h < ${i.band}.y && all(greaterThanEqual(cell, vec2(0.0))) && all(lessThan(cell, ${i.size}))) {
            ${o.gsplat}.rgba.rgb *= texture(${i.map}, cell / ${i.size}).r;
          }
        `),
      }).outputs.gsplat;
    }
    return { gsplat };
  });
}

// --- Scene loading -------------------------------------------------------------------------------
let current = null; // { info, root, background, objects: [{ info, holder, proxy, ring, home, caster }], collider }
let selected = null;

function say(text, isError = false) {
  ui.status.textContent = text;
  ui.status.classList.toggle("error", isError);
}

function setPose(object3d, pose) {
  object3d.position.fromArray(pose.position);
  object3d.quaternion.fromArray(pose.quaternion); // x, y, z, w
}

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status} ${res.statusText}`);
  return res.json();
}

async function loadScene(name) {
  ui.loading.classList.remove("hidden");
  ui.loadingText.textContent = "Loading scene…";
  ui.loadingBar.style.width = "0%";
  if (current) {
    world.remove(current.root);
    current.root.traverse((o) => o.dispose?.());
    for (const o of current.objects) o.caster?.map.dispose();
    current = null;
    selected = null;
    syncHandle();
    measure.clear();
  }
  const base = `${SCENES}${name}/`;
  const info = await fetchJson(`${base}scene.json`);
  const root = new THREE.Group();

  // Download progress over all files, from each file's own progress events.
  const progress = new Map();
  const onProgress = (file) => (e) => {
    if (!e.total) return;
    progress.set(file, [e.loaded, e.total]);
    const [loaded, total] = [...progress.values()].reduce((a, b) => [a[0] + b[0], a[1] + b[1]], [0, 0]);
    const pct = Math.round((100 * loaded) / total);
    ui.loadingBar.style.width = `${pct}%`;
    ui.loadingText.textContent = `Loading scene… ${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`;
  };

  // Collision data downloads alongside the splats. Without it the scene still works, objects just move
  // freely: say why rather than fail. (9 float32 and one byte per obstacle.)
  let collisionProblem = info.collision ? null : "This scene was exported without collision data: re-export it with tools/export_scene.py";
  const collisionData = !info.collision ? Promise.resolve(null) : fetch(base + info.collision.file)
    .then(async (r) => {
      const buffer = r.ok ? await r.arrayBuffer() : null;
      if (buffer?.byteLength === info.collision.obstacles * 37) return buffer;
      throw new Error(r.ok ? `got ${buffer.byteLength} bytes (status ${r.status})` : `${r.status} ${r.statusText}`);
    })
    .catch((err) => {
      console.warn(`Collision data ${base}${info.collision.file}: ${err.message}`);
      collisionProblem = `Couldn't load the collision data (${err.message}), so objects move freely.`;
      return null;
    });

  const casters = info.objects.map((o) => (o.shadow ? shadowCaster(o) : null));
  const live = casters.filter(Boolean);
  const background = new SplatMesh({
    url: base + info.background.file, onProgress: onProgress("bg"), minRaycastOpacity: PICK_OPACITY,
    ...(live.length ? { worldModifier: shadowModifier(live) } : {}),
  });
  setPose(background, info.background);
  root.add(background);
  const meshes = [background];

  const objects = info.objects.map((o, k) => {
    // holder: the object's frame in the scene (pivot on the support surface, y up). It is what moves.
    const holder = new THREE.Group();
    holder.position.fromArray(o.pivot);
    const mesh = new SplatMesh({ url: base + o.file, onProgress: onProgress(o.name), minRaycastOpacity: PICK_OPACITY });
    setPose(mesh, o.local);
    holder.add(mesh);
    meshes.push(mesh);

    // Invisible cylinder to click on, and a ring on the surface shown while hovering or dragging.
    const proxy = new THREE.Mesh(
      new THREE.CylinderGeometry(o.radius * 1.05, o.radius * 1.05, o.height, 24),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false }));
    proxy.position.y = o.height / 2;
    holder.add(proxy);
    const circle = new THREE.EllipseCurve(0, 0, o.footprint_radius, o.footprint_radius).getPoints(64);
    const ring = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(circle.map((p) => new THREE.Vector3(p.x, 0.003, p.y))),
      new THREE.LineBasicMaterial({ color: 0x34c759, depthTest: false, transparent: true }));
    ring.renderOrder = 1;
    ring.visible = false;
    holder.add(ring);

    root.add(holder);
    return { info: o, holder, mesh, proxy, ring, home: holder.position.clone(), caster: casters[k] };
  });

  const [buffer] = await Promise.all([collisionData, ...meshes.map((m) => m.initialized)]);
  world.add(root);
  const collider = buffer && new Collider(info.collision, buffer, objects);
  if (collider) collider.enabled = ui.collide.checked;
  current = { info, root, background, objects, collider };
  selected = objects[0] ?? null;
  syncHandle();
  // The origin frame is sized to the scene's objects (its units are COLMAP's, so the size varies).
  measure.setScene(name, 1.2 * Math.max(1e-3, ...info.objects.map((o) => Math.max(o.height, 2 * o.footprint_radius))));
  measure.showAxes(ui.axes.checked);
  syncMeasurePanel();

  ui.collide.disabled = !collider;
  ui.collide.parentElement.title = collider
    ? "Stop objects at whatever they would hit and at the edge of their surface (C)" : collisionProblem;
  ui.note.textContent = info.inpainted
    ? "The spot where an object stood was inpainted, and its shadow moves with it."
    : "The dark patch where an object stood was never photographed, so the scan has nothing there yet.";

  ui.view.innerHTML = ['<option value="-1">Free orbit</option>']
    .concat(info.cameras.map((c, i) => `<option value="${i}">Photo ${c.name}</option>`)).join("");
  goToView(info.cameras.length ? 0 : -1);
  ui.loading.classList.add("hidden");
  const names = objects.map((o) => o.info.name);
  const list = names.length > 2 ? `${names.slice(0, -1).join(", ")} or ${names.at(-1)}` : names.join(" or ");
  if (info.collision && !collider) say(collisionProblem, true);
  else say(names.length ? `Drag the ${list} to move it.` : "This scene has no movable objects.");
}

function objectsMoved() {
  // Shadows follow their objects; the background's splats are regenerated with the new offsets.
  if (!current?.objects.some((o) => o.caster)) return;
  for (const o of current.objects) {
    if (o.caster) o.caster.origin.value.copy(o.holder.position).add(o.caster.local);
  }
  current.background.updateVersion();
}

// --- Views ---------------------------------------------------------------------------------------
function objectCenter(obj) {
  return obj.holder.position.clone().add(new THREE.Vector3(0, obj.info.height / 2, 0));
}

function photoFov(cam) {
  // Show the photo's full width (on narrow phone screens that means a taller view than the photo's),
  // but not so wide an angle that a landscape window looks stretched at the edges.
  const halfTan = Math.tan(THREE.MathUtils.degToRad(cam.fov / 2));
  const fitWidth = THREE.MathUtils.radToDeg(2 * Math.atan((halfTan * cam.aspect) / camera.aspect));
  return Math.min(Math.max(cam.fov, fitWidth), MAX_FOV[shape()]);
}

function goToView(index) {
  ui.view.value = String(index);
  const focus = selected ? objectCenter(selected) : new THREE.Vector3();
  const cam = current?.info.cameras[index];
  if (cam) {
    // A training photo's viewpoint; the orbit pivot goes on its viewing ray, level with the object.
    setPose(camera, cam);
    camera.fov = photoFov(cam);
    const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    controls.target.copy(camera.position).addScaledVector(forward, camera.position.distanceTo(focus));
  } else {
    // Free orbit: keep the camera where it is, and orbit around the selected object.
    camera.fov = ORBIT_FOV[shape()];
    controls.target.copy(focus);
  }
  camera.updateProjectionMatrix();
  controls.update();
}

function stepView(delta) {
  if (!current) return;
  const n = current.info.cameras.length + 1; // photos plus free orbit (-1)
  goToView(((Number(ui.view.value) + 1 + delta + n) % n) - 1);
}

// --- Moving objects ------------------------------------------------------------------------------
function setPointer(e) {
  const r = canvas.getBoundingClientRect();
  pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
}

function objectUnderPointer(e) {
  if (!current) return null;
  setPointer(e);
  const hit = raycaster.intersectObjects(current.objects.map((o) => o.proxy), false)[0];
  return hit ? current.objects.find((o) => o.proxy === hit.object) : null;
}

function dragPlanePoint(obj) {
  // The cursor holds the object at mid-height, so it stays under the cursor while dragging.
  const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -(obj.holder.position.y + obj.info.height / 2));
  return raycaster.ray.intersectPlane(plane, new THREE.Vector3());
}

function showRing(obj, state = "ok") {
  for (const o of current?.objects ?? []) {
    o.ring.visible = o === obj;
    if (o === obj) o.ring.material.color.setHex(RING[state]);
  }
}

const BLOCKED = {
  obstacle: (name) => `The ${name} would hit something there.`,
  object: (name, b) => `The ${name} would hit the ${b.name}.`,
  edge: (name) => `That's the edge of the surface the ${name} stands on.`,
  nothing: (name) => `There's nothing for the ${name} to stand on there.`,
};

function showBlocked(obj, blocked) {
  showRing(obj, blocked ? blocked.kind : "ok");
  if (!blocked) {
    say(""); // free again: the last "would hit" no longer applies
    return;
  }
  say(BLOCKED[blocked.kind](obj.info.name, blocked));
  if (blocked.at) {
    marker.position.fromArray(blocked.at);
    marker.scale.setScalar(0.03 * obj.info.height);
    marker.visible = true;
    clearTimeout(markerTimer);
    markerTimer = setTimeout(() => { marker.visible = false; }, 900);
  }
}

/** Move an object toward (x, z) on its surface: straight there, or as far as collisions allow. */
function moveObject(obj, xw, zw) {
  const k = current.objects.indexOf(obj);
  let blocked = null;
  if (current.collider?.enabled) ({ blocked } = current.collider.move(k, xw, zw));
  else obj.holder.position.set(xw, obj.holder.position.y, zw);
  objectsMoved();
  if (obj === selected) handle.position.copy(objectCenter(obj));
  return blocked;
}

// --- The move gizmo ------------------------------------------------------------------------------
let gizmoShown = true;

function syncHandle() {
  // The gizmo sits at the selected object's center.
  const on = Boolean(selected) && gizmoShown && !measuring;
  gizmo.enabled = on;
  gizmo.getHelper().visible = on;
  if (selected) handle.position.copy(objectCenter(selected));
}

function startLift() {
  if (!selected) return;
  lifting = { obj: selected, from: selected.holder.position.clone(), blocked: null };
  showRing(selected);
}

/** Move the selected object in 3D to where the gizmo puts it, as far as collisions allow. */
function lift(obj, xw, yw, zw) {
  const k = current.objects.indexOf(obj);
  let blocked = null;
  if (current.collider?.enabled) ({ blocked } = current.collider.lift(k, xw, yw, zw));
  else obj.holder.position.set(xw, yw, zw);
  objectsMoved();
  return blocked;
}

function onLift() {
  if (!lifting) return;
  const { obj } = lifting;
  const blocked = lift(obj, handle.position.x, handle.position.y - obj.info.height / 2, handle.position.z);
  if (blocked || lifting.blocked) showBlocked(obj, blocked);
  lifting.blocked = blocked;
  handle.position.copy(objectCenter(obj));
}

/** Put the object down on the highest surface under it; if it can't land there, back where it was. */
function settle(obj, from) {
  const collider = current.collider;
  if (!collider?.enabled) return { placed: true };
  const k = current.objects.indexOf(obj);
  const { y, blocked } = collider.drop(k);
  if (y !== null) obj.holder.position.y = y;
  else obj.holder.position.copy(from);
  objectsMoved();
  return { placed: y !== null, blocked };
}

function endLift() {
  if (!lifting) return;
  const { obj, from } = lifting;
  lifting = null;
  const { placed, blocked } = settle(obj, from);
  syncHandle();
  if (!placed) {
    showBlocked(obj, blocked);
    say(blocked.kind === "nothing"
      ? `There's nothing for the ${obj.info.name} to stand on there, so it went back.`
      : `The ${obj.info.name} can't come down there: something is in the way, so it went back.`);
  } else if (obj.holder.position.distanceTo(from) > 1e-6) {
    say(current.collider?.enabled ? `Put down. Drag the ${obj.info.name} to slide it on its new surface.`
                                  : "Placed (collisions are off, so it stays where you left it).");
  }
  setTimeout(() => { if (!drag && !lifting) showRing(null); }, 900);
}

function onPointerDown(e) {
  if (measuring) {
    // Let OrbitControls have it: a drag still orbits, and a click (no movement) places a point on release.
    click = e.button === 0 ? { x: e.clientX, y: e.clientY, pointerId: e.pointerId } : null;
    return;
  }
  if (e.button !== 0 || gizmo.dragging || gizmo.axis) return;
  const obj = objectUnderPointer(e);
  const anchor = obj && dragPlanePoint(obj);
  if (!anchor) return;
  e.stopImmediatePropagation(); // don't let OrbitControls start an orbit
  canvas.setPointerCapture(e.pointerId);
  selected = obj;
  syncHandle();
  drag = { obj, anchor, from: obj.holder.position.clone(), pointerId: e.pointerId };
  controls.enabled = false;
  canvas.style.cursor = "grabbing";
  showRing(obj);
}

function onPointerMove(e) {
  if (drag && e.pointerId === drag.pointerId) {
    setPointer(e);
    const p = dragPlanePoint(drag.obj);
    if (p) {
      const blocked = moveObject(drag.obj, drag.from.x + p.x - drag.anchor.x, drag.from.z + p.z - drag.anchor.z);
      if (blocked || drag.blocked) showBlocked(drag.obj, blocked);
      drag.blocked = blocked;
    }
    return;
  }
  if (e.buttons) return; // orbiting or panning
  if (measuring) {
    canvas.style.cursor = "crosshair";
    showRing(e.shiftKey ? objectUnderPointer(e) : null); // shift-click snaps to that object's base
    return;
  }
  if (gizmo.axis) { canvas.style.cursor = ""; showRing(null); return; } // over a gizmo handle
  const obj = objectUnderPointer(e);
  canvas.style.cursor = obj ? "grab" : "";
  showRing(obj);
}

function onPointerUp(e) {
  if (click && e.pointerId === click.pointerId) {
    const still = Math.hypot(e.clientX - click.x, e.clientY - click.y) < 5;
    click = null;
    if (measuring && still) placePoint(e);
    return;
  }
  endDrag(e);
}

function endDrag(e) {
  if (!drag || e.pointerId !== drag.pointerId) return;
  const moved = drag.obj.holder.position.distanceTo(drag.from) > 1e-6;
  const blocked = drag.blocked;
  drag = null;
  controls.enabled = true;
  canvas.style.cursor = "";
  showRing(null);
  if (moved && !blocked) say("Placed. Q/E turns it, R puts everything back.");
}

function turn(sign) {
  if (!selected || !current) return;
  const k = current.objects.indexOf(selected);
  if (current.collider?.enabled) {
    const { yaw, blocked } = current.collider.turn(k, sign * TURN_STEP);
    selected.holder.rotation.y = yaw;
    if (blocked) {
      showBlocked(selected, blocked);
      setTimeout(() => { if (!drag) showRing(null); }, 900);
    }
  } else {
    selected.holder.rotation.y += sign * TURN_STEP;
  }
}

function resetObjects() {
  for (const o of current?.objects ?? []) {
    o.holder.position.copy(o.home);
    o.holder.rotation.set(0, 0, 0);
  }
  objectsMoved();
  syncHandle();
  say("Everything is back where it was.");
}

function setCollisions(on) {
  ui.collide.checked = on;
  if (!current?.collider) return;
  current.collider.enabled = on;
  say(on ? "Collisions on: objects stop at what they would hit and at the edge of their surface."
         : "Collisions off: objects move freely.");
}

// --- Measuring ---------------------------------------------------------------------------------------
/** The nearest surface along the ray: the first splat hit with at least two more within 3% of its depth
 *  behind it. A floater in front of a surface is a single hit, a surface is many. */
function surfaceHit(hits) {
  return hits.find((h, i) => hits[i + 2] && hits[i + 2].distance <= h.distance * 1.03) ?? hits[0];
}

/** What a click points at: a spot on the splats (on an object it moves with the object), the base of an
 *  object with shift held, or failing both the main support surface (y = 0). */
function pickPoint(e) {
  if (!current) return null;
  if (e.shiftKey) {
    const obj = objectUnderPointer(e);
    if (obj) return { obj, local: new THREE.Vector3(), label: `the ${obj.info.name}'s base` };
  }
  setPointer(e);
  const hit = surfaceHit(raycaster.intersectObjects([current.background, ...current.objects.map((o) => o.mesh)], false));
  if (hit) {
    const obj = current.objects.find((o) => o.mesh === hit.object) ?? null;
    return { obj, local: obj ? obj.holder.worldToLocal(hit.point.clone()) : hit.point.clone(),
             label: obj ? `the ${obj.info.name}` : "the scene" };
  }
  const p = raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), new THREE.Vector3());
  return p && { obj: null, local: p, label: "the surface" };
}

function placePoint(e) {
  const end = pickPoint(e);
  if (!end) { say("Nothing there to measure to: click on the scan.", true); return; }
  const m = measure.addPoint(end);
  syncMeasurePanel();
  if (!m) { say(`From ${end.label}: now click the second point.`); return; }
  const { total } = measure.describe(m);
  say(`Line ${measure.list.length}: ${total}.` + (measure.cmPerUnit ? "" : " Type its real length below to get centimeters."));
}

function syncMeasurePanel() {
  ui.measure.classList.toggle("on", measuring);
  ui.measurePanel.hidden = !measuring && !measure.list.length;
  ui.scaleInfo.textContent = measure.cmPerUnit
    ? `Scale set: 1 u = ${formatLength(1, measure.cmPerUnit)}, so lengths are real.`
    : "No scale yet: lengths are in scene units (u), fine for comparing.";
  $("unset-scale").disabled = !measure.cmPerUnit;
  $("set-scale").disabled = !measure.list.length;
  $("clear-measure").disabled = !measure.list.length && !measure.pending;
}

function setMeasuring(on) {
  measuring = on;
  click = null;
  if (!on) measure.cancelPending();
  canvas.style.cursor = on ? "crosshair" : "";
  showRing(null);
  syncHandle();
  syncMeasurePanel();
  say(on ? "Measuring: click two points. Shift-click an object to use the middle of its base. Esc stops."
         : measure.list.length ? "Lines on objects follow them: drag one and watch the length change." : "");
}

function setScale() {
  const cm = Number(ui.realLen.value);
  if (!measure.setRealLength(cm)) { say("Type the real length in centimeters (more than 0).", true); return; }
  ui.realLen.value = "";
  ui.realLen.blur(); // so the keyboard shortcuts work again
  syncMeasurePanel();
  say(`Scale set from line ${measure.list.length} = ${cm} cm. Every length is now in centimeters.`);
}

// --- Buttons and keys ----------------------------------------------------------------------------
$("rot-left").onclick = () => turn(1);
$("rot-right").onclick = () => turn(-1);
$("reset").onclick = resetObjects;
$("home").onclick = () => goToView(current?.info.cameras.length ? 0 : -1);
ui.view.onchange = () => goToView(Number(ui.view.value));
ui.scene.onchange = () => loadScene(ui.scene.value).catch(showError);
ui.collide.onchange = () => setCollisions(ui.collide.checked);
ui.measure.onclick = () => setMeasuring(!measuring);
ui.axes.onchange = () => measure.showAxes(ui.axes.checked);
$("set-scale").onclick = setScale;
ui.realLen.addEventListener("keydown", (e) => { if (e.key === "Enter") setScale(); });
$("unset-scale").onclick = () => { measure.unsetScale(); syncMeasurePanel(); say("Scale unset: lengths are in scene units."); };
$("clear-measure").onclick = () => { measure.clear(); syncMeasurePanel(); say(""); };

window.addEventListener("keydown", (e) => {
  const typing = e.target.tagName === "SELECT" || (e.target.tagName === "INPUT" && e.target.type !== "checkbox");
  if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
  const actions = { q: () => turn(1), e: () => turn(-1), r: resetObjects, h: () => $("home").onclick(),
                    c: () => { if (!ui.collide.disabled) setCollisions(!ui.collide.checked); },
                    g: () => { gizmoShown = !gizmoShown; syncHandle(); },
                    "[": () => stepView(-1), "]": () => stepView(1),
                    m: () => setMeasuring(!measuring),
                    a: () => { ui.axes.checked = !ui.axes.checked; measure.showAxes(ui.axes.checked); },
                    escape: () => {
                      if (measure.cancelPending()) { syncMeasurePanel(); say("Point dropped."); }
                      else if (measuring) setMeasuring(false);
                    } };
  const act = actions[e.key.toLowerCase()];
  if (act) { e.preventDefault(); act(); }
});

window.addEventListener("keyup", (e) => { if (e.key === "Shift" && measuring) showRing(null); });

function showError(err) {
  console.error(err);
  ui.loading.classList.add("hidden");
  say(`Couldn't load the scene: ${err.message}`, true);
}

// --- Start -----------------------------------------------------------------------------------------
// Optional ?scene=<name> picks the first scene; otherwise the first one in scenes/index.json.
const ready = (async () => {
  const { scenes } = await fetchJson(`${SCENES}index.json`);
  ui.scene.innerHTML = scenes.map((s) => `<option value="${s.name}">${s.title}</option>`).join("");
  const wanted = new URLSearchParams(location.search).get("scene");
  const first = scenes.find((s) => s.name === wanted) ?? scenes[0];
  ui.scene.value = first.name;
  await loadScene(first.name);
})().catch(showError);

// For automated checks: wait on viewer.ready, then read where things are on screen.
window.viewer = {
  ready,
  camera,
  controls,
  get objects() { return current?.objects ?? []; },
  get collider() { return current?.collider ?? null; },
  spark,
  get gizmoAxis() { return gizmo.axis; },
  measure,
  /** Turn measure mode on or off, as the M key does. */
  setMeasuring,
  /** Move an object toward (x, z) as a drag would; returns what stopped it, if anything. */
  move(name, xw, zw) {
    const obj = current?.objects.find((o) => o.info.name === name);
    return obj ? moveObject(obj, xw, zw) : undefined;
  },
  /** Drag an object with the gizmo so its base passes through each [x, y, z], then let go; returns where
   *  it ended up, and what stopped it on the way. */
  place(name, ...path) {
    const obj = current?.objects.find((o) => o.info.name === name);
    if (!obj) return undefined;
    selected = obj;
    syncHandle();
    startLift();
    let blocked = null;
    for (const [xw, yw, zw] of path) {
      handle.position.set(xw, yw + obj.info.height / 2, zw);
      onLift();
      blocked ??= lifting.blocked;
    }
    endLift();
    return { blocked: blocked?.kind ?? null, at: obj.holder.position.toArray(), status: ui.status.textContent };
  },
  screenPosition(name) {
    const obj = current?.objects.find((o) => o.info.name === name);
    if (!obj) return null;
    const p = objectCenter(obj).project(camera);
    const r = canvas.getBoundingClientRect();
    return { x: r.left + ((p.x + 1) / 2) * r.width, y: r.top + ((1 - p.y) / 2) * r.height };
  },
};
