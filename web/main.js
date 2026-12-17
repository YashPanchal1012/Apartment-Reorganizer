// Apartment Reorganizer web viewer: load a prebuilt scene (from tools/export_scene.py) and let the
// visitor slide and turn its objects on their support surface. Everything renders in the browser.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const SCENES = "scenes/";
const TURN_STEP = THREE.MathUtils.degToRad(15);
const ORBIT_FOV = { wide: 50, tall: 70 }; // vertical field of view, landscape vs portrait windows
const MAX_FOV = { wide: 60, tall: 80 };

const $ = (id) => document.getElementById(id);
const ui = {
  stage: $("stage"), scene: $("scene"), view: $("view"), status: $("status"),
  loading: $("loading"), loadingText: $("loading-text"), loadingBar: $("loading-bar"),
};

// --- Renderer, camera, controls ------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x16181c);
ui.stage.appendChild(renderer.domElement);
const canvas = renderer.domElement;

const world = new THREE.Scene();
world.add(new SparkRenderer({ renderer }));
const camera = new THREE.PerspectiveCamera(ORBIT_FOV.wide, 1, 0.01, 500);
const shape = () => (camera.aspect < 1 ? "tall" : "wide");

// Object dragging. Registered before OrbitControls so a press on an object never reaches it.
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let drag = null;
canvas.addEventListener("pointerdown", onPointerDown);
canvas.addEventListener("pointermove", onPointerMove);
canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.maxPolarAngle = THREE.MathUtils.degToRad(88); // stay above the floor
controls.addEventListener("start", () => { ui.view.value = "-1"; }); // orbiting leaves the photo view

function resize() {
  const { clientWidth: w, clientHeight: h } = ui.stage;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(ui.stage);
resize();

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(world, camera);
});

// --- Scene loading -------------------------------------------------------------------------------
let current = null; // { info, root, objects: [{ info, holder, proxy, ring, home }] }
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
    current = null;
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

  const background = new SplatMesh({ url: base + info.background.file, onProgress: onProgress("bg") });
  setPose(background, info.background);
  root.add(background);
  const meshes = [background];

  const objects = info.objects.map((o) => {
    // holder: the object's frame in the scene (pivot on the support surface, y up). It is what moves.
    const holder = new THREE.Group();
    holder.position.fromArray(o.pivot);
    const mesh = new SplatMesh({ url: base + o.file, onProgress: onProgress(o.name) });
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
    return { info: o, holder, proxy, ring, home: holder.position.clone() };
  });

  await Promise.all(meshes.map((m) => m.initialized));
  world.add(root);
  current = { info, root, objects };
  selected = objects[0] ?? null;

  ui.view.innerHTML = ['<option value="-1">Free orbit</option>']
    .concat(info.cameras.map((c, i) => `<option value="${i}">Photo ${c.name}</option>`)).join("");
  goToView(info.cameras.length ? 0 : -1);
  ui.loading.classList.add("hidden");
  const names = objects.map((o) => o.info.name);
  say(names.length ? `Drag the ${names.join(" or ")} to move it.` : "This scene has no movable objects.");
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
  const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -(obj.home.y + obj.info.height / 2));
  return raycaster.ray.intersectPlane(plane, new THREE.Vector3());
}

function showRing(obj) {
  for (const o of current?.objects ?? []) o.ring.visible = o === obj;
}

function onPointerDown(e) {
  if (e.button !== 0) return;
  const obj = objectUnderPointer(e);
  const anchor = obj && dragPlanePoint(obj);
  if (!anchor) return;
  e.stopImmediatePropagation(); // don't let OrbitControls start an orbit
  canvas.setPointerCapture(e.pointerId);
  selected = obj;
  drag = { obj, anchor, from: obj.holder.position.clone(), pointerId: e.pointerId };
  controls.enabled = false;
  canvas.style.cursor = "grabbing";
  showRing(obj);
}

function onPointerMove(e) {
  if (drag && e.pointerId === drag.pointerId) {
    setPointer(e);
    const p = dragPlanePoint(drag.obj);
    if (p) drag.obj.holder.position.set(drag.from.x + p.x - drag.anchor.x, drag.from.y,
                                        drag.from.z + p.z - drag.anchor.z);
    return;
  }
  if (e.buttons) return; // orbiting or panning
  const obj = objectUnderPointer(e);
  canvas.style.cursor = obj ? "grab" : "";
  showRing(obj);
}

function endDrag(e) {
  if (!drag || e.pointerId !== drag.pointerId) return;
  const moved = drag.obj.holder.position.distanceTo(drag.from) > 1e-6;
  drag = null;
  controls.enabled = true;
  canvas.style.cursor = "";
  showRing(null);
  if (moved) say("Placed. Q/E turns it, R puts everything back.");
}

function turn(sign) {
  if (!selected) return;
  selected.holder.rotation.y += sign * TURN_STEP;
}

function resetObjects() {
  for (const o of current?.objects ?? []) {
    o.holder.position.copy(o.home);
    o.holder.rotation.set(0, 0, 0);
  }
  say("Everything is back where it was.");
}

// --- Buttons and keys ----------------------------------------------------------------------------
$("rot-left").onclick = () => turn(1);
$("rot-right").onclick = () => turn(-1);
$("reset").onclick = resetObjects;
$("home").onclick = () => goToView(current?.info.cameras.length ? 0 : -1);
ui.view.onchange = () => goToView(Number(ui.view.value));
ui.scene.onchange = () => loadScene(ui.scene.value).catch(showError);

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
  const actions = { q: () => turn(1), e: () => turn(-1), r: resetObjects, h: () => $("home").onclick(),
                    "[": () => stepView(-1), "]": () => stepView(1) };
  const act = actions[e.key.toLowerCase()];
  if (act) { e.preventDefault(); act(); }
});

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
  get objects() { return current?.objects ?? []; },
  screenPosition(name) {
    const obj = current?.objects.find((o) => o.info.name === name);
    if (!obj) return null;
    const p = objectCenter(obj).project(camera);
    const r = canvas.getBoundingClientRect();
    return { x: r.left + ((p.x + 1) / 2) * r.width, y: r.top + ((1 - p.y) / 2) * r.height };
  },
};
