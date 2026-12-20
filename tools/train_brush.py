"""Train a scene's splat with Brush (https://github.com/ArthurBrussee/brush) instead of gsplat.

Takes the COLMAP model that tools/run_colmap.py saved in outputs/<scene>/sparse/0 and the frames it
was built from (or a resized copy of them with the same aspect ratio: the intrinsics are scaled to
match), and writes outputs/<scene>/brush/:
  data/       a COLMAP dataset Brush reads: the frames undistorted to a pinhole camera (the notebooks
              do the same for gsplat) and shrunk to --size, with cameras, poses and sparse points
              as text files
  splats/     Brush's exports, export_<step>.ply every --export-every steps and at the end, and with
              --save-eval its renders of the held-out frames in eval_<step>/
  brush.log   Brush's output

--resume-from trains an exported splat further, like resuming from a checkpoint: the .ply goes into
data/ as init.ply, which Brush loads in place of the sparse points, and Brush starts counting at
--start-iter (read from the export_<step>.ply name by default), so the learning-rate schedules pick
up where they were. The new exports join the earlier ones in splats/. A .ply holds only the
Gaussians, not Adam's moments, so the first few hundred steps lose a little before it settles.

The splats stay in the COLMAP model's coordinates, so they line up with everything else built on
that model.

Usage (from the repo root):
  python tools/train_brush.py ethan_table_new_fullres --images Images/Ethan_Table_New_fullres
  python tools/train_brush.py ethan_table_new_fullres --images Images/Ethan_Table_New_fullres --steps 15000 --size 1280
  # COLMAP on full-res photos, Brush on a downsampled copy:
  python tools/train_brush.py ethan_table_fullres --images Images/Ethan_Table_downsampled --steps 10000 --size 1600
  # ...then train that splat on to 15000 steps:
  python tools/train_brush.py ethan_table_fullres --images Images/Ethan_Table_downsampled --steps 15000 --size 1600 \
      --resume-from outputs/ethan_table_fullres/brush/splats/export_10000.ply
"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parent.parent
BRUSH = REPO / "tools" / "bin" / "brush" / "brush_app.exe"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder under outputs/ that holds sparse/0, e.g. ethan_table_new_fullres")
    p.add_argument("--images", type=Path, required=True, help="folder with the frames COLMAP used, or resized copies of them")
    p.add_argument("--steps", type=int, default=30000, help="training steps (default 30000)")
    p.add_argument("--size", type=int, default=1280,
                   help="shrink the frames so the longer side is at most this many pixels before training "
                        "(default 1280, so 1080p video trains at 1280x720). Lower it if the GPU runs out of memory")
    p.add_argument("--eval-split-every", type=int, default=8,
                   help="hold out every nth frame to measure quality, as the notebooks do (default 8; 0: none)")
    p.add_argument("--export-every", type=int, default=5000, help="save a .ply every this many steps")
    p.add_argument("--save-eval", action="store_true",
                   help="save Brush's renders of the held-out frames at every export")
    p.add_argument("--resume-from", type=Path,
                   help="an exported .ply to keep training, trained on this scene's COLMAP model; "
                        "--steps is then the new total, not the number of extra steps")
    p.add_argument("--start-iter", type=int,
                   help="step the --resume-from splat was saved at (default: the number in its file name)")
    p.add_argument("--seed", type=int, default=42, help="Brush's random seed (default 42)")
    p.add_argument("--brush", type=Path, default=BRUSH, help=f"Brush executable (default {BRUSH})")
    return p.parse_args()


def write_dataset(rec, images, data, size):
    """Undistorted, shrunk frames plus a PINHOLE COLMAP text model, in the layout Brush loads."""
    if data.exists():
        shutil.rmtree(data)
    (data / "images").mkdir(parents=True)
    (data / "sparse" / "0").mkdir(parents=True)
    cameras, lines = {}, []
    for image in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
        camera = rec.cameras[image.camera_id]
        if camera.model.name != "SIMPLE_RADIAL":
            sys.exit(f"Expected a SIMPLE_RADIAL camera as the notebooks use, got {camera.model.name}.")
        f, cx, cy, k1 = camera.params
        photo = cv2.imread(str(images / image.name))
        if photo is None:
            sys.exit(f"Can't read {images / image.name}.")
        ph, pw = photo.shape[:2]
        if abs(pw * camera.height - ph * camera.width) > max(camera.width, camera.height):
            sys.exit(f"{image.name} is {pw}x{ph}, not the {camera.width}x{camera.height} COLMAP saw or a resize of it.")
        # The photo may be a resized copy of the one COLMAP saw: scale K to it. k1 acts on normalized
        # coordinates, so it does not change with the image size.
        a, b = pw / camera.width, ph / camera.height
        K = np.array([[f * a, 0, cx * a], [0, f * b, cy * b], [0, 0, 1]])
        flat = cv2.undistort(photo, K, np.array([k1, 0, 0, 0]))  # same K, no distortion
        s = min(1.0, size / max(pw, ph))
        w, h = round(pw * s), round(ph * s)
        if s < 1:
            flat = cv2.resize(flat, (w, h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(data / "images" / image.name), flat, [cv2.IMWRITE_JPEG_QUALITY, 95])
        # Pixel coordinates scale with the image (COLMAP puts pixel centres at +0.5).
        sx, sy = w / camera.width, h / camera.height
        cameras[image.camera_id] = (f"{image.camera_id} PINHOLE {w} {h} "
                                    f"{f * sx:.10f} {f * sy:.10f} {cx * sx:.10f} {cy * sy:.10f}")
        T = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        M = np.asarray(T.matrix())
        qx, qy, qz, qw = Rotation.from_matrix(M[:, :3]).as_quat()  # SciPy order: x, y, z, w
        tx, ty, tz = M[:, 3]
        lines.append(f"{image.image_id} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f} "
                     f"{tx:.12f} {ty:.12f} {tz:.12f} {image.camera_id} {image.name}\n\n")  # no 2D points
    (data / "sparse" / "0" / "cameras.txt").write_text("\n".join(cameras.values()) + "\n")
    (data / "sparse" / "0" / "images.txt").write_text("".join(lines))
    with open(data / "sparse" / "0" / "points3D.txt", "w") as fh:
        for pid, point in rec.points3D.items():
            x, y, z = point.xyz
            r, g, b = (int(c) for c in point.color)
            fh.write(f"{pid} {x} {y} {z} {r} {g} {b} {point.error}\n")
    return len(lines), (w, h)


def main():
    args = parse_args()
    out = REPO / "outputs" / args.scene / "brush"
    model = REPO / "outputs" / args.scene / "sparse" / "0"
    if not (model / "images.bin").exists() and not (model / "images.txt").exists():
        sys.exit(f"No COLMAP model in {model}: run tools/run_colmap.py on the scene's frames first.")
    if not args.brush.exists():
        sys.exit(f"Brush not found at {args.brush}. Download brush-app-x86_64-pc-windows-msvc.zip from "
                 "https://github.com/ArthurBrussee/brush/releases and unzip it there.")

    start = 0
    if args.resume_from:
        resume = (REPO / args.resume_from).resolve()
        if not resume.exists():
            sys.exit(f"No splat at {resume}.")
        start = args.start_iter
        if start is None:
            found = re.search(r"(\d+)$", resume.stem)
            if not found:
                sys.exit(f"Can't tell which step {resume.name} was saved at: pass --start-iter.")
            start = int(found.group(1))
        if start >= args.steps:
            sys.exit(f"{resume.name} is already at step {start:,}: --steps must be more than that.")
        # Read it now: rebuilding data/ below must not lose it, and it may be the only copy.
        resume_bytes = resume.read_bytes()

    rec = pycolmap.Reconstruction(str(model))
    n, (w, h) = write_dataset(rec, (REPO / args.images).resolve(), out / "data", args.size)
    print(f"Dataset: {n} undistorted {w}x{h} frames, {rec.num_points3D():,} sparse points in {out / 'data'}")

    splats = out / "splats"
    if start:
        (out / "data" / "init.ply").write_bytes(resume_bytes)
        print(f"Resuming from {resume.name} at step {start:,} to step {args.steps:,}")
        splats.mkdir(parents=True, exist_ok=True)  # keep the earlier exports
    else:
        shutil.rmtree(splats, ignore_errors=True)
        splats.mkdir(parents=True)
    cmd = [str(args.brush), str(out / "data"), "--total-steps", str(args.steps),
           "--max-resolution", str(max(w, h)), "--seed", str(args.seed), "--export-every", str(args.export_every),
           "--export-path", str(splats), "--eval-every", str(args.export_every)]
    if args.eval_split_every:
        cmd += ["--eval-split-every", str(args.eval_split_every)]
        if args.save_eval:
            cmd += ["--eval-save-to-disk"]
    if start:
        cmd += ["--start-iter", str(start)]
    print("$", " ".join(cmd), flush=True)
    started = time.perf_counter()
    with open(out / "brush.log", "a" if start else "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1,
                                cwd=splats)  # Brush keeps a target/ cache in its working folder
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
    if proc.wait() != 0:
        sys.exit(f"Brush failed with exit code {proc.returncode}; see {out / 'brush.log'}.")
    print(f"Brush finished in {(time.perf_counter() - started) / 60:.1f} min. Splats in {splats}:")
    for ply in sorted(splats.glob("*.ply")):
        print(f"  {ply.name}  {ply.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
