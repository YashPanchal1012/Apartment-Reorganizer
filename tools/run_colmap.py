"""Run COLMAP on a folder of frames as the notebook's "Run COLMAP" cell does, without the notebook.

Same settings as the notebook: one SIMPLE_RADIAL camera shared by every frame, its focal length
started from the phone's 26 mm equivalent (a folder that mixes image sizes, such as video frames and
photos, gets one such camera per size), SIFT features, exhaustive matching, and incremental
mapping with random seed 5561. When COLMAP returns several models the one with the most registered
frames is kept. Two differences: --max-image-size sets the size features are extracted at (the
notebook uses 1000; pass the frames' longer side for full resolution), and matching uses --threads
threads (the notebook uses 4; the result does not depend on it). Feature extraction keeps the
notebook's 4 threads, set with --extraction-threads.

Writes outputs/<scene>/colmap_<random>/ with COLMAP's database and every model, and the kept model
to outputs/<scene>/sparse/0 with colmap_settings.json, which train_brush.py then reads.

Usage (from the repo root):
  python tools/run_colmap.py yash_livingroom_new_fullres --images Images/Yash_LivingRoom_New_fullres \
      --max-image-size 3840
"""
import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pycolmap
from PIL import Image

REPO = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder under outputs/ to create, e.g. yash_livingroom_new_fullres")
    p.add_argument("--images", type=Path, required=True, help="folder of frames")
    p.add_argument("--max-image-size", type=int, default=1000,
                   help="longest side features are extracted at (default 1000, as in the notebook)")
    p.add_argument("--focal-mm", type=float, default=26.0, help="35 mm equivalent focal length (default 26)")
    p.add_argument("--threads", type=int, default=os.cpu_count(),
                   help="threads for feature matching (default: all cores)")
    p.add_argument("--extraction-threads", type=int, default=4,
                   help="threads for feature extraction (default 4, as in the notebook; each thread holds a "
                        "whole image, and 16 threads on 24-megapixel photos ran out of memory)")
    p.add_argument("--force", action="store_true", help="replace an existing outputs/<scene>/sparse/0")
    p.add_argument("--resume", metavar="RUN",
                   help="a colmap_<random> folder of this scene whose database already has every image's features: "
                        "skip extraction and go on from matching (pairs it already matched are kept)")
    p.add_argument("--colmap-exe", type=Path,
                   help="match on the GPU with this COLMAP executable built with CUDA, such as "
                        "tools/bin/colmap/bin/colmap.exe (pip's pycolmap matches on the CPU only); same matching "
                        "settings, which are COLMAP's defaults in both")
    return p.parse_args()


def main():
    args = parse_args()
    images = (REPO / args.images).resolve()
    scene_out = REPO / "outputs" / args.scene
    model_dir = scene_out / "sparse" / "0"
    if (model_dir / "images.bin").exists() and not args.force:
        sys.exit(f"{model_dir} already has a model; everything trained on it depends on it. Pass --force to replace it.")

    names = sorted(f for f in os.listdir(images) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    # One camera per image size, so video frames and photos in the same folder each get their own.
    groups = {}
    for name in names:
        with Image.open(images / name) as im:  # reads the header only
            groups.setdefault(im.size, []).append(name)
    f_initial = {f"{w}x{h}": args.focal_mm / 36.0 * max(w, h) for w, h in groups}
    for (w, h), group in groups.items():
        print(f"{len(group)} frames of {w}x{h}; starting focal length {f_initial[f'{w}x{h}']:.1f} px")
    print(f"Features at up to {args.max_image_size} px")

    scene_out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        run = (scene_out / args.resume).resolve()
    else:
        run = Path(tempfile.mkdtemp(prefix="colmap_", dir=scene_out)).resolve()
    database = run / "database.db"
    sparse = run / "sparse"
    sparse.mkdir(exist_ok=True)
    extraction = pycolmap.FeatureExtractionOptions(
        num_threads=args.extraction_threads, use_gpu=False, max_image_size=args.max_image_size)
    matching = pycolmap.FeatureMatchingOptions(num_threads=args.threads, use_gpu=False)
    mapping = pycolmap.IncrementalPipelineOptions(num_threads=4, random_seed=5561, min_model_size=3)

    minutes = {}
    if args.resume:
        with sqlite3.connect(database) as db:
            have = {n for n, rows in db.execute("SELECT name, rows FROM images JOIN keypoints USING (image_id)") if rows > 0}
        if set(names) - have:
            sys.exit(f"{database} has no features for {len(set(names) - have)} of the images; run without --resume.")
        print(f"Reusing the features of {len(have)} images in {database}")
    else:
        t = time.perf_counter()
        for (w, h), group in groups.items():
            reader = pycolmap.ImageReaderOptions(camera_params=f"{f_initial[f'{w}x{h}']},{w / 2},{h / 2},0")
            pycolmap.extract_features(str(database), str(images), image_names=group,
                                      camera_mode=pycolmap.CameraMode.SINGLE, camera_model="SIMPLE_RADIAL",
                                      reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cpu)
        minutes["features"] = (time.perf_counter() - t) / 60
        print(f"Features: {minutes['features']:.1f} min", flush=True)
    t = time.perf_counter()
    if args.colmap_exe:
        exe = (REPO / args.colmap_exe).resolve()
        subprocess.run([str(exe), "exhaustive_matcher", "--database_path", str(database),
                        "--FeatureMatching.use_gpu", "1"], check=True)
    else:
        pycolmap.match_exhaustive(str(database), matching_options=matching, device=pycolmap.Device.cpu)
    minutes["matching"] = (time.perf_counter() - t) / 60
    print(f"Matching: {minutes['matching']:.1f} min", flush=True)
    t = time.perf_counter()
    models = pycolmap.incremental_mapping(str(database), str(images), str(sparse), options=mapping)
    minutes["mapping"] = (time.perf_counter() - t) / 60
    print(f"Mapping: {minutes['mapping']:.1f} min", flush=True)
    if not models:
        sys.exit("COLMAP did not reconstruct a model. Check the frames' overlap.")

    for model_id, model in models.items():
        print(f"Model {model_id}: {model.num_reg_images()} of {len(names)} frames, {model.num_points3D():,} points")
    rec = max(models.values(), key=lambda m: (m.num_reg_images(), m.num_points3D()))
    model_dir.mkdir(parents=True, exist_ok=True)
    rec.write(str(model_dir))
    registered = sorted(im.name for im in rec.images.values() if im.has_pose)
    if len(f_initial) == 1:
        f_initial = next(iter(f_initial.values()))
    settings = {"max_image_size": args.max_image_size, "images": registered,
                "f_initial": round(f_initial, 3) if isinstance(f_initial, float) else {k: round(v, 3) for k, v in f_initial.items()},
                "minutes": minutes, "colmap_run": run.name, "matching": "GPU" if args.colmap_exe else "CPU",
                "models": {str(k): m.num_reg_images() for k, m in models.items()}}
    (model_dir / "colmap_settings.json").write_text(json.dumps(settings))
    missing = sorted(set(names) - set(registered))
    print(f"Kept the model with {len(registered)} of {len(names)} frames in {model_dir}")
    if missing:
        print(f"Not registered ({len(missing)}): {', '.join(missing)}")


if __name__ == "__main__":
    main()
