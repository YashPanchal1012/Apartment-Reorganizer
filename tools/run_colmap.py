"""Run COLMAP on a folder of frames as the notebook's "Run COLMAP" cell does, without the notebook.

Same settings as the notebook: one SIMPLE_RADIAL camera shared by every frame, its focal length
started from the phone's 26 mm equivalent, SIFT features, exhaustive matching, and incremental
mapping with random seed 5561. When COLMAP returns several models the one with the most registered
frames is kept. Two differences: --max-image-size sets the size features are extracted at (the
notebook uses 1000; pass the frames' longer side for full resolution), and feature extraction and
matching use --threads threads (the notebook uses 4; the result does not depend on it).

Writes outputs/<scene>/colmap_<random>/ with COLMAP's database and every model, and the kept model
to outputs/<scene>/sparse/0 with colmap_settings.json, which train_brush.py then reads.

Usage (from the repo root):
  python tools/run_colmap.py yash_livingroom_new_fullres --images Images/Yash_LivingRoom_New_fullres \
      --max-image-size 3840
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import pycolmap

REPO = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder under outputs/ to create, e.g. yash_livingroom_new_fullres")
    p.add_argument("--images", type=Path, required=True, help="folder of frames")
    p.add_argument("--max-image-size", type=int, default=1000,
                   help="longest side features are extracted at (default 1000, as in the notebook)")
    p.add_argument("--focal-mm", type=float, default=26.0, help="35 mm equivalent focal length (default 26)")
    p.add_argument("--threads", type=int, default=os.cpu_count(),
                   help="threads for feature extraction and matching (default: all cores)")
    p.add_argument("--force", action="store_true", help="replace an existing outputs/<scene>/sparse/0")
    return p.parse_args()


def main():
    args = parse_args()
    images = (REPO / args.images).resolve()
    scene_out = REPO / "outputs" / args.scene
    model_dir = scene_out / "sparse" / "0"
    if (model_dir / "images.bin").exists() and not args.force:
        sys.exit(f"{model_dir} already has a model; everything trained on it depends on it. Pass --force to replace it.")

    names = sorted(f for f in os.listdir(images) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    first = cv2.imread(str(images / names[0]))
    h, w = first.shape[:2]
    f_initial = args.focal_mm / 36.0 * max(w, h)
    print(f"{len(names)} frames of {w}x{h}; starting focal length {f_initial:.1f} px; "
          f"features at up to {args.max_image_size} px")

    scene_out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="colmap_", dir=scene_out)).resolve()
    database = run / "database.db"
    sparse = run / "sparse"
    sparse.mkdir()
    reader = pycolmap.ImageReaderOptions(camera_params=f"{f_initial},{w / 2},{h / 2},0")
    extraction = pycolmap.FeatureExtractionOptions(
        num_threads=args.threads, use_gpu=False, max_image_size=args.max_image_size)
    matching = pycolmap.FeatureMatchingOptions(num_threads=args.threads, use_gpu=False)
    mapping = pycolmap.IncrementalPipelineOptions(num_threads=4, random_seed=5561, min_model_size=3)

    minutes = {}
    t = time.perf_counter()
    pycolmap.extract_features(str(database), str(images), camera_mode=pycolmap.CameraMode.SINGLE,
                              camera_model="SIMPLE_RADIAL", reader_options=reader,
                              extraction_options=extraction, device=pycolmap.Device.cpu)
    minutes["features"] = (time.perf_counter() - t) / 60
    print(f"Features: {minutes['features']:.1f} min", flush=True)
    t = time.perf_counter()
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
    settings = {"max_image_size": args.max_image_size, "images": registered, "f_initial": round(f_initial, 3),
                "minutes": minutes, "colmap_run": run.name,
                "models": {str(k): m.num_reg_images() for k, m in models.items()}}
    (model_dir / "colmap_settings.json").write_text(json.dumps(settings))
    missing = sorted(set(names) - set(registered))
    print(f"Kept the model with {len(registered)} of {len(names)} frames in {model_dir}")
    if missing:
        print(f"Not registered ({len(missing)}): {', '.join(missing)}")


if __name__ == "__main__":
    main()
