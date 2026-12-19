"""Render Brush splats (tools/train_brush.py) to a video along the capture's own camera path.

The camera follows the frames COLMAP registered, in file-name order (video order for extracted
frames), smoothed so the hand-held shake is gone, and played at a fixed length. Each splat gets its
own video; with more than one, side_by_side.mp4 shows them in sync next to each other, labelled, for
before/after comparisons such as a splat and its culled copy (tools/cull_splat.py).

Renders use gsplat at the size Brush trained on (outputs/<scene>/brush/data) and are written as
H.264, so they play in browsers and slides. Needs a CUDA GPU and `pip install imageio-ffmpeg`.

Writes outputs/<scene>/brush/videos/<label>.mp4 (and side_by_side.mp4).

Usage (from the repo root):
  python tools/render_video.py ethan_table_new_fullres            # the last export
  python tools/render_video.py ethan_table_new_fullres \
      --ply original=export_15000.ply --ply culled=export_15000_culled.ply --end frame_0091.jpg

--start and --end keep the path to a stretch of the capture, by image name: use them to leave out
parts where the camera wandered off the scene, since the path would fly straight across the gap.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from gsplat import rasterization
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from cull_splat import read_ply, to_tensors

REPO = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", help="folder under outputs/ with brush/data and brush/splats")
    p.add_argument("--ply", action="append", default=[],
                   help="splat in brush/splats to render, as FILE or LABEL=FILE; repeat for several "
                        "(default: the last export). The label names the video and its side-by-side panel")
    p.add_argument("--start", help="first image of the path, by name (default: the first registered)")
    p.add_argument("--end", help="last image of the path, by name (default: the last registered)")
    p.add_argument("--seconds", type=float, default=20, help="video length (default 20)")
    p.add_argument("--fps", type=int, default=30, help="frames per second (default 30)")
    p.add_argument("--smooth", type=float, default=2.5,
                   help="how much to smooth the path, in captured frames (default 2.5; 0: none)")
    p.add_argument("--quality", type=int, default=8, help="H.264 quality, 0 to 10 (default 8)")
    p.add_argument("--out", type=Path, help="output folder (default outputs/<scene>/brush/videos)")
    return p.parse_args()


def camera_path(rec, start, end, n, smooth):
    """n view matrices along the smoothed path through the registered images from start to end."""
    keys = []
    for im in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
        if (start and im.name < start) or (end and im.name > end):
            continue
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = np.asarray(T.matrix())
        R = M[:, :3].T  # camera to world
        keys.append((im.name, -R @ M[:, 3], R))
    if len(keys) < 2:
        sys.exit(f"Only {len(keys)} registered images between --start and --end: need at least 2.")
    centers = np.array([k[1] for k in keys])
    quats = Rotation.from_matrix(np.array([k[2] for k in keys])).as_quat()
    for i in range(1, len(quats)):  # keep neighbours on the same hemisphere so averaging them works
        if quats[i] @ quats[i - 1] < 0:
            quats[i] = -quats[i]
    if smooth > 0:
        centers = gaussian_filter1d(centers, smooth, axis=0, mode="nearest")
        quats = gaussian_filter1d(quats, smooth, axis=0, mode="nearest")
    rots = Rotation.from_quat(quats / np.linalg.norm(quats, axis=1, keepdims=True))

    k = np.arange(len(keys), dtype=float)
    t = np.linspace(0, len(keys) - 1, n)
    pos = CubicSpline(k, centers)(t)
    R = Slerp(k, rots)(t).as_matrix()
    V = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    V[:, :3, :3] = R.transpose(0, 2, 1)
    V[:, :3, 3] = -np.einsum("nij,nj->ni", R.transpose(0, 2, 1), pos)
    return torch.tensor(V, device="cuda"), keys[0][0], keys[-1][0], len(keys)


def render(ply, viewmats, K, W, H):
    _, names, data = read_ply(ply)
    s = to_tensors(names, data)
    frames = []
    with torch.no_grad():
        for V in viewmats:
            img, _, _ = rasterization(s["means"], s["quats"], s["scales"], s["opacities"], s["sh"],
                                      V[None], K[None], W, H, sh_degree=s["degree"])
            frames.append((img[0].clamp(0, 1) * 255).byte().cpu().numpy())
    print(f"Rendered {ply.name}: {len(data):,} Gaussians", flush=True)
    return frames


def write(path, frames, size, fps, quality):
    """frames: any iterable of HxWx3 uint8 RGB images, size: (W, H)."""
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264", quality=quality,
                                         pix_fmt_out="yuv420p", macro_block_size=8)
    writer.send(None)
    for f in frames:
        writer.send(np.ascontiguousarray(f))
    writer.close()
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def labelled(frame, text):
    frame = frame.copy()
    for color, width in [((0, 0, 0), 5), ((255, 255, 255), 2)]:
        cv2.putText(frame, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, width, cv2.LINE_AA)
    return frame


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("Rendering uses gsplat, which needs a CUDA GPU.")
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        sys.exit("Writing H.264 needs imageio-ffmpeg: pip install imageio-ffmpeg")
    brush = REPO / "outputs" / args.scene / "brush"
    data, splats = brush / "data", brush / "splats"
    if not (data / "sparse" / "0").exists():
        sys.exit(f"No Brush dataset in {data}: run tools/train_brush.py first.")

    if not args.ply:
        plys = sorted(p.name for p in splats.glob("export_*.ply") if not p.stem.endswith("_culled"))
        if not plys:
            sys.exit(f"No splats in {splats}: run tools/train_brush.py first.")
        args.ply = [plys[-1]]
    jobs = []
    for spec in args.ply:
        label, _, name = spec.rpartition("=")
        ply = splats / name
        if not ply.exists():
            sys.exit(f"No splat at {ply}.")
        jobs.append((label or ply.stem, ply))

    rec = pycolmap.Reconstruction(str(data / "sparse" / "0"))
    if len(rec.cameras) != 1:
        sys.exit(f"Expected one shared camera, as train_brush.py writes, got {len(rec.cameras)}.")
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = cam.params
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda")
    n = round(args.seconds * args.fps)
    viewmats, first, last, count = camera_path(rec, args.start, args.end, n, args.smooth)
    print(f"Path through {count} images, {first} to {last}: {n} frames at {cam.width}x{cam.height}", flush=True)

    out = args.out or brush / "videos"
    out.mkdir(parents=True, exist_ok=True)
    rendered = []
    for label, ply in jobs:
        frames = render(ply, viewmats, K, cam.width, cam.height)
        write(out / f"{label}.mp4", frames, (cam.width, cam.height), args.fps, args.quality)
        rendered.append((label, frames))
    if len(rendered) > 1:  # built row by row, so it never holds a second copy of every frame
        combo = (np.hstack([labelled(f, label) for (label, _), f in zip(rendered, row)])
                 for row in zip(*(frames for _, frames in rendered)))
        write(out / "side_by_side.mp4", combo, (cam.width * len(rendered), cam.height), args.fps, args.quality)


if __name__ == "__main__":
    main()
