"""Pick the sharpest frames from a video for COLMAP, plus a downsampled copy for Brush.

Splits the video into --count equal runs of frames and keeps the sharpest frame of each run, so
the frames are spread evenly over the video but motion blur stays out of COLMAP. Sharpness is the
variance of the Laplacian on a half-size grayscale copy of the frame.

Writes:
  <out>/frame_0000.jpg ...           full-resolution frames, upright (the phone's rotation applied)
  <out>_frames.json                  which video frame each image came from, its time and sharpness
  --downsampled <dir>/frame_0000.jpg the same frames shrunk so the longer side is --size pixels

Usage (from the repo root):
  python tools/extract_frames.py Images/Yash_LivingRoom_New/IMG_6764.MOV Images/Yash_LivingRoom_New_fullres \
      --downsampled Images/Yash_LivingRoom_New_downsampled --size 1600
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path, help="folder for the full-resolution frames")
    p.add_argument("--count", type=int, default=180, help="frames to keep (default 180)")
    p.add_argument("--downsampled", type=Path, help="folder for a shrunk copy of the frames")
    p.add_argument("--size", type=int, default=1600, help="longer side of the shrunk copy (default 1600)")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95)")
    return p.parse_args()


def video_info(video):
    """Upright frame size and frame rate, from ffmpeg's description of the first video stream: the
    stored size, swapped if the phone recorded a quarter-turn rotation (ffmpeg applies it on decode)."""
    probe = subprocess.run([FFMPEG, "-hide_banner", "-i", str(video)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace").stderr
    stream = re.search(r"Stream #\S+.*?Video: .*?(\d{2,5})x(\d{2,5}).*?([\d.]+) fps", probe)
    if not stream:
        sys.exit(f"No video stream found in {video}.")
    w, h, fps = int(stream.group(1)), int(stream.group(2)), float(stream.group(3))
    rotation = re.search(r"rotation of (-?[\d.]+) degrees", probe[stream.start():])
    if rotation and round(abs(float(rotation.group(1)))) % 180 == 90:
        w, h = h, w
    cap = cv2.VideoCapture(str(video))  # exact rate; ffmpeg's line is rounded
    fps = cap.get(cv2.CAP_PROP_FPS) or fps
    cap.release()
    return w, h, fps


def frames(video, w, h):
    """Yield every decoded frame as BGR at w x h. ffmpeg applies the rotation; passthrough keeps
    the frames as they are in the file, so frame numbers match between passes."""
    cmd = [FFMPEG, "-v", "error", "-i", str(video), "-map", "0:v:0", "-fps_mode", "passthrough",
           "-vf", f"scale={w}:{h}:in_color_matrix=bt709:in_range=tv:flags=area",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3)
    size = w * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    if proc.wait() != 0:
        sys.exit("ffmpeg failed to decode the video.")


def main():
    args = parse_args()
    w, h, fps = video_info(args.video)
    print(f"{args.video.name}: {w}x{h} upright, {fps:.3f} fps")

    # Pass 1: sharpness of every frame, at half size.
    sharpness = []
    for frame in frames(args.video, w // 2, h // 2):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        if len(sharpness) % 500 == 0:
            print(f"  scored {len(sharpness)} frames", flush=True)
    n = len(sharpness)
    bounds = np.linspace(0, n, args.count + 1).astype(int)
    picks = [int(a + np.argmax(sharpness[a:b])) for a, b in zip(bounds[:-1], bounds[1:])]
    print(f"{n} frames decoded; keeping {len(picks)}, one per run of about {n / args.count:.1f}")

    # Pass 2: write the picked frames at full resolution.
    args.out.mkdir(parents=True, exist_ok=True)
    if args.downsampled:
        args.downsampled.mkdir(parents=True, exist_ok=True)
        s = args.size / max(w, h)
        small = (round(w * s), round(h * s))
    names = {v: f"frame_{i:04d}.jpg" for i, v in enumerate(picks)}
    jpeg = [cv2.IMWRITE_JPEG_QUALITY, args.quality]
    for v, frame in enumerate(frames(args.video, w, h)):
        if v in names:
            cv2.imwrite(str(args.out / names[v]), frame, jpeg)
            if args.downsampled:
                cv2.imwrite(str(args.downsampled / names[v]),
                            cv2.resize(frame, small, interpolation=cv2.INTER_AREA), jpeg)
    record = {"video": str(args.video.resolve()), "fps": fps, "video_frames": n,
              "frames": [{"name": names[v], "video_frame": v, "time_s": round(v / fps, 3),
                          "sharpness": sharpness[v]} for v in picks]}
    json_path = args.out.parent / f"{args.out.name}_frames.json"
    json_path.write_text(json.dumps(record, indent=2))
    print(f"Wrote {len(picks)} frames to {args.out}"
          + (f" and {small[0]}x{small[1]} copies to {args.downsampled}" if args.downsampled else "")
          + f"; record in {json_path}")


if __name__ == "__main__":
    main()
