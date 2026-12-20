# Apartment Reorganizer

Apartment Reorganizer turns a phone video of a room into a 3D Gaussian splat, separates real objects from the rest of the scene, fills in the spots they leave behind, and lets anyone move those objects around in a web browser. A collision check stops an object before it runs into something or slides off the surface it stands on, and each object's shadow moves with it.

We built it as our final project for CSCI 5561, Computer Vision, at the University of Minnesota in Fall 2026. The team is Yashwardhan Panchal, Kanish Vuyyuru and Ethan Stephenson.

**Live demo:** https://z.umn.edu/apt-reorg

![The viewer on Ethan's kitchen table. The globe is selected and shows the move gizmo's arrows.](media/viewer.jpg)

## How it works

```mermaid
flowchart LR
    A["Video frames"] --> B["COLMAP<br/>camera poses"]
    B --> C["Brush<br/>Gaussian splat"]
    C --> D["Segment Anything<br/>object selection"]
    D --> E["LaMa<br/>inpainting"]
    E --> F["Export<br/>.spz and collision data"]
    F --> G["Web viewer<br/>three.js and Spark"]
```

1. **Frames.** `extract_frames.py` keeps the sharpest frame from each of 180 equal stretches of the video, so motion blur does not reach COLMAP.
2. **Camera poses.** `run_colmap.py` runs COLMAP to find where every frame was taken.
3. **Splat.** `train_brush.py` trains a Gaussian splat with Brush on those frames and poses.
4. **Segmentation.** `segment_brush.py` takes a few clicks on the object in one frame. Segment Anything turns them into a mask, the mask is carried from frame to frame, and every Gaussian is voted in or out of the object by how often it lands inside the masks.
5. **Inpainting.** `inpaint_scene.py` removes the object, fills the hole and the object's shadow with LaMa, and fine-tunes new Gaussians there, following Point'n Move. The fill is painted once as a texture on the surface under the object, so every view agrees.
6. **Export.** `export_scene.py` splits the splat into a background file and one file per object, compresses them to `.spz`, and precomputes the collision data.
7. **Viewer.** The page in `web/` loads a scene with Spark and three.js. Dragging an object runs Splat-Nav's ellipsoid collision test in the browser, and the object's shadow is drawn under it wherever it goes.

## Setup

Everything runs from the repository root and needs an NVIDIA GPU with CUDA. We ran it on Windows 11 with an RTX 3070 Laptop GPU with 8 GB of memory.

1. Python 3.10 with the pinned packages. gsplat only publishes prebuilt wheels for Python 3.10 with PyTorch 2.4 and CUDA 12.4, so those versions go together.

   ```sh
   python -m venv .venv
   .venv\Scripts\activate           # on Linux: source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Brush 0.3 from https://github.com/ArthurBrussee/brush/releases, unzipped into `tools/bin/brush/`. On Linux, point `train_brush.py` at it with `--brush`.
3. Node.js, then `npm install` inside `tools/` for the `.spz` encoder.
4. Optionally, COLMAP 3.13 built with CUDA in `tools/bin/colmap/`. Passing `--colmap-exe tools/bin/colmap/bin/colmap.exe` to `run_colmap.py` matches on the GPU, which took matching from about half an hour on the CPU to under 7 minutes for us.

Segment Anything and LaMa weights download into `checkpoints/` on first use.

## View the existing scenes

The viewer is a static page, so any web server works. Opening `index.html` straight from disk does not, because the page fetches its scene files.

```sh
python -m http.server 8000 --directory web
```

Then open http://localhost:8000 and pick a scene from the Scene menu:

| Scene | What it shows |
| --- | --- |
| `ethan_table_new_fullres_multi` | Ethan's kitchen table from a video, with a globe, a tin and a book to move |
| `ethan_table` | The same table from photos, our first attempt, trained with gsplat in the first notebook |
| `yash_livingroom_combined_fullres_both` | Yash's living room from a daytime video and night photos, with a coffee table and a couch to move |

Drag an object to slide it, drag the arrows to lift it onto another surface, and press Q or E to turn it. R puts everything back, C turns collisions on and off, and `[` and `]` step through the training photos' viewpoints.

The captures behind these scenes are in `Images/`. To rebuild the kitchen scene, run the steps below with the clicks in [Rebuild the kitchen scene](#rebuild-the-kitchen-scene). The living room scene also needed COLMAP steps that we ran by hand, so the scripts alone do not rebuild it.

## Run it on your own scene

**Capture.** Film one slow video of the room on a phone, walking around the objects you want to move at a few different heights. Keep the lighting the same throughout, and avoid fast close-ups of plain walls, since COLMAP cannot place frames with nothing to match. Each object should stand on a flat surface, because inpainting fills the hole on the plane under it.

Then run the stages in order. Every script writes into `outputs/<scene>/`, and `--help` lists its options.

```sh
# 1. Pick 180 sharp frames, plus a smaller copy for Brush.
python tools/extract_frames.py my_video.MOV Images/My_Room_fullres --downsampled Images/My_Room_downsampled --size 1600

# 2. Camera poses. Set --max-image-size to the longer side of your frames.
python tools/run_colmap.py my_room --images Images/My_Room_fullres --max-image-size 3840

# 3. Train the splat.
python tools/train_brush.py my_room --images Images/My_Room_downsampled --steps 15000 --size 1600

# 4. Segment each object from 2 to 5 clicks on one frame where all of it is visible.
python tools/segment_brush.py my_room --name chair \
    --ply outputs/my_room/brush/splats/export_15000.ply \
    --start-view frame_0040.jpg --click 600,700 --click 540,420 --click 480,900

# 5. Inpaint every object's hole in one run.
python tools/inpaint_scene.py my_room --object chair

# 6. Export to the viewer, then serve web/ as above.
python tools/export_scene.py my_room_inpainted --object chair --name my_room --title "My room"
```

Clicks are pixel coordinates in the frames Brush trained on, which are in `outputs/<scene>/brush/data/images/`. For more than one object, run step 4 once per object with its own `--name`, then list every object in steps 5 and 6 with one `--object` each. The export adds the scene to `web/scenes/index.json`, and deleting its entry there takes it out of the viewer.

**Check each stage before the next.** `run_colmap.py` prints how many frames it placed. `segment_brush.py` saves `start_mask.jpg`, which shows Segment Anything's three masks for your clicks, and `check.jpg`, which shows the object alone and the scene without it. `inpaint_scene.py` saves `segmentation/inpaint/before_after.jpg` in its output folder.

**If something looks wrong:**

| What you see | Try |
| --- | --- |
| The start mask covers too much or too little | `--mask-choice 0`, `1` or `2` to pick another of the three masks |
| A dark or shadowed part of the object is missing | `--base-votes 0.3` in step 4 to take the base under the object |
| Some frames' masks spill onto the floor or table | `--skip-view frame_0123.jpg` in step 4 for each of those frames |
| Bits of the object stay behind after it moves | `--grow 0.3 --leftovers 0.5` in step 5 |
| The object passes through things | `--solid 0.05` in step 6, for objects Brush made partly see-through |
| A flat object loses pieces in the export | `--object-margin 0.08` in step 6 |
| The background looks thinner than the splat | `--cull 0 --min-views 0 --min-opacity 0` in step 6 to keep every Gaussian |

### Rebuild the kitchen scene

These are the exact settings behind `ethan_table_new_fullres_multi`. Its frames are already in `Images/`, so it starts at step 2.

<details>
<summary>Commands</summary>

```sh
python tools/run_colmap.py ethan_table_new_fullres --images Images/Ethan_Table_New_fullres --max-image-size 1920
python tools/train_brush.py ethan_table_new_fullres --images Images/Ethan_Table_New_fullres --steps 15000
python tools/segment_brush.py ethan_table_new_fullres \
    --ply outputs/ethan_table_new_fullres/brush/splats/export_15000.ply \
    --start-view frame_0044.jpg --click 1040,250 --click 1130,330 --click 990,140 --click 950,505 \
    --mask-choice 1 --base-votes 0.3
python tools/segment_brush.py ethan_table_new_fullres --name tin \
    --ply outputs/ethan_table_new_fullres/brush/splats/export_15000.ply \
    --start-view frame_0044.jpg --click 610,410 --click 610,320 --click 530,380 --click 690,385 --mask-choice 1
python tools/segment_brush.py ethan_table_new_fullres --name book \
    --ply outputs/ethan_table_new_fullres/brush/splats/export_15000.ply \
    --start-view frame_0044.jpg --click 330,410 --click 250,470 --click 390,440 --click 300,525 --mask-choice 1
python tools/inpaint_scene.py ethan_table_new_fullres --object globe --object tin --object book \
    --out-scene ethan_table_new_fullres_multi_inpainted
python tools/export_scene.py ethan_table_new_fullres_multi_inpainted --object globe --object tin --object book \
    --name ethan_table_new_fullres_multi --title "Ethan's table, video, three objects (Brush, 15k steps)" \
    --cull 0 --min-views 0 --min-opacity 0 --object-margin 0.08
```

</details>

## Repository layout

| Path | What it holds |
| --- | --- |
| `tools/` | The pipeline scripts above, plus `eval_splats.py` to score a splat on held-out frames, `cull_splat.py` to drop faint Gaussians, and `render_video.py` for fly-through videos |
| `web/` | The viewer and the exported scenes in `web/scenes/` |
| `Images/` | Our captures: photos and video frames of Ethan's kitchen table and Yash's living room |
| `notebooks/` | Our first end-to-end notebook, which trained `ethan_table` with gsplat, and a Gaussian Grouping notebook we compared the click-based segmentation against |
| `media/` | The screenshot in this README |
| `requirements.txt` | The Python packages, pinned to the versions we ran |

`outputs/`, `checkpoints/` and `tools/bin/` are created when you run the pipeline and are not in git.

## Built on

- [COLMAP](https://colmap.github.io), through pycolmap, for camera poses
- [Brush](https://github.com/ArthurBrussee/brush) and [gsplat](https://github.com/nerfstudio-project/gsplat) for training and rendering splats
- [Segment Anything](https://github.com/facebookresearch/segment-anything) for masks
- [Point'n Move](https://arxiv.org/abs/2311.16737) for the segmentation and inpainting approach, with [LaMa](https://github.com/advimman/lama) filling the holes
- [Splat-Nav](https://arxiv.org/abs/2403.02751) for the ellipsoid collision test
- [Gaussian Grouping](https://github.com/lkeab/gaussian-grouping) and DEVA in the comparison notebook
- [three.js](https://threejs.org) and [Spark](https://sparkjs.dev) for the viewer
