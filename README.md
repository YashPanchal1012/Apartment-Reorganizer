# Apartment Reorganizer

Apartment Reorganizer turns a phone capture of a room into a 3D Gaussian splat, separates one or more real objects from the rest of the scene, fills in the spots they leave behind, and lets anyone drag those objects around in a browser. Collision checks stop an object when it would run into something, including another movable object, or slide off its surface, and each object's shadow moves with it.

This README describes the whole pipeline for the people writing the report. It covers what each stage does, which outside methods it builds on, what we changed or added, the settings behind every scene in the viewer, and where the evidence for the report lives.

## Pipeline at a glance

```mermaid
flowchart TD
    A["Phone photos or video<br/>Images/&lt;Scene&gt;"] --> B["COLMAP via pycolmap<br/>camera poses + sparse points"]
    B --> C1["gsplat training<br/>CSCI_5561_Final_Project.ipynb"]
    B --> C2["Brush training<br/>tools/train_brush.py"]
    C1 --> D["params.pt<br/>trained Gaussians + cameras"]
    C2 --> E["tools/segment_brush.py<br/>.ply to params.pt"]
    E --> D
    D --> F["Click-based segmentation<br/>Segment Anything + 3D voting"]
    D -.-> G["Gaussian Grouping notebook<br/>alternative segmentation, not exported"]
    F --> H["selection.pt<br/>which Gaussians are the object"]
    H --> I["tools/inpaint_scene.py<br/>LaMa + fine-tune, Point'n Move style"]
    I --> J["outputs/&lt;scene&gt;_inpainted"]
    J --> K["tools/export_scene.py<br/>cull, split, collision data, .spz"]
    K --> L["web/scenes/&lt;scene&gt;<br/>background.spz, object.spz, collision.dat, scene.json"]
    L --> M["Web viewer, three.js + Spark<br/>drag, lift, rotate, collide, shadows"]
```

In words: COLMAP recovers the camera for every photo. A Gaussian splat is trained on those photos, first with gsplat inside the notebook and later with Brush. A few clicks on one photo start Segment Anything, and its masks across all views vote on which Gaussians belong to the object. The object is removed and the hole under it is filled with LaMa and a short fine-tune. Finally the scene is split into a background file and one file per object, packed with collision data, and loaded by a static web page.

## Repository layout

| Path | What it holds |
| --- | --- |
| `CSCI_5561_Final_Project.ipynb` | The original end-to-end notebook: COLMAP, gsplat training, evaluation, click-based segmentation, collision check, and an in-notebook drag widget. Runs on Colab or locally. |
| `CSCI_5561_Final_Project_Gaussian_Grouping.ipynb` | Gaussian Grouping as an alternative way to segment every object at once. Run on Colab. |
| `tools/train_brush.py` | Trains a splat with Brush on a scene's COLMAP model. |
| `tools/segment_brush.py` | Converts a Brush splat to the notebook's format and runs the notebook's segmentation on it. |
| `tools/inpaint_scene.py` | Fills the hole the object leaves, and removes its baked-in shadow. |
| `tools/export_scene.py` | Culls the splat, splits it into background and objects, and writes everything the viewer needs. |
| `tools/collision.py` | Builds obstacles, standable surfaces and object bodies for the viewer's collision check. Called by `export_scene.py`. |
| `tools/cull_splat.py` | Culls a Brush splat on its own, for before and after comparisons. |
| `tools/eval_splats.py` | Scores a splat on its held-out photos with PSNR, SSIM and LPIPS, with and without culling, and saves photo and render pairs. |
| `tools/render_video.py` | Renders splats along the capture's camera path, with side by side output for comparisons. |
| `tools/ply_to_spz.mjs` | Converts `.ply` splats to compressed `.spz` with Spark's own encoder. |
| `web/` | The static viewer: `index.html`, `main.js`, `collision.js`, `style.css`, and the exported scenes in `web/scenes/`. |
| `Images/` | All captured data. |
| `outputs/` | COLMAP models, trained splats, segmentations, check images and videos. Not in git because it is several GB. Ask Yash for anything in it. |
| `checkpoints/` | Model weights for Segment Anything `vit_b` and LaMa, downloaded on first use. Not in git. |

## Data

Every scene was captured by us with an iPhone. Nothing comes from a public dataset, and there is no learned model that we trained on a train/test split. The only held-out data is the usual splatting split: every 8th registered view is left out of training and used to measure render quality.

| Folder | Capture | Count | COLMAP registered | Notes |
| --- | --- | --- | --- | --- |
| `Images/Ethan_Table` | Photos, 3213 x 5712 portrait | 73 | 73 | Kitchen table with a desk globe. The first scene, used by the notebook. |
| `Images/Ethan_Table_downsampled` | Same photos, smaller copy | 72 | 72 | Brush trains on this copy while COLMAP uses the full-resolution photos. |
| `Images/Ethan_Table_New_fullres` | Frames from one 156 second video, 1920 x 1080 | 180 | 105 | The same table filmed as a video instead of photos. See below. |
| `Images/Yash_LivingRoom_fullres` | Photos, HEIC, 4284 x 5712 | 60 | 41 | Living room with a small table as the movable object. Converted to JPEG before COLMAP. |
| `Images/Yash_LivingRoom` | Compressed JPEG copies of the same 60 photos | 60 | not used for the final scene | |

The video scene was made by picking 180 frames out of the 4,681 in the video, favoring sharp ones so motion blur does not reach COLMAP. `Images/Ethan_Table_New_fullres_frames.json` records which video frame each image came from, its timestamp and its sharpness score.

Conditions that vary across the data, and that we expected to be hard:

- **Photos versus video.** The two Ethan's table scenes show the same objects. Photos are sharper and higher resolution. Video gives more, denser viewpoints but with motion blur and lower resolution.
- **Lighting and shadow.** The globe's gold pedestal sits in deep shadow in the video, which made it hard to segment. Every object casts a shadow on its surface that stays behind when the object moves unless it is removed.
- **Large, cluttered room.** The living room covers a whole room with fewer photos per surface. COLMAP struggled here: different settings and random seeds split the photos into separate models or dropped different photos. The final model keeps 41 of the 60. The settings we tried are logged in `outputs/yash_livingroom_fullres_merged/colmap_remap/results.json`.
- **Thin and see-through parts.** The globe's wire arc is thin enough that the segmentation misses parts of it. The Brush splat of the living room table comes out partly see-through, which matters for collisions.

## Method, stage by stage

### 1. Camera poses with COLMAP

The notebook runs COLMAP through `pycolmap` 3.13. All photos share one `SIMPLE_RADIAL` camera whose starting focal length comes from the phone's 26 mm equivalent focal length. Features are SIFT, extracted at up to 1000 px, matched exhaustively, and then incremental mapping builds the model with a fixed random seed of 5561. When COLMAP returns several models, the one with the most registered photos is kept.

The model is saved once in `outputs/<scene>/sparse/0` and reused from then on. This matters because every COLMAP run picks its own origin, scale and rotation, so a splat only lines up with the exact model it was trained on.

### 2. Training the Gaussian splat

**gsplat, in the notebook.** Photos are undistorted to a pinhole camera, shrunk by a factor of 2, and every 8th view is held out. Gaussians start from COLMAP's sparse points and train for 15,000 steps with gsplat 1.5.3: the standard 3DGS loss of 0.8 times L1 plus 0.2 times one minus SSIM, spherical harmonics up to degree 3, and gsplat's default split, clone and prune strategy for the first half of training. Held-out PSNR is printed and renders are saved to `outputs/<scene>/renders`. This took roughly 30 to 75 minutes on an RTX 3070 Laptop GPU.

**Brush, in `tools/train_brush.py`.** All later scenes are trained with Brush instead of gsplat. The script writes a Brush dataset from the same COLMAP model, with the photos undistorted to a pinhole camera and shrunk so the long side is at most `--size` pixels, then runs Brush for 15,000 steps with every 8th view held out. Training can be resumed from an exported `.ply`. The splat stays in COLMAP's coordinates, so everything downstream lines up with it.

`tools/segment_brush.py` then converts the Brush `.ply` into the notebook's `params.pt` format and re-renders every 8th photo with gsplat. Its PSNR should match Brush's own held-out score, which confirms the conversion is correct.

### 3. Segmenting the object

This is the notebook's "Segment One Object" section, which `segment_brush.py` runs unchanged on Brush splats. It follows the segmentation idea in Point'n Move:

1. We click 2 to 5 points on the object in one photo. Segment Anything `vit_b` turns the clicks into a 2D mask.
2. Each Gaussian gets votes for how much it shows up inside versus outside the mask. The vote comes from the gradient of a rendered two-channel probe, so it accounts for how much each Gaussian actually contributes to each pixel.
3. The votes so far are rendered into the next view. That rough object map gives Segment Anything a box and points to prompt with, and its new mask adds more votes. The walk goes forward from the start photo to the last, then backward to the first, so each view sits next to one that has already voted.
4. A view is skipped if the object is not in it, or if Segment Anything's mask overlaps the rendered object by less than 0.5 IoU, which usually means it grabbed the table or a neighbor.
5. A Gaussian is the object if at least 60% of its votes came from inside the masks. Far outliers are dropped with an interquartile fence, and Gaussians inside the object's convex hull are added because no photo sees the inside of an object.

**What we changed from Point'n Move.** Point'n Move learns one score per Gaussian with a gradient step per view, squeezed into the range -1 to 1. At our resolution that score saturates the first time a Gaussian is seen, so one bad mask decides it for good. We sum votes across all views instead, so a few bad masks get outvoted.

**The base fix.** In the video scene the globe's pedestal is dark in most frames, so Segment Anything leaves it out of many masks and it ends up with only 30 to 50% object votes. Without a fix, inpainting erased the pedestal and the globe floated on its bare stem. `--base-votes 0.3` also takes Gaussians right under the object, near its axis and just above its surface, that have at least 30% object votes. The table around the base gets under 10%, so it is not pulled in.

Outputs go to `outputs/<scene>/segmentation/`: `selection.pt`, the masks, `masks_all_views.jpg` showing which views voted, and `check.jpg`, which shows the photo, the render, the object alone and the scene without it in four views.

**Several objects in one scene.** Each object is segmented on its own with `--name`, so its files go to `outputs/<scene>/segmentation/<name>/` instead of overwriting the scene's one `selection.pt`. `inpaint_scene.py` and `export_scene.py` look for an object's own folder first and fall back to `selection.pt`, so the globe's older selection still works next to the new ones. The objects are inpainted together in one run, because every hole has to be filled in the same background.

**Gaussian Grouping, the alternative.** `CSCI_5561_Final_Project_Gaussian_Grouping.ipynb` segments every object at once. Segment Anything's automatic masks are linked across frames by DEVA, Gaussian Grouping trains its own splat with an identity feature per Gaussian for 15,000 iterations, and each Gaussian of our existing splat then takes the object ID its 8 nearest Gaussian Grouping Gaussians agree on. `export_scene.py` accepts these IDs with `--object NAME=ID`, but every scene in the viewer uses the click-based selection.

### 4. Inpainting the hole

`tools/inpaint_scene.py` implements the inpainting stage of Point'n Move:

1. Prune the object down to the Gaussians that touch the rest of the scene, since only there is the surface under it unseen.
2. Render the background's RGB and depth in each view, mark the hole, and fill it with LaMa.
3. Create new Gaussians in the hole from the filled color and depth.
4. Fine-tune for 3,000 steps with the paper's losses: L1 and SSIM outside the hole, L1 on depth, and LPIPS on the hole's bounding box. Only the new Gaussians change. The object is untouched.

The paper's approach left visible problems on our scenes, so we added the following. Each one is on by default and can be turned off to recover the paper's behavior for a comparison.

| Addition | Problem it solves | Flag to get the paper's behavior |
| --- | --- | --- |
| Plane depth | LaMa's guessed depth put new Gaussians off the table as dark speckles. The hole's depth now comes from the support plane under the object, and new Gaussians start as flat discs on it. | `--depth lama` |
| One fill for all views | LaMa fills every view on its own, the fills disagree, and the fine-tune averages them into grain. On a plane one view's pixels map exactly onto another's, so the hole is filled once as a texture on the plane and copied into every view. LaMa fills about a dozen candidate views, and the one that best matches the lit surface around it in color and grain wins. | `--fill views` |
| Shadow removal | An object's shadow is baked into the table's color, so it stays behind when the object moves. Pixels on the plane near the object that are much darker than the lit surface around them join the hole. How dark each cell was is saved so the viewer can draw the shadow again under the object's new position. | `--shadow-ratio 0` |
| Grown selection | Thin parts the segmentation misses, like the globe stand's wire arc, would float where the object stood. Background Gaussians inside the object's outline and right next to it join the object. | `--grow 0` |
| Leftovers | Bits of an object just past its outline, like the corners of the book, stay in the background. They leave small islands inside each view's hole, LaMa smears them into a grey smudge, and they float where the object stood. Small gaps inside the hole are closed, and background Gaussians near an object that the views see inside the hole at least 80% of the time are hidden. Something real next to the object shows up outside the hole in other views, so it stays. | `--leftovers 0` |

Output goes to `outputs/<scene>_inpainted/`, including `segmentation/inpaint/before_after.jpg`, which shows the background before, LaMa's target, and the background after in the seed views. That image is a good report figure.

### 5. Exporting for the browser

`tools/export_scene.py` turns a scene into a few files the browser can load:

- **Culling.** Each background Gaussian gets a contribution score, its total blending weight over the training views, and a view count. Gaussians that are nearly transparent, fall in the lowest 50% by contribution, or appear in fewer than 3 views are dropped. These are mostly floaters in front of the cameras. On the gsplat scene `ethan_table` this removes more than half the Gaussians with no loss on the held-out photos, but on the Brush scenes it costs 0.7 to 1.4 dB. See [Render quality](#render-quality).
- **Cleanup at the seam.** The object loses wisps that float apart from its body, and the background loses leftover pieces of the object that would otherwise hang in mid-air after it moves.
- **Files.** `background.spz` and one `<object>.spz`, compressed with Spark's encoder, plus `scene.json` with the support plane, object pivots, preset photo viewpoints and shadow data. The splats stay in COLMAP coordinates and `scene.json` holds the transforms, so view-dependent color never has to be rotated.
- **Collision data.** `tools/collision.py` writes `collision.dat`, described below.

`ethan_table` went from a 222 MB `params.pt` to 17 MB for the browser at the first export.

### 6. Collision checking

The collision test is Splat-Nav's. Every solid Gaussian is treated as its 1-sigma ellipsoid, the moving object is covered by a few bounding ellipsoids from k-means, and two ellipsoids are disjoint exactly when a function K(s) goes above 1 for some s between 0 and 1. K is concave, so bisection finds its maximum. For a slide, Splat-Nav's corollary gives the worst point along the move, so a whole move is checked at once.

The notebook ran this on the GPU in Python. For the viewer, `tools/collision.py` precomputes everything at export time and `web/collision.js` runs only the ellipsoid test in the browser. Changes we made for an interactive viewer:

- Obstacles are merged per voxel into one bounding ellipsoid to keep the file small. A Gaussian larger than a voxel, like a flat floor or wall Gaussian, stays as itself, since a ball around it would fill the room.
- Whatever lies under the object's base counts as what it stands on, not as an obstacle, so it can rest on any surface. Obstacles it already touches where it starts, such as segmentation leftovers, do not block it.
- `collision.py` finds level surfaces an object can stand on, like the floor or another table. An object must have surface under at least half its footprint, which stops it at a table's edge.
- Long moves are checked in short pieces, because the swept test is safe but loose over a long move.
- Turns are checked every 5 degrees.
- The Gaussians inpainting added count toward surfaces but never as obstacles. The fine-tune lifts some of them a little off the table, and with several objects one object's filled spot stopped another object that slid over it.

### 7. The web viewer

`web/` is a static page built on three.js 0.180 and Spark 2.4, which renders Gaussian splats in WebGL. Everything runs in the browser. A visitor can:

- drag an object to slide it across its surface,
- drag the move gizmo's arrows to lift it onto another surface,
- turn it 15 degrees at a time with Q and E,
- jump to any training photo's viewpoint to compare with the real photo,
- toggle collisions to see what the check prevents.

In inpainted scenes the shadow is redrawn under the object wherever it goes. It slides with the object but does not rotate, since the light stays where it is.

Spark's renderer is set to blur splats the way Brush trained them. Spark's default lowers the opacity of small splats, which thinned out distant and finely detailed parts of these scenes.

## Scenes in the viewer

All six scenes are inpainted and exported from an `outputs/<scene>_inpainted` folder.

| Viewer scene | Trained with | Object | Export flags |
| --- | --- | --- | --- |
| `ethan_table` | gsplat in the notebook, 15k steps | globe | `--object globe` |
| `ethan_table_fullres` | Brush, 15k steps on 1600 px photos | globe | `--object globe` |
| `ethan_table_new_fullres` | Brush, 15k steps on 1280 x 720 video frames | globe | `--object globe --cull 0 --min-views 0 --min-opacity 0`, so no culling |
| `ethan_table_new_fullres_culled` | Same splat as above | globe | `--object globe --cull 0.3` |
| `yash_livingroom_fullres_merged` | Brush, 15k steps on 1600 px photos | table | `--object table --solid 0.05 --object-margin 0.08` |
| `ethan_table_new_fullres_multi` | Same splat as the video scenes | globe, tin, book | `--object globe --object tin --object book --cull 0 --min-views 0 --min-opacity 0 --object-margin 0.08`, from `outputs/ethan_table_new_fullres_multi_inpainted` |

The two video scenes are the same splat with and without culling, side by side in the viewer for a direct comparison. The living room table needs a lower `--solid` threshold because Brush made it partly see-through, so the default would have treated too little of it as solid.

The three-object scene uses `--object-margin 0.08` because the default 0.03 is a share of each object's height, which for the book is under a centimetre. At that margin the export split the book's cover from its page block and dropped the pages as floaters, about a fifth of the book. At 0.08 it drops 40 of the book's 4,639 Gaussians.

The exact segmentation clicks for each scene are in `outputs/<scene>/segmentation/settings.json`.

## Render quality

`tools/eval_splats.py` renders every held-out photo from its COLMAP camera with gsplat and compares the render with the photo. The held-out photos are every 8th registered photo in name order. Neither gsplat nor Brush trained on them. The metrics are the three that 3DGS papers report:

- **PSNR** in dB, from the mean squared pixel error. Higher is better.
- **SSIM**, structural similarity with an 11 x 11 Gaussian window, the same SSIM the notebook trains with. 1 is a perfect match.
- **LPIPS**, a learned perceptual distance on VGG features. Lower is better, and 0 is identical.

All splats below are the 15,000-step splats, scored before segmentation and inpainting. The culled rows apply `cull_splat.py`'s rule to the whole splat, scored only on training photos. `export_scene.py` applies the same rule to the background alone.

| Scene | Trainer | Gaussians | Held-out photos | Resolution | PSNR | SSIM | LPIPS |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `ethan_table` | gsplat | 982,427 | 10 | 1606 x 2856 | 16.88 | 0.648 | 0.546 |
| `ethan_table`, scored at 900 x 1600 | gsplat | 982,427 | 10 | 900 x 1600 | 17.00 | 0.622 | 0.493 |
| `ethan_table`, culled at 0.5 | gsplat | 422,240 | 10 | 1606 x 2856 | 16.95 | 0.641 | 0.549 |
| `ethan_table_fullres` | Brush | 1,237,117 | 9 | 900 x 1600 | 18.60 | 0.671 | 0.400 |
| `ethan_table_fullres`, culled at 0.5 | Brush | 554,729 | 9 | 900 x 1600 | 17.30 | 0.639 | 0.431 |
| `ethan_table_new_fullres`, video | Brush | 579,169 | 14 | 1280 x 720 | 21.83 | 0.847 | 0.324 |
| `ethan_table_new_fullres`, culled at 0.3 | Brush | 349,958 | 14 | 1280 x 720 | 20.39 | 0.822 | 0.340 |
| `ethan_table_new_fullres`, culled at 0.5 | Brush | 250,252 | 14 | 1280 x 720 | 19.88 | 0.805 | 0.361 |
| `yash_livingroom_fullres_merged` | Brush | 2,528,168 | 6 | 1200 x 1600 | 17.92 | 0.675 | 0.404 |
| `yash_livingroom_fullres_merged`, culled at 0.5 | Brush | 1,085,249 | 6 | 1200 x 1600 | 17.20 | 0.664 | 0.422 |

The scores are checked two ways. Brush's own renders of the held-out photos for `ethan_table_fullres` and the living room give the same PSNR for every view, to two decimals, so the conversion from Brush to gsplat is exact. The notebook's saved renders for `ethan_table` match ours to 47 dB, which is only 8-bit rounding. The notebook printed 17.23 dB for that splat in an earlier run. Scoring its own saved renders against the current photos gives 16.88 dB, so the table uses that.

What the numbers support:

- **gsplat versus Brush.** Scored at the same 900 x 1600 size, Brush beats the notebook's gsplat splat by 1.6 dB and 0.09 LPIPS on the photo capture of Ethan's table. The two splats were trained on separate COLMAP runs of nearly the same 72 to 73 photos, so this compares the two full training setups, not the trainers alone.
- **Video versus photos.** The video scene scores highest on all three metrics. Its frames are lower resolution and its held-out frames sit between closely spaced training frames, both of which make it an easier test than the photos. It does not mean the video scene looks sharper.
- **Culling.** On the gsplat scene culling removes 57% of the Gaussians at no cost. On the Brush scenes it costs 0.7 to 1.4 dB, more the harder it culls. This is the trade-off behind the culled and unculled video scenes in the viewer: the culled one is 30% smaller but loses some background detail.
- **PSNR understates how close the renders look.** In the photo and render pairs the renders are hard to tell from the photos, yet the photo scenes score only 15 to 20 dB per view. Most of the error sits where few photos looked: the room past the table, the floor at the edge of the frame, and low-angle views. On the video scene the three lowest views, frame_0080 at 16.8 dB, frame_0064 at 19.0 dB and frame_0088 at 19.6 dB, all look past the table into the room, which is smeared. LPIPS tracks this better than PSNR does.

Each scene's per-view scores are in `outputs/<scene>/eval/metrics.json`. The photo and render pairs, with each view's scores written on them, are in `outputs/<scene>/eval/<label>.jpg`. These make the side by side figure the rubric asks for next to the metrics.

To reproduce:

```sh
python tools/eval_splats.py ethan_table --images Images/Ethan_Table --max-side 1600 --cull 0.5
python tools/eval_splats.py ethan_table_fullres --ply export_15000.ply --cull 0.5
python tools/eval_splats.py ethan_table_new_fullres --ply export_15000.ply --cull 0.3 --cull 0.5
python tools/eval_splats.py yash_livingroom_fullres_merged --ply export_15000.ply --cull 0.5
```

**Why there is no FID.** FID compares the statistics of two image sets in a 2,048-dimensional feature space, and needs thousands of images per set to be reliable. Each scene has only 6 to 14 held-out photos, so an FID would be dominated by the small sample, not by render quality. For the inpainted region there is also no reference to compare against, because we never captured the tables without their objects. Inpainting papers that report FID or LPIPS on the filled region use such a capture as ground truth, so inpainting is judged here by the before and after images and the viewer.

## Reproducing a scene

Everything runs from the repository root with the project's Python 3.10 virtual environment: PyTorch 2.4.1 with CUDA 12.4, gsplat 1.5.3, pycolmap 3.13, Segment Anything, lpips and imageio-ffmpeg. A CUDA GPU is required. Brush is a separate download into `tools/bin/brush/`, and `npm install` in `tools/` brings in the `.spz` encoder.

Using the video scene as the example:

```sh
# 1. COLMAP: run CSCI_5561_Final_Project.ipynb up to "Run COLMAP" with SCENE set to the image folder.

# 2. Train with Brush.
python tools/train_brush.py ethan_table_new_fullres --images Images/Ethan_Table_New_fullres --steps 15000

# 3. Segment the globe.
python tools/segment_brush.py ethan_table_new_fullres \
    --ply outputs/ethan_table_new_fullres/brush/splats/export_15000.ply \
    --start-view frame_0044.jpg --click 1040,250 --click 1130,330 --click 990,140 --click 950,505 \
    --mask-choice 1 --base-votes 0.3

# 4. Inpaint.
python tools/inpaint_scene.py ethan_table_new_fullres --object globe

# 5. Export for the viewer.
python tools/export_scene.py ethan_table_new_fullres_inpainted --object globe --name ethan_table_new_fullres \
    --cull 0 --min-views 0 --min-opacity 0

# 6. Optional: a fly-through video, or a before and after comparison of two splats.
python tools/render_video.py ethan_table_new_fullres \
    --ply original=export_15000.ply --ply culled=export_15000_culled.ply --end frame_0091.jpg
```

The three-object scene reuses steps 1 to 3, then segments the tin and the book under their own names, and inpaints all three holes in one run:

```sh
python tools/segment_brush.py ethan_table_new_fullres --name tin \
    --ply outputs/ethan_table_new_fullres/brush/splats/export_15000.ply \
    --start-view frame_0044.jpg --click 610,410 --click 610,320 --click 530,380 --click 690,385
python tools/segment_brush.py ethan_table_new_fullres --name book \
    --ply outputs/ethan_table_new_fullres/brush/splats/export_15000.ply \
    --start-view frame_0044.jpg --click 330,410 --click 250,470 --click 390,440 --click 300,525
python tools/inpaint_scene.py ethan_table_new_fullres --object globe --object tin --object book \
    --out-scene ethan_table_new_fullres_multi_inpainted
python tools/export_scene.py ethan_table_new_fullres_multi_inpainted --object globe --object tin --object book \
    --name ethan_table_new_fullres_multi --title "Ethan's table, video, three objects (Brush, 15k steps)" \
    --cull 0 --min-views 0 --min-opacity 0 --object-margin 0.08
```

To open the viewer, serve the `web/` folder and visit it in a browser. Opening `index.html` directly from disk does not work because the page fetches its scene files.

```sh
python -m http.server 8000 --directory web
# then open http://localhost:8000, or http://localhost:8000/?scene=ethan_table_new_fullres
```

## Notes for the report

**What we built versus what we used.** We used COLMAP, gsplat, Brush, Segment Anything, LaMa, Gaussian Grouping with DEVA, three.js and Spark as they are. Our own work is the glue between them and these pieces:

- the vote-summing segmentation walk, the IoU gate, and the base-votes fix,
- the plane depth, single-texture fill, shadow removal, grown selection and leftover hiding added to Point'n Move's inpainting,
- one selection per object, so several objects are segmented, inpainted and moved in the same scene,
- shadow re-casting in the viewer,
- contribution-based culling and seam cleanup at export,
- the voxel-merged obstacles, surface finding and in-browser Splat-Nav check,
- the viewer itself.

**Comparisons the pipeline can already produce:**

| Comparison | How to get it |
| --- | --- |
| gsplat versus Brush on the same photos | [Render quality](#render-quality), plus `ethan_table` versus `ethan_table_fullres` in the viewer |
| Culled versus unculled splat | [Render quality](#render-quality), the two video scenes in the viewer, or `outputs/ethan_table_new_fullres/brush/videos/side_by_side.mp4` |
| Point'n Move's inpainting versus ours | Run `inpaint_scene.py` with `--depth lama --fill views --shadow-ratio 0 --grow 0` and compare `before_after.jpg` against the default run |
| Click-based segmentation versus Gaussian Grouping | `check.jpg` against the Gaussian Grouping notebook's per-object renders |
| Photos versus video capture of the same table | `ethan_table_fullres` versus `ethan_table_new_fullres` |
| Collisions on versus off | The Collisions checkbox in the viewer |

**Failures worth showing, and which stage caused each:**

| Failure | Stage | What we did |
| --- | --- | --- |
| Globe pedestal erased, globe floats on its stem | Segmentation: Segment Anything leaves the dark base out of its masks | `--base-votes 0.3` |
| Dark speckles around the filled hole | Inpainting: LaMa's made-up depth | Plane depth |
| Grainy fill | Inpainting: per-view LaMa fills that disagree | One fill for all views |
| Shadow left where the object stood | Inpainting: shadow baked into the surface color | Shadow removal and re-casting |
| Wire arc left floating | Segmentation misses thin parts | Grown selection |
| Grey smudge where the book stood | Inpainting: bits of the book just past its outline stayed in the hole and LaMa smeared them | Leftover hiding |
| Book exported as a bare cover with no pages | Export: the floater cleanup's margin scales with height, and the book is flat | `--object-margin 0.08` |
| Tin stopped by the globe's filled spot | Collision: inpainted Gaussians lifted slightly off the table counted as obstacles | Inpainted Gaussians are surface only |
| Living room: only 41 of 60 photos registered | COLMAP | Several configurations tried; still a limitation |
| Living room table partly see-through | Brush training | Lower `--solid` so collisions still treat it as solid |

**Figures to pull from `outputs/`:** `segmentation/check.jpg` and `segmentation/masks_all_views.jpg` for segmentation, `segmentation/inpaint/before_after.jpg` in the `_inpainted` folders for inpainting, and the `.mp4` files under `brush/videos/` for linked video clips.

**Citations needed:**

- COLMAP: Schönberger and Frahm, "Structure-from-Motion Revisited," CVPR 2016.
- 3D Gaussian Splatting: Kerbl, Kopanas, Leimkühler and Drettakis, SIGGRAPH 2023.
- gsplat: Ye et al., "gsplat: An Open-Source Library for Gaussian Splatting," 2024.
- Brush: Arthur Brussee, https://github.com/ArthurBrussee/brush.
- Segment Anything: Kirillov et al., ICCV 2023.
- Point'n Move: Huang et al., AAAI 2024, arXiv:2311.16737.
- Gaussian Grouping: Ye, Danelljan, Yu and Ke, ECCV 2024.
- DEVA: Cheng et al., "Tracking Anything with Decoupled Video Segmentation," ICCV 2023.
- LaMa: Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions," WACV 2022.
- Splat-Nav: Chen et al., 2024, arXiv:2403.02751.
- LPIPS: Zhang et al., CVPR 2018.
- three.js and Spark, https://sparkjs.dev.
