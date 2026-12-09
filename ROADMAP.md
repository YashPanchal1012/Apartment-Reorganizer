# Roadmap: Moving Objects and Filling Holes in Our Gaussian Splats

Last updated: December 8, 2026

Our final goal is to pick an object in a captured scene, move it somewhere else, and fill in the spot where it used to be so the scene still looks real from every angle. This file lists every step to get there. The current milestone is to segment one object in the Ethan_Table scene by Thursday, December 10, so that part has the most detail.

## The plan in short

- Phase 0: Keep each splat paired with the COLMAP model it was trained on.
- Phase 1: Segment one object in Ethan_Table. This is the Thursday milestone.
- Phase 2: Clean up the selection so it holds the whole object and nothing else.
- Phase 3: Find the hole in every view.
- Phase 4: Inpaint each view in 2D with LaMa.
- Phase 5: Fill the hole in 3D with new Gaussians.
- Phase 6: Move the object and merge it back into the scene.
- Phase 7: Evaluate and write up.

## Decision: add their code to our notebook

We will keep our notebook and gsplat, and add the parts we need from Point'n Move and Gaussian Grouping. We will not switch over to either project's environment.

- Both projects are built for Linux on older CUDA and PyTorch versions, with their own compiled rasterizers. Point'n Move also needs a second conda environment just to run LaMa. Getting all of that working on our Windows laptops or on Colab could use up both days before Thursday.
- Their data loaders only accept undistorted pinhole cameras, while our COLMAP step uses a radial distortion model. We would have to undistort the photos and retrain inside their code, so none of our current work would carry over.
- The ideas we need are small. Point'n Move's segmentation is one extra number per Gaussian, a simple loss and SAM prompts. gsplat can already render any per-Gaussian value when `sh_degree=None`, so this fits in a few notebook cells.
- Gaussian Grouping's full pipeline trains a 16-number identity for every Gaussian from tracked SAM masks across all photos. That segments everything in the scene, which is more than we need to move one object. Instead, we will borrow its hull-based cleanup and its inpainting losses.

Running Point'n Move end to end would still be useful later as a baseline for the report, if someone has a Linux machine and some time after Thursday.

## Phase 0: Keep each splat with its COLMAP model

This is now built into the notebook.

The Ethan_Table splats we had saved did not line up with the cameras from our local COLMAP run. Rendered from those cameras, they scored about 9 dB PSNR and showed the table from the wrong angle, because they were trained on a different COLMAP run. Every COLMAP run picks its own origin, scale and rotation, so a splat is only usable next to the exact model it was trained on. The old notebook made a new `outputs/colmap_*` folder on every run and only saved `splat.ply`, so nothing kept the two together.

The notebook now keeps everything for a scene in one folder, `outputs/<scene>/`:

- `sparse/0/` is the COLMAP model. The COLMAP cell only runs COLMAP when this folder is missing or `RERUN_COLMAP = True`, and loads the saved model otherwise.
- `params.pt` is the trained Gaussians, saved with the view names and cameras they were trained on. The training cell loads it when those still match, and trains again when they do not or when `RETRAIN = True`.
- `splat.ply` and `renders/` come from the export cell, and `segmentation/` comes from Phase 1.

On Colab this folder disappears when the runtime ends, so download it or copy it to Drive first.

Done when:

- [ ] A second run of the notebook loads the COLMAP model and the trained Gaussians instead of recomputing them, and prints the same held-out PSNR as the first run.

## Phase 1: Segment one object in Ethan_Table, due Thursday, December 10

This is now in the notebook's Segment One Object section. What is left is one full run with the 15,000-step splat and a careful look at the results.

The goal is to start from a few clicks on one photo and end with a true or false label for every Gaussian, true for the chosen object. Then we show the object by itself and the table without it.

### Running it

1. Run the notebook from the top. The first run does COLMAP, which takes about 6 minutes, and then trains for 15,000 steps, which takes roughly 30 to 75 minutes on the laptop. Our test runs on the same laptop differed by more than two times in speed, so plan for the slow end. The install cell adds torchvision and Segment Anything, and the first segmentation cell downloads the Segment Anything checkpoint into `checkpoints/`, which git ignores. The laptop uses the ViT-B model, which fits next to the scene on 8 GB, and Colab uses the larger ViT-H model.
2. The default object is the globe, clicked four times in IMG_1137: twice on the sphere, once on the base and once on the meridian ring. Without the ring click, Segment Anything leaves the ring out. To segment something else, change `START_VIEW` and `CLICKS` in the Pick the Object cell and rerun the cells from there down. Nothing above that cell has to run again. A good object stands apart from its neighbors, shows up in many photos, and is solid rather than thin.

### How it works

1. **First mask.** Segment Anything turns the clicks into three candidate masks on the start photo, and we keep the most confident one unless `MASK_CHOICE` says otherwise. It runs on the undistorted photo in `gt_images` rather than on a render, since the photo is sharper and already lines up with the cameras.
2. **Votes.** Every Gaussian collects two numbers: its total blending weight on pixels inside the mask, and on pixels outside it. One gsplat render of a dummy two-channel value, with the mask backpropagated through it, gives both numbers for every Gaussian at once. This is the same signal Point'n Move's loss sends to each Gaussian's score.
3. **Clicks in 3D.** We render expected depth with `render_mode="ED"`, read it under each click and back-project, so the clicks can be reused as prompts in other views where they are not hidden.
4. **The walk.** From the start photo we go forward to the last photo, then backward to the first, so each new view sits next to one that has already voted. In each view we render the share of votes that came from inside the masks, which gives a rough picture of the object. Segment Anything gets a box around that picture, its deepest pixel and any visible clicks. If the new mask overlaps the rough picture by less than 50 percent IoU, we skip the view, since Segment Anything probably grabbed the table or a neighbor. Otherwise the new mask adds votes. The rough picture only uses Gaussians inside a robust 3D box around the votes so far, which is Gaussian Grouping's interquartile rule with a wider fence of 3. Without that box, a few floaters near the cameras showed up as the object in 19 views where the globe was not even in the photo. With Gaussian Grouping's own factor of 1, the box cut off real parts of the globe.
5. **Selection.** A Gaussian belongs to the object when at least 60 percent of its votes came from inside the masks, its total vote is big enough to mean something, and it sits inside the robust box. Gaussians inside the object never show up in a photo, so they never get votes, but they show through once the surface is gone. Like Gaussian Grouping, we also take everything inside the convex hull of the selection, except Gaussians that were clearly seen outside the masks, such as the table under the base.
6. **Check and save.** The notebook renders the object alone and the scene without it from four views, saves a contact sheet of every view's mask, and saves the selection, the masks, an object-only PLY and a background-only PLY in `outputs/ethan_table/segmentation/`.

We changed one thing from Point'n Move on purpose. Point'n Move learns a score per Gaussian with one SGD step per view and squeezes it into the range from -1 to 1. At our photo resolution that score maxes out the first time a Gaussian is seen, so one bad mask can decide it for good. Adding up the votes from every view lets a few bad masks get outvoted.

### Settings

| Setting | Default | What it controls |
|---|---|---|
| `START_VIEW`, `CLICKS` | IMG_1137, three points on the globe | Where the first mask comes from |
| `MASK_CHOICE` | None | Which of the three first masks to keep |
| `MIN_IOU` | 0.5 | How closely a new mask has to agree with the votes so far |
| `SELECT_FRACTION` | 0.6 | Share of votes from inside the masks needed to count as the object |
| `MIN_WEIGHT` | 1.0 | Smallest total vote that counts, so barely seen Gaussians are left out |
| `FILL_HULL` | True | Whether to add the hidden Gaussians inside the object's convex hull |

Done when:

- [ ] The object alone looks whole from four or more views, with little or no table attached.
- [ ] The scene without the object shows no leftover pieces of it, apart from the expected patch.
- [ ] The mask and both PLYs are saved next to the COLMAP model they belong to.

### If the result looks wrong

- Look at `masks_all_views.jpg` first. It shows every view's mask, so a bad view stands out right away.
- If table pieces come along with the object, raise `SELECT_FRACTION` toward 0.8 or `MIN_IOU` toward 0.7. If the object has holes, lower `SELECT_FRACTION` toward 0.5.
- **Plan B.** If the walk keeps going wrong, prompt Segment Anything by hand in five or six views spread around the table and only let those views vote.

### Suggested timeline

- Tuesday night: start the full notebook run, since COLMAP and training together take roughly 40 to 80 minutes.
- Wednesday: look at the check renders and the contact sheet, tune the settings, and try a second object if the globe works.
- Thursday morning: save the final renders for the milestone, and fall back on Plan B if needed.

### Things to watch out for

- Segment Anything takes points as x then y, but image tensors index as row then column. The notebook handles this, but it is the easiest bug to add when changing the code.
- gsplat stores quaternions in w, x, y, z order.
- COLMAP units are arbitrary and change with every COLMAP run, so every distance threshold we take from Point'n Move in later phases has to be rescaled for our scene and checked by eye. The scene scale printed by the Prepare Training Views cell is a good reference size.
- Segment Anything usually leaves the object's shadow on the table. That is fine for this milestone, but it matters in Phase 3.

## Phase 2: Clean up the selection

The notebook's selection already drops far floaters with the robust box and fills the inside of the object with the convex hull. What is left here is for problems we only see once the 15,000-step splat is segmented, so it is worth looking at the Phase 1 renders before starting any of these.

1. **Grow.** Add Gaussians that sit close to an opaque selected Gaussian. Point'n Move uses a distance of 0.1 in its scenes and only grows from Gaussians with an opacity of at least 0.5. For our scene, start a little above the typical spacing between neighboring Gaussians on the object, measured as the median nearest-neighbor distance among the selected ones. A chunked `torch.cdist` limited to a slightly enlarged bounding box is enough, so we do not need a new library.
2. **Fill.** Done in Phase 1. It follows Gaussian Grouping's `points_inside_convex_hull` but keeps Gaussians whose votes came mostly from outside the masks, so the table under the object stays where it is.
3. **Second pass, only if gaps remain.** Point'n Move's fine stage trains a second score for "not the object" with flipped SAM prompts. Inside the object's bounding box, a Gaussian that missed the selection cutoff still joins the object if this second score clearly says it is not background. Outside the box, the first selection decides.
4. **Drop floaters.** Far floaters are handled by the robust box in Phase 1. Floaters close to the object would need a nearest-neighbor check instead, such as dropping selected Gaussians with no other selected Gaussian nearby.

Done when:

- [ ] Object-only renders show no table pieces and no holes from any training view.
- [ ] Removal renders show no pieces of the object from any view.

## Phase 3: Find the hole in every view

The hole is smaller than the object's outline. Most of what was behind the object was seen from other photos, so the existing Gaussians already render it once the object is gone. The part that needs filling is mostly where the object touched the table, since no photo ever saw that surface.

Point'n Move builds each view's hole mask like this:

1. Find the object Gaussians that touch something, meaning those with at least 10 opaque background Gaussians nearby. Point'n Move uses a radius of 0.2, which we need to rescale.
2. Render the background together with only those touching Gaussians and mark the pixels where they show. Because the background is rendered too, any part hidden behind other things drops out on its own.
3. Add the pixels that turn see-through or background colored after removal but were not before. With gsplat, see-through means the returned alpha is below 0.9. Point'n Move also counts pixels within 0.05 of the background color.
4. Keep the largest connected region and dilate it a few pixels. Point'n Move dilates three times with a 3 by 3 kernel.
5. Save, for every view, the hole mask, the color render without the object and the depth render without the object.

If the old shadow should go away when the object moves, dilate the mask more so it also covers the contact shadow.

Done when:

- [ ] Flipping through all views, the mask covers the hole in each one and is not much bigger than it.

## Phase 4: Inpaint each view in 2D

1. **Color.** Run LaMa on each view's render without the object, using its hole mask. Load the big-lama TorchScript file directly with `torch.jit.load`: https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt. Do not pip install `simple-lama-inpainting` itself. It requires numpy below 2 and Pillow below 10 and pulls in `opencv-python`, which would break the single OpenCV build our install cell keeps. The model takes a float image from 0 to 1 shaped 1 x 3 x H x W and a binary mask shaped 1 x 1 x H x W, both padded to a multiple of 8 with symmetric padding, and returns the filled image, which we crop back to size.
2. **Memory.** At 1606 by 2856 pixels the laptop GPU may run out of memory. Crop a window around the hole about three times its size, inpaint that and paste it back. This also gives LaMa a closer look at the table texture.
3. **Depth.** Point'n Move runs LaMa on depth too, after scaling it to 0 to 1 and copying it into three channels. Since our hole sits on a flat table, there is a simpler option. Fit inverse depth as a linear function of pixel position on a ring around the hole and evaluate it inside. That fit is exact for a flat surface.
4. Save the filled color and depth for every view.

Done when:

- [ ] Each filled view looks like plain table. The views will not agree perfectly with each other, which is expected, and Phase 5 handles that.

## Phase 5: Fill the hole in 3D

1. **Pick a reference view** where the hole is large and clearly visible.
2. **Seed new Gaussians** by back-projecting the reference view's hole pixels with the filled depth, the same way Point'n Move's `backproject_based_reinit` does. Following its `reinit_gaussian`, each new Gaussian gets:
   - color from the filled pixel, so `sh0 = (rgb - 0.5) / 0.28209479` and `shN` all zeros
   - a scale equal to the log of the average distance to its three nearest new neighbors
   - the identity rotation, which is `[1, 0, 0, 0]` in gsplat's order
   - an opacity of 0.1, stored as its logit

   Use every pixel at training resolution, or every second pixel to keep the count down.
3. **Fine-tune only the new Gaussians** for about 1000 steps with Point'n Move's losses:
   - Outside the hole, 0.8 times L1 plus 0.2 times one minus SSIM against the render without the object, so the new Gaussians do not leak out of the hole.
   - Depth L1 over the whole image, against a depth map that is the render without the object outside the hole and the filled depth inside it.
   - LPIPS on the hole's bounding box in one random view per step, against that view's LaMa result, with a weight of 1. Only views where the box is more than 64 pixels on each side are used. LPIPS is softer than L1, so the views do not have to agree pixel for pixel. Gaussian Grouping uses the same split of L1 outside and LPIPS inside.
   - Keep the original Gaussians frozen. Point'n Move zeroes their gradients. In gsplat it is simpler to keep the new Gaussians in their own `params` dict with their own optimizers and concatenate them with the frozen background when rendering.
   - No densification in this stage, matching Point'n Move.
   - Run `pip install lpips` after torchvision is installed.
4. Render every view and make a short video along the capture sweep.

Done when:

- [ ] From every view, the old spot looks like table, with no seams and no flicker in the sweep video.

## Phase 6: Move the object

1. **Find up.** Fit a plane to the background Gaussians around the object and take its normal, pointing toward the cameras. As a sanity check, average each camera's up direction. Since the phone was held upright, that is minus the second row of the rotation in each `viewmats` entry. Point'n Move hardcodes an up axis for each scene, but we can compute ours.
2. **Transform the object's Gaussians.** Rotate about the object's center `c` and shift by `t` along the table. Scales stay the same.

   ```python
   means_new = (means - c) @ R.T + c + t
   quats_new = quat_multiply(q_R, quats)  # q_R times q, both in w, x, y, z order
   ```

   gsplat does not give us a quaternion product, so `quat_multiply` is a short helper we write ourselves.
3. **View-dependent color.** The higher-order color terms in `shN` describe shine for the old orientation. Point'n Move has code to rotate them but leaves it turned off. For small turns or matte objects we can leave them alone. If highlights look wrong after a big turn, zeroing `shN` for the object is a quick fix.
4. **Keep it on the table.** Shift only along the table plane. If the new spot is not flat, move the object along the up direction until its lowest Gaussians sit on the surface.
5. **Merge and render.** Concatenate the moved object with the filled background, render every view, export a PLY to look at in SuperSplat, and make a before and after video along the sweep.
6. **Optional swap.** Gaussian Grouping's scene re-composition swaps the positions of two objects. With a second segmented object and both holes filled, a swap is just two moves.

The moved object will not cast a new shadow, and the old shadow stays unless Phase 3 masked it. We should mention this in the report as a limitation.

Done when:

- [ ] The object renders in its new spot from every view and sits on the table, and the old spot looks like table.

## Phase 7: Evaluate and write up

1. **Segmentation.** Compare the rendered object mask with SAM masks prompted by hand on the held-out views, which are every 8th photo, and report IoU.
2. **Removal and moving.** The strongest test uses real photos. Take a second set of photos of Ethan's table with the object actually moved to our target spot, and run COLMAP on both sets together so they share one frame. Train the splat on the original photos only, then compare our edited renders against the new photos with PSNR, SSIM and LPIPS. These photos need to be taken soon, before the table changes.
3. **Second scene.** Run the pipeline on Yash_LivingRoom. COLMAP split that scene into a 50-photo model and a 7-photo model, so we can only use the larger part unless we retake photos.
4. **Report.** Show before and after renders and videos, explain what we took from each paper and what we changed, and credit both papers.

## What we borrow and where it comes from

| Piece | From | Where in their code |
|---|---|---|
| Per-Gaussian votes from SAM masks | Point'n Move, summed instead of trained | `saga3d/model.py` GA3DSegmentation, `saga3d/trainer.py` seg_loss |
| Cross-view prompts | Point'n Move, based on SA3D | `saga3d/trainer.py` _filter_3d_prompts, `sa3d/lib/self_prompting.py` mask_to_prompt |
| Bounding box and second score cleanup | Point'n Move | `saga3d/run_saga3d.py` train_fine_init, train_refine_segmentation |
| Hull fill | Gaussian Grouping | `edit_object_removal.py` points_inside_convex_hull |
| Hole masks | Point'n Move | `saga3d/run_saga3d.py` train_generate_masks_renderings, mask_refine |
| Seeding new Gaussians | Point'n Move | `saga3d/run_saga3d_optimization_init.py` backproject_based_reinit, `saga3d/model.py` reinit_gaussian |
| Fill losses | Point'n Move, Gaussian Grouping | `saga3d/run_saga3d_optimization.py`, `edit_object_inpaint.py` |
| Moving and rotating | Point'n Move | `saga3d/run_saga3d_edit.py`, `saga3d/model.py` transform_model |

Gaussian Grouping is released under the Apache 2.0 license, so we can copy its code with credit. Point'n Move's repository has no license file, so it is safer to write our own versions of its ideas and credit the paper rather than paste large blocks of its code. Either way, every adapted cell should say where the idea came from.

## References

- Ye, Danelljan, Yu and Ke. Gaussian Grouping: Segment and Edit Anything in 3D Scenes. ECCV 2024. https://arxiv.org/abs/2312.00732, code at https://github.com/lkeab/gaussian-grouping
- Huang and Yu. Point'n Move: Interactive Scene Object Manipulation on Gaussian Splatting Radiance Fields. https://arxiv.org/abs/2311.16737, code at https://github.com/jhuangBU/pnm
- Cen et al. Segment Anything in 3D with NeRFs. NeurIPS 2023. https://arxiv.org/abs/2304.12308
- Kirillov et al. Segment Anything. ICCV 2023. https://arxiv.org/abs/2304.02643
- Suvorov et al. Resolution-robust Large Mask Inpainting with Fourier Convolutions. WACV 2022. https://arxiv.org/abs/2109.07161
- Ye et al. gsplat: An Open-Source Library for Gaussian Splatting. https://arxiv.org/abs/2409.06765
