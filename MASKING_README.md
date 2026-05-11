# Dynamic Masking Pipeline for Gaussian Splatting

## Why masks are needed

Gaussian Splatting reconstructs a 3D scene from multi-view images. Three categories of pixels cause problems if left unmasked:

### 1. Dynamic objects (vehicles, pedestrians, cyclists)
Moving objects appear in different positions across frames. Without masks, the optimizer tries to explain these inconsistent observations with static Gaussians, producing ghosting artifacts and blurred geometry.

### 2. Sky
Sky has no well-defined depth — it's effectively at infinity. Unmasked sky pixels cause the optimizer to place Gaussians at arbitrary distances, creating floaters and wasting capacity. Sky is typically handled with a special loss (push Gaussians to infinity) or excluded from the photometric loss entirely.

### 3. Ego-vehicle parts (hood, bumper, mirrors)
The ego car's visible parts are rigidly attached to the camera, so they appear in the *exact same image pixels* every frame. But in world coordinates, they move with the vehicle. This creates the worst case for GS optimization:
- Gaussians get placed very close to the camera ("floaters" or "pancake" Gaussians)
- These degrade novel view synthesis when the viewpoint changes
- LiDAR is ego-motion-compensated with the ego vehicle removed, so there's no geometric supervision for these pixels
- They don't fit the static or dynamic branch in decomposed pipelines

Ego masks are **static per camera** (same mask for all frames) since the camera is rigidly mounted. This makes them cheap to create — one mask per camera view.

## Pipeline overview

```
┌─────────────────────────────────────────────────────────┐
│  Step 1: Ego-vehicle masks (interactive, one-time)      │
│  Tool:   scripts/generate_ego_masks.py                  │
│  Method: Web-based polygon drawing on sample images     │
│  Output: masks/ego/{cam_dir}.png (1 per camera)         │
└─────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────────┐
│  Step 2: Dynamic + Sky masks (automated, per-frame)     │
│  Tool:   scripts/generate_dynamic_sky_masks.py          │
│  Method: SegFormer semantic seg ∩ 3D box projection     │
│  Output: masks/sky/{cam_dir}/f{frame}.png               │
│          masks/dynamic/all/{cam_dir}/f{frame}.png       │
│          masks/dynamic/vehicle/{cam_dir}/f{frame}.png   │
│          masks/dynamic/human/{cam_dir}/f{frame}.png     │
└─────────────────────────────────────────────────────────┘
```

## Output structure

```
/home/daeen/ourdata/sample/preprocessed/masks/
├── ego/                         # Static, one per camera
│   ├── cam-rgb-front.png
│   ├── cam-rgb-back.png
│   ├── cam-rgb-front_left.png
│   ├── cam-rgb-front_right.png
│   ├── cam-rgb-back_left.png
│   └── cam-rgb-back_right.png
├── sky/                         # Per camera, per frame
│   ├── cam-rgb-front/
│   │   ├── f01250.png
│   │   ├── f01251.png
│   │   └── ...
│   └── .../
├── dynamic/
│   ├── all/                     # Vehicle + human combined
│   │   ├── cam-rgb-front/
│   │   │   ├── f01250.png
│   │   │   └── ...
│   │   └── .../
│   ├── vehicle/                 # Cars, trucks, buses only
│   │   └── .../
│   └── human/                   # Pedestrians, riders, cyclists
│       └── .../
└── rough_dynamic/               # Optional debug: raw 3D box projections
    └── .../
```

All masks are binary PNGs at **1919x1535** (undistorted full resolution):
- `255` = masked (ego part / dynamic object / sky)
- `0` = valid scene pixel

## Usage

### Step 1: Generate ego-vehicle masks

```bash
python3 scripts/generate_ego_masks.py \
    --data_root /home/daeen/ourdata/sample \
    --output_dir /home/daeen/ourdata/sample/preprocessed/masks/ego \
    --port 8765
```

Open `http://localhost:8765` in a browser. For each camera:
1. Click points around visible ego-vehicle parts (hood, bumper, mirrors)
2. Press **Enter** to close the polygon
3. Draw additional polygons if needed
4. Click **Save & Next** to proceed

Be generous with boundaries — include a few pixels of margin for motion blur and reflections.

### Step 2: Generate dynamic + sky masks

```bash
/venv/segformer/bin/python3 scripts/generate_dynamic_sky_masks.py \
    --data_root /home/daeen/ourdata/sample \
    --results_dir /home/daeen/FocalFormer3D/results \
    --output_dir /home/daeen/ourdata/sample/preprocessed/masks \
    --device cuda:0 \
    --save_rough
```

This runs SegFormer (Cityscapes-trained, 83.2% mIoU) on every camera image and intersects with 3D detection box projections from `instance_table.json`.

## How the dynamic mask refinement works

The dynamic masking uses a two-stage approach (following drivestudio):

1. **Rough masks from 3D detection**: Project each tracked instance's 3D bounding box onto camera images using calibrated transforms. This gives spatial localization but with blocky, over-extended boundaries.

2. **SegFormer semantic segmentation**: Classify each pixel as car/truck/bus/person/rider/motorcycle/bicycle/sky/etc. This gives pixel-precise boundaries but doesn't distinguish dynamic vs parked objects.

3. **Intersection**: `fine_mask = SegFormer_dynamic_class AND rough_3D_projection`. This gives pixel-precise masks for only the objects that were actually detected and tracked by the 3D detector — filtering out parked cars, traffic signs misclassified as vehicles, etc.

## Downstream GS usage

The final per-pixel loss weight for Gaussian Splatting training:

```python
valid = (1 - ego_mask) * (1 - sky_mask) * (1 - dynamic_mask)  # for static branch
```

- **ego_mask**: Hard ignore — exclude from all losses and densification
- **sky_mask**: Typically use a special sky loss (push depth to infinity) rather than full ignore
- **dynamic_mask**: Exclude from static branch; handle with dynamic branch using tracked 3D boxes

## Mask2Former variant (recommended)

`scripts/generate_masks_mask2former.py` replaces SegFormer with **Mask2Former** (Swin-Large, Cityscapes panoptic, 66.6 PQ). Key improvements:

- **Instance-level masks**: Mask2Former's panoptic output gives per-instance masks with pixel-precise boundaries, not just per-pixel class labels. This means each car/person gets its own contour.
- **IoU-based gating**: Instead of pixel-AND between SegFormer semantic mask and 3D projection, each Mask2Former instance is accepted/rejected based on overlap fraction with the 3D box projection. An instance with ≥15% overlap is fully included (preserving its fine boundary), while instances with no 3D support are filtered out.
- **Better sky segmentation**: Panoptic sky segments are typically cleaner than soft-thresholded SegFormer probabilities.

### Usage

```bash
python3 scripts/generate_masks_mask2former.py \
    --data_root /home/daeen/ourdata/sample \
    --results_dir /home/daeen/FocalFormer3D/results \
    --output_dir /home/daeen/ourdata/sample/preprocessed/masks_m2f \
    --device cuda:0
```

Output structure is the same as SegFormer masks (sky/, dynamic/all/, dynamic/vehicle/, dynamic/human/) but saved under `masks_m2f/` to keep both versions for comparison.

The `--overlap_thresh` parameter (default 0.15) controls how much of a Mask2Former instance must overlap the 3D projection to be accepted as dynamic. Lower values include more instances (more recall), higher values are stricter (more precision).

## Dependencies

| Script | Environment | Key packages |
|--------|------------|--------------|
| `generate_ego_masks.py` | ff3d (or any with flask, cv2, numpy) | flask, opencv, numpy |
| `generate_dynamic_sky_masks.py` | `/venv/segformer` | transformers, torch, opencv, numpy |
| `generate_masks_mask2former.py` | needs transformers ≥ 4.27 | transformers, torch, opencv, numpy |
