# 3D Object Detection Pipeline

## Overview
FocalFormer3D (LiDAR+Camera) pretrained on nuScenes, ported from mmdet3d 0.17 to 1.4 API for inference on our custom dataset (300 frames, f01250–f01549, 10Hz).

## What Was Done

### 1. API Migration (mmdet3d 0.17 → 1.4)
- Registry decorators updated: `PIPELINES` → `TRANSFORMS`, `BBOX_CODERS` → `TASK_UTILS`, etc.
- Cross-registry lookups: `type='mmdet.ResNet'`, `type='mmdet.FPN'` in config
- Checkpoint key remapping (mmcv 1.x → 2.x): `attentions.0` → `self_attn`, `attentions.1` → `cross_attn`, `ffns.0` → `ffn`, FFN layer index remap
- Fixed `MultiheadAttention` call signature (returns single tensor, not tuple)
- Fixed `MultiScaleDeformableAttention` — mmcv 2.x auto-permutes with `batch_first=False`, removed manual permutation
- Replaced JIT CUDA compilation with pre-compiled `.so` loading (locatt_ops, bev_pool) to fix deadlock from stale lock files

### 2. Image Preprocessing (Undistortion + Resize)
Raw images (1919x1535, 6 cameras) have lens distortion. Preprocessed in two steps (`scripts/save_undistorted.py`):
1. **Undistort**: `cv2.undistort` with 8-param distortion coefficients (k1–k6, p1, p2) and `getOptimalNewCameraMatrix(alpha=0)` → full-res 1919x1535 undistorted
2. **Resize to model input (800x448)**: Uniform scale by width (800/1919 = 0.4169) → 800x639, then center-crop height 639→448 (remove 95.5px top+bottom). This matches nuScenes training resolution (~uniform 0.5x scale) with no aspect-ratio distortion. Intrinsics K updated accordingly: `fx,fy,cx` scaled by 0.4169, `cy` shifted by crop offset.

Output: `preprocessed/undistorted_model/` (model-ready 800x448 JPEGs per camera per frame)

### 3. Custom Dataset Compatibility
Our data is not in nuScenes format. Adapted at inference time:
- **Points**: Vehicle-frame `.npy` → LiDAR frame via `T_l_v` extrinsic, intensity rescaled (`*65535/22`), padded 5th channel (dt=0), cropped to `[-54,54]x[-54,54]x[-5,3]`m
- **Images**: Pre-undistorted, resized to 800x448, 6 cameras mapped to nuScenes positions (FRONT, FRONT_LEFT, FRONT_RIGHT, REAR, REAR_LEFT, REAR_RIGHT)
- **Intrinsics**: `getOptimalNewCameraMatrix` → ROI crop → resize scaling
- **Projection**: `lidar2img = K_new @ T_c_l` (4x4 homogeneous)
- **img_metas**: Constructed manually with `box_type_3d=LiDARInstance3DBoxes` (class, not string)

### 3. Post-Processing & Tracking
No model weights or inference logic changed. All improvements are post-processing:
- **World-frame transform**: Detections transformed from LiDAR to ENU world frame using KISS-ICP ego poses
- **Hungarian tracking**: Class-grouped assignment (3m vehicle / 2m pedestrian threshold), velocity-gated prediction, 5-frame max age, 3-hit minimum to confirm
- **Dimension consensus**: Per-instance median W/L/H, outlier rejection (>2x median)
- **Z stabilization**: Stationary objects get median Z; moving objects get wider smoothing window (11 frames)
- **Trajectory smoothing**: Savitzky-Golay filter on XY (window=5) and yaw
- **Gap interpolation**: Linear interpolation for gaps ≤5 frames, marked with `interpolated: true`

## Key Files

| File | Purpose |
|------|---------|
| `projects/configs/custom/FocalFormer3D_LC_custom.py` | Inference-only config (no training pipeline) |
| `projects/mmdet3d_plugin/` | Model code with mmdet3d 1.4 fixes |
| `projects/mmdet3d_plugin/models/utils/transformer.py` | self_attn/cross_attn call fixes |
| `projects/mmdet3d_plugin/models/utils/ops/locatt_ops/__init__.py` | Direct .so loading |
| `projects/mmdet3d_plugin/models/utils/ops/bev_pool/__init__.py` | Direct .so loading |
| `scripts/run_video.py` | Single-pass detection on all 300 frames (visualization) |
| `scripts/postprocess_tracking.py` | Full pipeline: detect → track → refine → export |

## Outputs (in `results/`)
- `raw_detections.pkl` — Cached per-frame detections
- `instance_table.json` — Per-instance: box dimensions `[w,l,h]` + `obj_to_world` 4x4 per frame
- `instance_table.csv` — Flat version
- `bev_trajectories.png` — Bird's-eye trajectory plot
- `tracked_video.mp4` — 6-camera mosaic with tracked instance IDs

## Running
```bash
# Full pipeline (detection ~1s/frame on GPU)
/home/daeen/anaconda3/envs/ff3d/bin/python scripts/postprocess_tracking.py

# Re-run post-processing only (skip detection)
/home/daeen/anaconda3/envs/ff3d/bin/python scripts/postprocess_tracking.py --skip-detect
```

## Bug Fix: Camera Intrinsic Scaling (2026-04-27)

`get_K_undistorted()` in `run_inference.py`, `postprocess_tracking.py`, and `run_video.py` originally used **non-uniform scaling** (`sx = 800/roi_w`, `sy = 448/roi_h`) which produced incorrect `fy` at model resolution (~30% error). Fixed to match `save_undistorted.py`: **uniform scale by width** (0.4169×) + center-crop height. This corrects the `lidar2img` projection matrices passed to the model's camera-LiDAR fusion branch.

- Old (buggy): `fy ≈ 281.7` at 800×448 (non-uniform stretch)
- New (correct): `fy ≈ 402.4` at 800×448 (uniform scale + crop)
- Impact: LiDAR-primary detections (positions, dimensions) were largely unaffected since 3D box regression is driven by point cloud features. Camera feature fusion quality is improved with the fix.
- Old results backed up to `results/backup_old_intrinsics/`.

## Result: 118 instances (98 vehicles, 7 pedestrians, 13 bicycles), 14.8% interpolated frames
