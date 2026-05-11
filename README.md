# Detection3D — FocalFormer3D Inference on a Custom LiDAR + 6-Camera Dataset

This repo runs the pretrained **FocalFormer3D-LC** (LiDAR + Camera) nuScenes
detector on a custom autonomous-driving dataset (300 frames, 10 Hz, LiDAR +
6 cameras) and produces tracked, world-frame 3D object trajectories plus
per-pixel masks for downstream Gaussian Splatting.

Inference-only — no training. The pretrained nuScenes checkpoint is used as-is,
with a 10→3 class remap (vehicle / pedestrian / bicycle).

Based on [FocalFormer3D (ICCV 2023)](https://arxiv.org/abs/2308.04556).

---

## What this repo contains

| Component | Purpose |
|---|---|
| `projects/mmdet3d_plugin/` | FocalFormer3D model code, **ported from mmdet3d 0.17 → 1.4 API** |
| `projects/configs/custom/FocalFormer3D_LC_custom.py` | Inference-only config for the custom dataset |
| `scripts/run_inference.py` | Single-frame forward pass |
| `scripts/run_video.py` | Detection over all 300 frames (visualization) |
| `scripts/postprocess_tracking.py` | Full pipeline: detect → track → refine → export |
| `scripts/save_undistorted.py` | Camera undistortion + uniform resize to model input |
| `scripts/generate_ego_masks.py` | Web tool for one-time ego-vehicle polygon masks |
| `scripts/generate_dynamic_sky_masks.py` | SegFormer ∩ 3D-box dynamic + sky masks |
| `scripts/generate_masks_mask2former.py` | Mask2Former variant (recommended) |

Per-area details:
- **Environment setup** → [`INSTALL.md`](./INSTALL.md)
- **Dataset schema & coordinate frames** → [`DATASET_LAYOUT.md`](./DATASET_LAYOUT.md), [`DATASET_README.md`](./DATASET_README.md)
- **Detection + tracking pipeline** → [`DETECTION_README.md`](./DETECTION_README.md)
- **GS masking pipeline** → [`MASKING_README.md`](./MASKING_README.md)
- **Project goals & nuScenes compatibility notes** → [`PROJECT_README.md`](./PROJECT_README.md)

---

## Setup

Hopper-class GPUs (sm_90, e.g. H100/H200) require a modernized stack — the
original `doc/install.md` (CUDA 11.1 / PyTorch 1.9 / mmdet3d 0.17) does not
work. The verified environment is:

- Python 3.10, PyTorch 2.2.2+cu121, NumPy 1.24.4
- mmengine 0.10.4, mmcv 2.1.0 (source build), mmdet 3.2.0, mmdet3d 1.4.0
- spconv-cu120, conda-local CUDA toolkit 12.1.1

**Follow [`INSTALL.md`](./INSTALL.md) end to end** — it covers conda env
creation, the source build of mmcv for sm_90, JIT compilation of the two
repo-local CUDA ops (`bev_pool`, `locatt_ops`), and the pitfalls encountered
during initial setup.

---

## Pretrained weights

Place these in the repo root:

| File | Purpose |
|---|---|
| `FocalFormer3D_LC_ep6_mAP705_NDS731.pth` | LiDAR+Camera weights (nuScenes, mAP 70.5 / NDS 73.1) |
| `r50_fpn_voxel_0075.pth` | nuImage-pretrained ResNet50-FPN image backbone |

Original download links: see the [FocalFormer3D releases](https://github.com/NVlabs/FocalFormer3D) and the [pretrained backbone](https://drive.google.com/file/d/1IaLMcRu4SYTqcD6K1HF5UjfnRICB_IQM/view).

---

## Dataset layout

The custom dataset has 300 frames (`f01250`–`f01549`), 10 Hz, with:

- **LiDAR**: `.laz` (LAS 1.4 PF6), single-sweep, ~117k pts/frame, vehicle-frame
- **6 cameras**: 1920×1536, 8-param OpenCV rational distortion model
- **Ego poses**: KISS-ICP odometry, vehicle → ENU world (4×4)

All spatial data is in **metres** with no normalization. See
[`DATASET_LAYOUT.md`](./DATASET_LAYOUT.md) for the full schema and
[`DATASET_README.md`](./DATASET_README.md) for coordinate-frame conventions.

### nuScenes compatibility (handled at inference time)

| Aspect | Custom | Action |
|---|---|---|
| LiDAR channels | (x,y,z,intensity) | pad 5th channel `dt=0` |
| Intensity scale | uint16, 6–5727 | `*65535/22` to match nuScenes |
| Point cloud range | ±175 m | crop to `[-54,54]×[-54,54]×[-5,3]` m |
| Image distortion | strong (k1 up to 28.6) | undistort with OpenCV |
| Image resolution | 1920×1536 | uniform 0.4169× scale + center-crop → 800×448 |
| Classes | 3 (vehicle/ped/bicycle) | 10→3 nuScenes class remap |

---

## Running

```bash
# 1. Preprocess camera images (undistort + resize)
python scripts/save_undistorted.py

# 2. Full detection + tracking pipeline (~1 s/frame on GPU)
/home/daeen/anaconda3/envs/ff3d/bin/python scripts/postprocess_tracking.py

# Re-run post-processing only (uses cached raw_detections.pkl)
/home/daeen/anaconda3/envs/ff3d/bin/python scripts/postprocess_tracking.py --skip-detect
```

Outputs (in `results/`):

- `instance_table.json` — per-instance box dims `[w,l,h]` + `obj_to_world` 4×4 per frame
- `instance_table.csv` — flat version
- `raw_detections.pkl` — cached per-frame detections
- `bev_trajectories.png` — bird's-eye trajectory plot
- `tracked_video.mp4` — 6-camera mosaic with tracked IDs

### Masking for Gaussian Splatting

```bash
# One-time ego-vehicle polygon masks (interactive web tool)
python scripts/generate_ego_masks.py --port 8765

# Per-frame dynamic + sky masks (Mask2Former, recommended)
python scripts/generate_masks_mask2former.py \
  --data_root /home/daeen/ourdata/sample \
  --results_dir ./results \
  --output_dir /home/daeen/ourdata/sample/preprocessed/masks_m2f
```

See [`MASKING_README.md`](./MASKING_README.md) for the full mask hierarchy
(ego / sky / dynamic{all,vehicle,human}) and the SegFormer vs Mask2Former
trade-off.

---

## What was changed vs upstream FocalFormer3D

1. **API migration mmdet3d 0.17 → 1.4**: registries (`PIPELINES`→`TRANSFORMS`,
   `BBOX_CODERS`→`TASK_UTILS`), `mmdet.ResNet`/`mmdet.FPN` cross-registry
   lookups, removed training-only paths.
2. **mmcv 1.x → 2.x checkpoint remap**: `attentions.0/1` → `self_attn`/`cross_attn`,
   `ffns.0` → `ffn`, FFN layer reindex.
3. **Attention call signatures**: `MultiheadAttention` returns single tensor,
   `MultiScaleDeformableAttention` auto-permutes with `batch_first=False`.
4. **CUDA ops**: replaced JIT compile with pre-compiled `.so` loading to
   avoid stale-lockfile deadlocks. Header fix in `locatt_ops` for PyTorch 2.x:
   explicit `#include <ATen/cuda/CUDAContext.h>`.
5. **Custom dataset adapter**: vehicle→LiDAR frame transform, intensity rescale,
   undistortion + uniform-scale resize, manual `img_metas` with
   `LiDARInstance3DBoxes` class.
6. **Post-processing**: Hungarian tracking, dimension consensus, Z stabilization,
   Savitzky-Golay smoothing, gap interpolation.

See [`DETECTION_README.md`](./DETECTION_README.md) for the full change log
including the camera intrinsic scaling bug fix (2026-04-27).

---

## Acknowledgement

- [FocalFormer3D](https://github.com/NVlabs/FocalFormer3D) (NVlabs, ICCV 2023)
- [mmdetection3d](https://github.com/open-mmlab/mmdetection3d)
- [TransFusion](https://github.com/XuyangBai/TransFusion), [DeepInteraction](https://github.com/fudan-zvg/DeepInteraction), [BEVFusion](https://github.com/mit-han-lab/bevfusion), [CenterPoint](https://github.com/tianweiy/CenterPoint)

## License

Original FocalFormer3D code is released under the
[NVIDIA Source Code License-NC](https://github.com/NVlabs/FocalFormer3D/blob/master/LICENSE).
Modifications in this repo inherit the same license.

## Reference

```bibtex
@InProceedings{focalformer3d,
  title={FocalFormer3D: Focusing on Hard Instance for 3D Object Detection},
  author={Chen, Yilun and Yu, Zhiding and Chen, Yukang and Lan, Shiyi and Anandkumar, Anima and Jia, Jiaya and Alvarez, Jose M},
  journal={ICCV},
  year={2023}
}
```
