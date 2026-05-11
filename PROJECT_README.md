# FocalFormer3D on Custom Dataset — Project Instructions

## What I'm trying to do

Run the **FocalFormer3D-LC (LiDAR + Camera)** pretrained model on a custom
dataset for **qualitative 3D object detection** — vehicles, pedestrians, bicycles.

This is **inference-only**. No training, no fine-tuning. The pretrained
nuScenes checkpoint is used as-is.

The specific repo config being targeted is `FocalFormer3D_LC.py` (the
standard LC variant, not TTA).

## My environment

- **OS**: Ubuntu 24.04 in a container
- **GPU**: NVIDIA H200 (Hopper, sm_90), CUDA 12.9 driver
- **Python env**: conda env `ff3d` with PyTorch 2.2.2+cu121, mmdet3d 1.4.0
  (see `INSTALL.md` for full setup)

## My custom dataset

### LiDAR
- **Format**: LAS 1.4 Point Format 6 compressed as `.laz`
- **Count**: 300 frames, sequential `f01250` → `f01549`
- **Rate**: 10 Hz (~100 ms between frames) — matches nuScenes
- **Density**: ~117,000 points per frame
- **Fields available**: X, Y, Z (0.01 m scale), intensity (uint16, 6–5727)
- **Fields NOT populated**: return_number, number_of_returns, classification,
  scanner_channel, gps_time
- **Coordinate frame**: local ego-vehicle frame (origin near vehicle)
- **Spatial extent (one frame)**: X ∈ [-175, +215] m, Y ∈ [-68, +132] m,
  Z ∈ [-45, +50] m

### Cameras
- 6 views (to be documented — folder layout + file naming)
- Extrinsics and intrinsics available (format to be documented)

### Ego poses
- Extracted, starting from `(0, 0, 0)` world frame

## Key compatibility notes vs nuScenes

| Aspect             | nuScenes (training)            | My data                      | Action                                |
|--------------------|--------------------------------|------------------------------|---------------------------------------|
| Sensor rig         | LiDAR + 6 cams                 | LiDAR + 6 cams               | ✓ Compatible                          |
| Frame rate         | 10 Hz                          | 10 Hz                        | ✓ Compatible                          |
| LiDAR channels     | 5 (x, y, z, intensity, t)      | 4 (x, y, z, intensity)       | **Pad zero for 5th channel**          |
| Intensity scale    | ~0–255                         | 6–5727 (uint16)              | **Normalize: divide by ~22 or clip**  |
| Point cloud range  | [-54, 54] × [-54, 54] × [-5, 3]| [-175, 215] × [-68, 132] × [-45, 50] | **Crop to nuScenes range** |
| Classes            | 10                             | 3 (vehicle, ped, bicycle)    | **Map 10 → 3 post-inference**         |

## Class mapping

The pretrained model outputs 10 nuScenes classes. Map them to my 3 target classes:

- **vehicle** ← `car`, `truck`, `bus`, `trailer`, `construction_vehicle`
- **pedestrian** ← `pedestrian`
- **bicycle** ← `motorcycle`, `bicycle`
- **discard** ← `traffic_cone`, `barrier`

## Expected outcome

Qualitative detection only. mAP numbers are not the goal. Expectations:

- **Vehicles**: decent detection within ~40 m
- **Pedestrians**: weaker (pretrained model depends on sweep aggregation,
  my data is single-sweep)
- **Bicycles**: weakest (rare class in training, intensity mismatch hurts most)

## What has been done

1. ✅ Built compatible conda env (see `INSTALL.md`)
2. ✅ Verified PyTorch + MMLab stack imports and CUDA capability (9, 0)
3. ✅ Patched and compiled FocalFormer3D's two custom CUDA ops (`bev_pool`,
   `locatt_ops`) for sm_90
4. ✅ Ported plugin imports from mmdet3d 0.17 API to 1.4 API (Phase 1 complete)
   - Fixed imports in `projects/mmdet3d_plugin/` directly (lss.py, swin.py,
     swin_utils.py, deepinteraction.py, deepinteraction_decoder.py, focal_decoder.py,
     focal_encoder.py, focalformer3d.py, transfusion_bbox_coder.py, merge_augs.py,
     transform_3d.py, transformer.py, decoder_utils.py, encoder_utils.py)
   - Also created parallel `projects/mmdet3d_plugin_mmdet3d14/` for reference
   - Smoke test: `scripts/smoke_1_imports.py` passes (13/13 modules)
5. ✅ **Phase 2**: Build model from config + load checkpoint (key remapping for mmcv 1.x→2.x)
6. ✅ **Phase 3**: Custom dataset loading — `.npy` points (vehicle→LiDAR frame), undistorted images, projection matrices
7. ✅ **Phase 4**: End-to-end inference (`scripts/run_inference.py`) + tracking pipeline (`scripts/postprocess_tracking.py`)
8. ✅ **Phase 5**: Masking pipeline for Gaussian Splatting — ego masks (interactive), dynamic+sky masks (SegFormer ∩ 3D boxes)
9. ✅ **Bug fix**: Camera intrinsic scaling corrected from non-uniform to uniform+crop (see `DETECTION_README.md`)

See `PORTING_INSTRUCTIONS.md` for the remaining work (meant to be handed to
Claude Code).

## Checkpoint

- `FocalFormer3D_LC_ep6_mAP705_NDS731.pth` — LiDAR+Camera pretrained weights on nuScenes (mAP 70.5, NDS 73.1)
- `r50_fpn_voxel_0075.pth` — nuImage-pretrained image backbone weights (ResNet50 FPN)

Both are in the repo root. Need to be loaded with appropriate state_dict
handling because the module tree changed between mmdet3d 0.17 and 1.4 —
may require a key remapper.

## Files I still need to document for Claude Code

- [ ] Camera image folder layout (`find $DATASET -name "*.jpg" | head`)
- [ ] Camera directory naming (do they match `CAM_FRONT` etc. or different?)
- [ ] Calibration file format (JSON? YAML? custom?) and one example file contents
- [ ] Ego pose format (how are the (x, y, z, qw, qx, qy, qz) stored?)
- [ ] Frame-to-image synchronization (are timestamps in filenames? separate index?)

Claude Code should collect this information as its first step before
writing any dataset adapter code.
