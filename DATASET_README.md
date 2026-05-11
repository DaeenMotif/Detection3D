# Dataset Specification

## Source
- 300 frames, f01250–f01549, 10Hz
- Location: `/home/daeen/ourdata/sample/`
- Calibration: `Io54856-S0101-C260402/`

## Coordinate Frames & Scale

All spatial data is in **meters**. No normalization applied anywhere.

| Frame | Convention | Origin |
|-------|-----------|--------|
| **Vehicle body** | x=forward, y=left, z=up | Rear axle center |
| **LiDAR** | x=forward, y=left, z=up | Sensor mount (vehicle x=1.142, y=-0.014, z=2.002) |
| **Camera** | x=right, y=down, z=forward | Per-camera mount position |
| **ENU world** | x=East, y=North, z=Up | First GPS fix (lat=37.5155, lon=127.0661, alt=57m) |

### Transform chain
```
World (ENU) ← T_world_vehicle (ego pose) ← Vehicle ← T_vehicle_lidar (static extrinsic)
                                            Vehicle ← T_vehicle_camera (static extrinsic per cam)
```

## LiDAR
- **Unit**: meters
- **Format**: `.npy` files, shape (N, 6) — x, y, z, intensity, ring, timestamp
- **Range**: points extend to ~200m, cropped to `[-54, 54] x [-54, 54] x [-5, 3]` m for detection
- **Intensity**: Raw values in [0, ~22], rescaled to `intensity * 65535 / 22` for nuScenes compatibility
- **5th channel**: dt (time delta) = 0 (single sweep, no multi-sweep aggregation)
- **Frame**: Vehicle body frame in raw `.npy`, converted to LiDAR frame via `T_l_v` for model input

## Cameras
- **Count**: 6 (FRONT, FRONT_LEFT, FRONT_RIGHT, REAR, REAR_LEFT, REAR_RIGHT)
- **Raw resolution**: 1920x1536
- **Distortion model**: 8-param (k1–k6, p1, p2)
- **Preprocessed**:
  - Undistorted full-res: `preprocessed/undistorted/` (1919x1535)
  - Model-ready: `preprocessed/undistorted_model/` (800x448)
- **Resize strategy**: Uniform scale by width (800/1919 = 0.4169) → 800x639, center-crop height → 800x448. No aspect-ratio distortion. Matches nuScenes training scale (~0.5x uniform).
- **Intrinsics**: Updated after undistortion + resize. Stored per-camera.

## Ego Poses
- **Source**: KISS-ICP v1.2.2 LiDAR odometry (GPS used only for ENU origin + heading init)
- **Format**: `ego_poses.json` — 300 entries with `T_world_4x4` (4x4 row-major flattened)
- **Frame**: ENU world
- **Travel**: ~223m total over 300 frames (30s at 10Hz)
- **Position range**: East [-3.5, 0.0]m, North [-222.6, 0.0]m, Up [-4.3, 0.1]m
- **No GPS correction** applied — ICP precision exceeds GPS noise for this segment

## 3D Object Detection Output
- **Model**: FocalFormer3D (LiDAR+Camera), pretrained on nuScenes
- **Box dimensions**: **meters** (absolute, no normalization) — w, l, h
- **Box pose**: `obj_to_world` 4x4 matrix per instance per frame (ENU world frame, meters)
- **Detection range**: Cropped to PC_RANGE `[-54, 54]` m in LiDAR XY
- **Post-processing**: Tracking + dimension consensus + Z stabilization + gap interpolation
- **Output**: `results/instance_table.json` — 118 instances

## Scale Consistency Checklist

| Component | Unit | Verified |
|-----------|------|----------|
| LiDAR points | meters | yes |
| Ego poses (KISS-ICP) | meters | yes |
| Camera extrinsics | meters | yes |
| Camera intrinsics | pixels | yes (updated for undistort+resize) |
| 3D box dimensions | meters | yes |
| obj_to_world translation | meters | yes |
| obj_to_world rotation | radians (yaw in SO(3)) | yes |

Everything is metric, no normalization. Any downstream task (dynamic masks, Gaussian Splatting) should use data as-is.

**Important**: When computing intrinsics for resized images, always use **uniform scaling** (scale by width, then center-crop height) — NOT independent sx/sy scaling. The correct approach matches `save_undistorted.py`. A bug using non-uniform scaling was found and fixed in `run_inference.py`, `postprocess_tracking.py`, and `run_video.py` (2026-04-27).
