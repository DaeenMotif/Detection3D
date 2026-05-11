# FocalFormer3D — Installation Notes

This documents the environment that was successfully built for running FocalFormer3D
on Ubuntu 24.04 with an NVIDIA H200 GPU (Hopper, sm_90) and CUDA 12.9 driver.

The original `doc/install.md` in the repo targets CUDA 11.1 / PyTorch 1.9 / mmdet3d 0.17.
That stack is incompatible with Hopper (no sm_90 support in old PyTorch) and with modern
Ubuntu. This is the modernized install that was verified to work.

---

## Verified environment

| Component              | Version         | Notes                                           |
| ---------------------- | --------------- | ----------------------------------------------- |
| OS                     | Ubuntu 24.04    | Container or bare metal both work               |
| GPU driver             | 565.57.01       | Supports CUDA 12.9 runtime                      |
| Python                 | 3.10.x          | Conda-managed                                   |
| CUDA toolkit (conda)   | 12.1.1          | Conda-local — system CUDA 12.9 is untouched     |
| PyTorch                | 2.2.2+cu121     | Full Hopper sm_90 support                       |
| torchvision            | 0.17.2+cu121    | Paired with torch 2.2.2                         |
| NumPy                  | 1.24.4          | **Must stay < 2.0** — torch 2.2 was built for it |
| mmengine               | 0.10.4          |                                                 |
| mmcv                   | 2.1.0           | Built from source (no prebuilt wheel available) |
| mmdet                  | 3.2.0           |                                                 |
| mmdet3d                | 1.4.0           | Target API version                              |
| spconv                 | spconv-cu120    | ABI-compatible with cu121 runtime               |
| uv                     | latest          | Replaces pip/mim for reliability                |

---

## Setup from scratch

### 1. Fresh conda env

```bash
conda deactivate
conda env remove -n ff3d -y 2>/dev/null || true
rm -rf $CONDA_PREFIX/envs/ff3d  # nuclear delete if env dir survived

conda create -n ff3d python=3.10 -y
conda activate ff3d
```

### 2. Local CUDA toolkit (does NOT touch system CUDA)

```bash
conda install -c "nvidia/label/cuda-12.1.1" cuda-toolkit -y
```

### 3. Install uv if not present

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

### 4. PyTorch + NumPy in one resolve

```bash
uv pip install \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu121 \
  "torch==2.2.2" "torchvision==0.17.2" "numpy==1.24.4"
```

**Verify before continuing** — capability must be `(9, 0)`:

```bash
python -c "import torch, numpy; print(torch.__version__, numpy.__version__, torch.cuda.get_device_capability(0))"
# Expected: 2.2.2+cu121 1.24.4 (9, 0)
```

### 5. MMLab stack

```bash
uv pip install "mmengine==0.10.4"

# Build dependency for mmcv source build
uv pip install "setuptools<70" wheel

# mmcv builds from source — takes ~10-15 minutes on first install.
# nvcc compiles CUDA ops for sm_80 / sm_86 / sm_89 / sm_90 arches.
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
export FORCE_CUDA=1
export MMCV_WITH_OPS=1
uv pip install "mmcv==2.1.0" --no-build-isolation

# These two are pure Python, install in seconds
uv pip install "mmdet==3.2.0" "mmdet3d==1.4.0"
```

### 6. Other dependencies

```bash
uv pip install \
  "spconv-cu120" \
  "numba==0.58.1" \
  "nuscenes-devkit==1.1.11" \
  "plyfile==1.0.3" \
  "trimesh==4.0.5" \
  "networkx==3.1" \
  "pandas==2.0.3" \
  "scikit-image==0.21.0" \
  "yapf==0.40.1" \
  "lyft-dataset-sdk==0.0.8" \
  "motmetrics==1.4.0"

# Re-pin numpy since mmdet3d installation may upgrade it
uv pip install "numpy==1.24.4" --reinstall

# For reading .laz LiDAR files (custom dataset support)
uv pip install "laspy[lazrs]"
```

### 7. Verification

```bash
python -c "
import torch, numpy, mmcv, mmdet, mmdet3d, mmengine, spconv
from mmcv.ops import Voxelization
print('torch    ', torch.__version__)
print('numpy    ', numpy.__version__)
print('mmengine ', mmengine.__version__)
print('mmcv     ', mmcv.__version__)
print('mmdet    ', mmdet.__version__)
print('mmdet3d  ', mmdet3d.__version__)
print('cuda cap ', torch.cuda.get_device_capability(0))
print('Voxelization OK')
"
```

Expected output:

```
torch     2.2.2+cu121
numpy     1.24.4
mmengine  0.10.4
mmcv      2.1.0
mmdet     3.2.0
mmdet3d   1.4.0
cuda cap  (9, 0)
Voxelization OK
```

### 8. Compile FocalFormer3D custom CUDA ops

FocalFormer3D has two repo-local CUDA extensions (`bev_pool`, `locatt_ops`). They are
JIT-compiled on first import by `torch.utils.cpp_extension.load`. One header fix is
needed for PyTorch 2.x compatibility.

```bash
cd ~/FocalFormer3D

# Patch: at::cuda::getCurrentCUDAStream() needs explicit include in PyTorch 2.x
for f in projects/mmdet3d_plugin/models/utils/ops/locatt_ops/similar.cu \
         projects/mmdet3d_plugin/models/utils/ops/locatt_ops/weighting.cu; do
  grep -q "ATen/cuda/CUDAContext.h" "$f" || \
    sed -i '1i #include <ATen/cuda/CUDAContext.h>' "$f"
done

# Verify ops compile — bypasses plugin __init__.py which has unported imports
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
export FORCE_CUDA=1

python -c "
import sys, importlib.util
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
bp = load('bp', 'projects/mmdet3d_plugin/models/utils/ops/bev_pool/__init__.py')
la = load('la', 'projects/mmdet3d_plugin/models/utils/ops/locatt_ops/__init__.py')
print('bev_pool_ext OK, localattention OK')
"
```

First run takes ~2–3 minutes (compiling .cu files with nvcc for 4 arches). Subsequent
runs are instant because `.so` files are cached in the ops directories.

---

## Pitfalls encountered (so future-you doesn't repeat them)

### 1. pip + mim = half-installed packages
`pip install mmcv` failed because newer `setuptools` (70+) removed `pkg_resources`,
breaking mmcv 2.1.0's sdist build. Multiple retries produced ghost `.dist-info`
directories with no `METADATA` files, poisoning the env for subsequent tools.
**Fix**: use uv, which fails fast and cleanly on bad state, and pin `setuptools<70`
before any source build.

### 2. NumPy 2.x silent compatibility break
Several deps (mmdet3d, openxlab) pull NumPy 2.x by default. PyTorch 2.2 was compiled
against NumPy 1.x; it imports but C-extensions silently miscompute.
**Fix**: pin `numpy==1.24.4` in the first resolve and re-pin after the MMLab stack
with `--reinstall`.

### 3. mmcv prebuilt wheel URL mismatch
`mim install mmcv==2.1.0` pulled sdist rather than wheel because the OpenMMLab index
didn't have an exact match for `torch2.2.2+cu121`. Source build is the reliable path.

### 4. nvcc architecture flags
JIT compilation defaults to the compute capability of the current device. On H200
this is sm_90, which old PyTorch versions don't support. The env vars
`TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"` and `FORCE_CUDA=1` need to be set **before**
any mmcv source build or JIT op compile. Put them in your shell rc so they persist.

### 5. Plugin imports break before CUDA ops compile
`from projects.mmdet3d_plugin.models.utils.ops.bev_pool import bev_pool_ext` triggers
`projects/mmdet3d_plugin/__init__.py`, which imports modules with unported mmdet3d 0.17
APIs, failing before the CUDA ops get a chance to build. Import by file path instead
(see step 8) for the standalone verification.

---

## Shell rc additions (recommended)

```bash
# Add to ~/.bashrc or equivalent
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
export FORCE_CUDA=1
export MMCV_WITH_OPS=1
```

---

## What is NOT yet done

Environment is complete but **the FocalFormer3D plugin code itself has not been ported**
from mmdet3d 0.17 API to mmdet3d 1.4 API. See `PORTING_INSTRUCTIONS.md` for that work.

The following fails as expected until the port is done:

```bash
python -c "from projects.mmdet3d_plugin import *"
# ModuleNotFoundError: No module named 'mmdet3d.models.builder'
```

That module was removed in mmdet3d 1.x (replaced by `mmdet3d.registry`). The port
migrates ~6 files in `projects/mmdet3d_plugin/` to the new API.
