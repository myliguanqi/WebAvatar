#!/usr/bin/env bash
# Step 00: Setup GPU server / Colab A100 environment for HumanOrbit + Google GNM v4 + gsplat
# Usage:
#   bash scripts/00_setup_env.sh                     # Full install + download Wan2.1/HumanOrbit weights
#   bash scripts/00_setup_env.sh --skip-orbit-models # Skip 77GB Wan2.1 download (use your own 360 video)

set -euo pipefail

WORK_DIR="${WORK_DIR:-/content/work}"
SKIP_ORBIT_MODELS=0
for arg in "$@"; do
  case "$arg" in
    --skip-orbit-models) SKIP_ORBIT_MODELS=1 ;;
  esac
done

echo "=== [00] SETUP WORKSPACE: $WORK_DIR ==="
mkdir -p "$WORK_DIR/input" "$WORK_DIR/expr_refs" "$WORK_DIR/outputs"
cd "$WORK_DIR"

echo "=== [00] CLONE HUMANORBIT & GOOGLE GNM ==="
[ -d HumanOrbit ] || git clone --depth 1 https://github.com/otiek/HumanOrbit.git
[ -d GNM ] || git clone --depth 1 https://github.com/google/GNM.git

echo "=== [00] INSTALL PYTHON PACKAGES (preserving system CUDA PyTorch & core scientific stack) ==="
pip install -q --no-deps -e "$WORK_DIR/GNM"
python3 -c "import cv2" 2>/dev/null || pip install -q opencv-python-headless
python3 -c "import einops, transformers, accelerate, huggingface_hub, tqdm, scipy, PIL" 2>/dev/null || \
  pip install -q scipy pillow einops tqdm huggingface_hub transformers accelerate
pip install -q \
  etils immutabledict importlib_resources jaxtyping opt-einsum rtree trimesh \
  "typeguard==2.13.3" chex mediapy optax pygltflib \
  ftfy safetensors sentencepiece protobuf modelscope imageio-ffmpeg \
  rembg onnxruntime pycolmap gdown hydra-core iopath omegaconf kornia timm
pip install -q ai-edge-litert || echo "[WARN] ai-edge-litert skipped; will fallback to tf.lite"
pip install -q --no-deps sam2 || echo "[WARN] sam2 install failed"
pip install -q gsplat

echo "=== [00] PATCH DIFFSYNTH FOR TRANSFORMERS 5.x ==="
python3 - << EOF
import glob
for p in glob.glob("$WORK_DIR/HumanOrbit/DiffSynth-Studio/diffsynth/**/*.py", recursive=True):
    s = open(p).read()
    ns = s.replace(
        "from transformers.modeling_utils import PretrainedConfig, PreTrainedModel",
        "from transformers import PretrainedConfig, PreTrainedModel",
    ).replace(
        "from transformers.modeling_utils import PretrainedConfig",
        "from transformers import PretrainedConfig",
    )
    if ns != s:
        open(p, "w").write(ns)
        print("Patched:", p)
EOF

if [ "$SKIP_ORBIT_MODELS" -eq 0 ]; then
  echo "=== [00] DOWNLOAD HUMANORBIT / WAN2.1 / LIGHTX2V / SAM2 WEIGHTS ==="
  cd "$WORK_DIR/HumanOrbit/DiffSynth-Studio"
  mkdir -p checkpoints Wan2.1-I2V-14B-480P

  python3 - << EOF
from huggingface_hub import snapshot_download, hf_hub_download
print("Downloading Wan-AI/Wan2.1-I2V-14B-480P...")
snapshot_download(
    repo_id="Wan-AI/Wan2.1-I2V-14B-480P",
    local_dir="$WORK_DIR/HumanOrbit/DiffSynth-Studio/Wan2.1-I2V-14B-480P",
    ignore_patterns=["*.md", "examples/*", "assets/*"],
)
print("Downloading LightX2V 4-step distill LoRA...")
hf_hub_download(
    repo_id="lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v",
    filename="loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors",
    local_dir="$WORK_DIR/HumanOrbit/DiffSynth-Studio/checkpoints_tmp",
)
EOF
  cp -f "$WORK_DIR/HumanOrbit/DiffSynth-Studio/checkpoints_tmp/loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors" \
        "$WORK_DIR/HumanOrbit/DiffSynth-Studio/checkpoints/"

  gdown --folder "https://drive.google.com/drive/folders/1sDYQLUXDkXWwuGgNGcnH0jfcfxkVKZ8u" \
        -O "$WORK_DIR/HumanOrbit/DiffSynth-Studio/checkpoints/" --remaining-ok || true

  wget -q -nc -O "$WORK_DIR/HumanOrbit/DiffSynth-Studio/checkpoints/sam2.1_hiera_tiny.pt" \
       https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
fi

echo "=== [00] VERIFY IMPORTS ==="
python3 -c "
import torch
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
for m in ['gnm.shape', 'gnm.prediction', 'gsplat', 'sam2', 'rembg', 'cv2']:
    __import__(m)
    print('  OK:', m)
"
echo "=== [00] SETUP COMPLETE ==="
