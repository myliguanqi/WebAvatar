#!/usr/bin/env bash
# Multi-Angle 2K/4K High-Res Hair Reconstruction Runner (skips blurry 480P Wan2.1!)
set -euo pipefail

WORK_DIR="${WORK_DIR:-/content/work}"
SUBJECT="${SUBJECT:-portrait_neutral}"
AVATAR_NAME="${AVATAR_NAME:-Clara}"
SCRIPT_DIR="$WORK_DIR/scripts"

echo "=== [MV-4K] WORK_DIR=$WORK_DIR | SUBJECT=$SUBJECT | AVATAR=$AVATAR_NAME ==="

# If runtime reset and GNM/gsplat are not installed, install lightweight deps (skip 77GB Wan2.1!)
if ! python3 -c "import gnm.shape, gsplat, rembg" 2>/dev/null; then
  echo "=== [MV-4K] Installing dependencies (skipping 77GB Wan2.1) ==="
  WORK_DIR="$WORK_DIR" bash "$SCRIPT_DIR/00_setup_env.sh" --skip-orbit-models
fi

# If gnm_fitted.npz is missing (fresh Colab runtime), run VGGT + GNM fit directly on mv_4k images!
if [ ! -f "$WORK_DIR/outputs/$SUBJECT/gnm_fitted.npz" ]; then
  echo "=== [MV-4K] Fresh runtime detected: preparing exact-framed orbit folder from mv_4k portraits for VGGT + GNM v4 fit ==="
  python3 - <<PYEOF
import glob, os, sys, cv2, numpy as np
work_dir = "$WORK_DIR"
subj = "$SUBJECT"
sys.path.insert(0, os.path.join(work_dir, "HumanOrbit", "DiffSynth-Studio"))
from image_utils import compute_initial_mask, preprocess_image
from rembg import new_session, remove

mv_dir = os.path.join(work_dir, "mv_4k")
out_img = os.path.join(work_dir, "outputs", subj, "orbit", "images_segmented")
out_mk = os.path.join(work_dir, "outputs", subj, "orbit", "masks")
os.makedirs(out_img, exist_ok=True); os.makedirs(out_mk, exist_ok=True)
imgs = sorted(glob.glob(os.path.join(mv_dir, "v*.jpg")))
sess = new_session("birefnet-general")

def norm_u8(m):
    m = np.asarray(m)
    if m.ndim == 3: m = m[..., 0]
    return ((m > 0).astype(np.uint8) * 255) if m.max() <= 1 else m.astype(np.uint8)

# Frame 0 MUST match HumanOrbit's preprocess_image framing so K0_hd aligns identically with 03/05/06!
bgr0 = cv2.imread(imgs[0])
mk0 = compute_initial_mask(bgr0, sess)
prep_im0, prep_mk0 = preprocess_image(bgr0, mk0, vertical_align="bottom", bottom_margin=0)
prep_mk0 = norm_u8(prep_mk0)
H0, W0 = prep_im0.shape[:2]
m0_bin = (prep_mk0 > 127)[..., None]
cv2.imwrite(os.path.join(out_img, "0000.jpg"), np.where(m0_bin, prep_im0, 255), [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(os.path.join(out_mk, "0000.png"), prep_mk0)

for i, p in enumerate(imgs[1:], start=1):
    bgr = cv2.imread(p)
    mk_init = compute_initial_mask(bgr, sess)
    prep_im, prep_mk = preprocess_image(bgr, mk_init, vertical_align="bottom", bottom_margin=0)
    prep_mk = norm_u8(prep_mk)
    if prep_im.shape[:2] != (H0, W0):
        prep_im = cv2.resize(prep_im, (W0, H0), interpolation=cv2.INTER_AREA)
        prep_mk = cv2.resize(prep_mk, (W0, H0), interpolation=cv2.INTER_NEAREST)
    fg = (prep_mk > 127)[..., None]
    cv2.imwrite(os.path.join(out_img, f"{i:04d}.jpg"), np.where(fg, prep_im, 255), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(os.path.join(out_mk, f"{i:04d}.png"), prep_mk)
print(f"Prepared {len(imgs)} exact-framed segmented frames ({W0}x{H0}) for VGGT + GNM v4 fit")
PYEOF
  python3 "$SCRIPT_DIR/02_vggt_cameras.py" --work_dir "$WORK_DIR" --subject "$SUBJECT"
  python3 "$SCRIPT_DIR/03_fit_gnm_v4.py"   --work_dir "$WORK_DIR" --subject "$SUBJECT"
  python3 "$SCRIPT_DIR/04_export_base_rig.py" --work_dir "$WORK_DIR" --subject "$SUBJECT" --avatar_name "$AVATAR_NAME"
fi

# Ensure 4K frontal neutral portrait exists if not already super-resolved (skip slow orbit_2x on fresh MV run)
if [ ! -f "$WORK_DIR/hd4k/portrait_neutral_4k.png" ] && [ -f "$SCRIPT_DIR/01b_superres_inputs.py" ]; then
  python3 "$SCRIPT_DIR/01b_superres_inputs.py" --work_dir "$WORK_DIR" --subject "$SUBJECT"
fi

# Step 02b: 2x SR + BiRefNet matting + sub-pixel 6-DOF differentiable camera alignment
python3 "$SCRIPT_DIR/02b_align_multiview_cameras.py" \
  --work_dir "$WORK_DIR" \
  --subject "$SUBJECT" \
  --mv_dir "$WORK_DIR/mv_4k" \
  --target_res 2048

# Step 05: Winner-Take-Most 4K UV Albedo + 4K Hair/Pore Normal Map Baking from aligned 2K multi-angle views
python3 "$SCRIPT_DIR/05_bake_uv_textures.py" \
  --work_dir "$WORK_DIR" \
  --subject "$SUBJECT" \
  --skin_res 4096

# Step 06: 100K Fine-Strand SH-1 Hair 3DGS Training @ native 2048x2048 on all aligned multi-angle views
python3 "$SCRIPT_DIR/06_train_hybrid_3dgs.py" \
  --work_dir "$WORK_DIR" \
  --subject "$SUBJECT" \
  --avatar_name "$AVATAR_NAME" \
  --steps 5800 \
  --max_gaussians 100000 \
  --out_zip "$WORK_DIR/clara_export_mv4k_hair.zip"

echo "=== [MV-4K] ALL DONE! Exported: $WORK_DIR/clara_export_mv4k_hair.zip ==="
ls -lh "$WORK_DIR/clara_export_mv4k_hair.zip" "$WORK_DIR/outputs/$SUBJECT/mv_2k_aligned/mv_alignment_check.jpg"
