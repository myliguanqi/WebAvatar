#!/usr/bin/env bash
# One-Command Universal Pipeline for ANY Brand-New Person Using 12-40 Multi-Angle HD/4K Photos
# (Skips 77GB Wan2.1 480P completely! Works for real iPhone/DSLR photos OR AI multi-angle photos.)
#
# Example (on Colab A100 / L4 / Linux CUDA GPU):
#   bash scripts/run_new_avatar_multiview.sh \
#     --name "Xiaoming" \
#     --photos-dir /content/work/my_photos \
#     --neutral /content/work/my_photos/00_front.jpg \
#     --closed  /content/work/my_photos/expr_closed.jpg \
#     --smile   /content/work/my_photos/expr_smile.jpg \
#     --colab-download

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-/content/work}"
AVATAR_NAME="NewAvatar"
PHOTOS_DIR=""
NEUTRAL_IMG=""
CLOSED_IMG=""
SMILE_IMG=""
MAX_GAUSSIANS=75000
STEPS=5600
SKIP_SETUP=0
COLAB_DL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir)       WORK_DIR="$2"; shift 2 ;;
    --name)           AVATAR_NAME="$2"; shift 2 ;;
    --photos-dir)     PHOTOS_DIR="$2"; shift 2 ;;
    --neutral)        NEUTRAL_IMG="$2"; shift 2 ;;
    --closed)         CLOSED_IMG="$2"; shift 2 ;;
    --smile)          SMILE_IMG="$2"; shift 2 ;;
    --max-gaussians)  MAX_GAUSSIANS="$2"; shift 2 ;;
    --steps)          STEPS="$2"; shift 2 ;;
    --skip-setup)     SKIP_SETUP=1; shift ;;
    --colab-download) COLAB_DL=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [ -z "$PHOTOS_DIR" ] || [ -z "$NEUTRAL_IMG" ]; then
  echo "Usage: bash scripts/run_new_avatar_multiview.sh --name <Name> --photos-dir <dir> --neutral <00_front.jpg> [--closed <expr_closed.jpg>] [--smile <expr_smile.jpg>] [--skip-setup] [--colab-download]"
  exit 1
fi

export WORK_DIR
SUBJECT="portrait_neutral"
AVATAR_LOWER="$(printf '%s' "$AVATAR_NAME" | tr '[:upper:]' '[:lower:]' | tr ' ' '_')"

if [ "$SKIP_SETUP" -eq 0 ] && ! python3 -c "import gnm.shape, gsplat, rembg" 2>/dev/null; then
  echo "=== [NEW-MV] Installing GPU dependencies (skipping 77GB Wan2.1) ==="
  bash "$SCRIPT_DIR/00_setup_env.sh" --skip-orbit-models
fi

mkdir -p "$WORK_DIR/input" "$WORK_DIR/expr_refs" "$WORK_DIR/outputs/$SUBJECT/orbit/images_segmented" "$WORK_DIR/outputs/$SUBJECT/orbit/masks"
rm -f "$WORK_DIR/outputs/$SUBJECT/orbit/images_segmented/"* "$WORK_DIR/outputs/$SUBJECT/orbit/masks/"* "$WORK_DIR/outputs/$SUBJECT/gnm_fitted.npz" "$WORK_DIR/outputs/$SUBJECT/vggt_cameras.npz"
rm -rf "$WORK_DIR/outputs/$SUBJECT/orbit_2x" "$WORK_DIR/outputs/$SUBJECT/mv_2k_aligned" "$WORK_DIR/hd4k"

[ "$NEUTRAL_IMG" != "$WORK_DIR/input/${SUBJECT}.jpg" ] && cp -f "$NEUTRAL_IMG" "$WORK_DIR/input/${SUBJECT}.jpg"
if [ -n "$CLOSED_IMG" ] && [ -f "$CLOSED_IMG" ]; then
  [ "$CLOSED_IMG" != "$WORK_DIR/expr_refs/portrait_eyes_closed.jpg" ] && cp -f "$CLOSED_IMG" "$WORK_DIR/expr_refs/portrait_eyes_closed.jpg"
else
  rm -f "$WORK_DIR/expr_refs/portrait_eyes_closed.jpg"
fi
if [ -n "$SMILE_IMG" ] && [ -f "$SMILE_IMG" ]; then
  [ "$SMILE_IMG" != "$WORK_DIR/expr_refs/portrait_smile_open.jpg" ] && cp -f "$SMILE_IMG" "$WORK_DIR/expr_refs/portrait_smile_open.jpg"
else
  rm -f "$WORK_DIR/expr_refs/portrait_smile_open.jpg"
fi

echo "=== [NEW-MV] Segmenting & framing multi-angle photos from $PHOTOS_DIR ==="
PYTHONUNBUFFERED=1 python3 -u - "$WORK_DIR" "$SUBJECT" "$PHOTOS_DIR" "$NEUTRAL_IMG" "$CLOSED_IMG" "$SMILE_IMG" <<'PYEOF'
import glob, os, sys, cv2, numpy as np
work_dir, subj, photos_dir, neutral_p, closed_p, smile_p = sys.argv[1:7]
sys.path.insert(0, os.path.join(work_dir, "HumanOrbit", "DiffSynth-Studio"))
from image_utils import compute_initial_mask, preprocess_image
from rembg import new_session, remove

out_img = os.path.join(work_dir, "outputs", subj, "orbit", "images_segmented")
out_mk  = os.path.join(work_dir, "outputs", subj, "orbit", "masks")
exclude = {os.path.realpath(p) for p in (neutral_p, closed_p, smile_p) if p and os.path.exists(p)}

cands = []
for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
    cands.extend(glob.glob(os.path.join(photos_dir, ext)))
other_imgs = []
for p in sorted(set(cands)):
    bn = os.path.basename(p).lower()
    if os.path.realpath(p) in exclude:
        continue
    if any(k in bn for k in ("closed", "blink", "smile", "open_mouth")):
        continue
    other_imgs.append(p)

all_imgs = [neutral_p] + other_imgs
print(f"Found {len(all_imgs)} multi-angle photos (frame 0 = {os.path.basename(neutral_p)})")
assert len(all_imgs) >= 6, f"Need at least 6 multi-angle photos (recommended 12-36), got {len(all_imgs)}"

def norm_u8(m):
    m = np.asarray(m)
    if m.ndim == 3: m = m[..., 0]
    return ((m > 0).astype(np.uint8) * 255) if m.max() <= 1 else m.astype(np.uint8)

def align_hd(bgr, mask_u8, out_w, out_h):
    """Exact HumanOrbit bottom-aligned framing directly from full-res photo (zero downscale blur)."""
    mk = norm_u8(mask_u8)
    if mk.shape[:2] != bgr.shape[:2]:
        mk = cv2.resize(mk, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    ys, xs = np.where(mk > 127)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    px, py = int(round(bw * 0.08)), int(round(bh * 0.08))
    im_p = cv2.copyMakeBorder(bgr, py, py, px, px, cv2.BORDER_CONSTANT, value=(127, 127, 127))
    mk_p = cv2.copyMakeBorder(mk,  py, py, px, px, cv2.BORDER_CONSTANT, value=0)
    im_c = im_p[y0 : y1 + 2 * py + 1, x0 : x1 + 2 * px + 1]
    mk_c = mk_p[y0 : y1 + 2 * py + 1, x0 : x1 + 2 * px + 1]
    ys2, xs2 = np.where(mk_c > 127)
    pw, ph = xs2.max() - xs2.min() + 1, ys2.max() - ys2.min() + 1
    sc = min((out_h * 0.92) / ph, (out_w * 0.88) / pw)
    nw, nh = max(1, int(round(im_c.shape[1] * sc))), max(1, int(round(im_c.shape[0] * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LANCZOS4
    im_r = cv2.resize(im_c, (nw, nh), interpolation=interp)
    mk_r = cv2.resize(mk_c, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ys3, xs3 = np.where(mk_r > 127)
    fx0, fx1, fy1 = xs3.min(), xs3.max(), ys3.max()
    paste_x = int(round((out_w - 1) * 0.5 - (fx0 + fx1) * 0.5))
    paste_y = int(round((out_h - 1) - fy1))
    out_im = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    out_mk = np.zeros((out_h, out_w), dtype=np.uint8)
    sx0, sy0 = max(0, -paste_x), max(0, -paste_y)
    dx0, dy0 = max(0, paste_x), max(0, paste_y)
    cw, ch = min(nw - sx0, out_w - dx0), min(nh - sy0, out_h - dy0)
    out_im[dy0 : dy0 + ch, dx0 : dx0 + cw] = im_r[sy0 : sy0 + ch, sx0 : sx0 + cw]
    out_mk[dy0 : dy0 + ch, dx0 : dx0 + cw] = mk_r[sy0 : sy0 + ch, sx0 : sx0 + cw]
    return out_im, out_mk

sess = new_session("birefnet-general")
bgr0 = cv2.imread(all_imgs[0])
assert bgr0 is not None, f"Cannot read {all_imgs[0]}"
mk0 = compute_initial_mask(bgr0, sess)
ref_im0, _ = preprocess_image(bgr0, mk0, vertical_align="bottom", bottom_margin=0)
H_ref, W_ref = ref_im0.shape[:2]
# Use crisp native 2x canvas (e.g. ~1312x1216) when source photos are HD/4K!
scale_hd = 2.0 if max(bgr0.shape[:2]) >= 1000 else 1.0
W0, H0 = int(round(W_ref * scale_hd)), int(round(H_ref * scale_hd))

for i, p in enumerate(all_imgs):
    bgr = cv2.imread(p)
    if bgr is None:
        print(f"  [WARN] Skipping unreadable image: {p}")
        continue
    mk_init = mk0 if i == 0 else compute_initial_mask(bgr, sess)
    prep_im, prep_mk = align_hd(bgr, mk_init, W0, H0)
    fg = (prep_mk > 127)[..., None]
    cv2.imwrite(os.path.join(out_img, f"{i:04d}.jpg"), np.where(fg, prep_im, 255), [cv2.IMWRITE_JPEG_QUALITY, 96])
    cv2.imwrite(os.path.join(out_mk, f"{i:04d}.png"), prep_mk)
    if i == 0 or (i + 1) % 5 == 0 or i == len(all_imgs) - 1:
        print(f"  Segmented {i + 1}/{len(all_imgs)} ({W0}x{H0})")
PYEOF

echo "=== [NEW-MV] Step 02: VGGT-1B 3D Camera Recovery ==="
PYTHONUNBUFFERED=1 python3 -u "$SCRIPT_DIR/02_vggt_cameras.py" --work_dir "$WORK_DIR" --subject "$SUBJECT"

echo "=== [NEW-MV] Step 03: GNM v4 Multi-View Head + Expression Fitting ==="
PYTHONUNBUFFERED=1 python3 -u "$SCRIPT_DIR/03_fit_gnm_v4.py" --work_dir "$WORK_DIR" --subject "$SUBJECT"

echo "=== [NEW-MV] Step 04: Export GNM v4 Base Rig & 16 OpenXR Blendshapes ==="
PYTHONUNBUFFERED=1 python3 -u "$SCRIPT_DIR/04_export_base_rig.py" --work_dir "$WORK_DIR" --subject "$SUBJECT" --avatar_name "$AVATAR_NAME"

echo "=== [NEW-MV] Step 01b: Super-Resolve Inputs (4K Frontal + 2K Views) ==="
PYTHONUNBUFFERED=1 python3 -u "$SCRIPT_DIR/01b_superres_inputs.py" --work_dir "$WORK_DIR" --subject "$SUBJECT"

echo "=== [NEW-MV] Step 05: Bake 4K PBR Skin, Normal, Roughness & Expression UV Maps ==="
PYTHONUNBUFFERED=1 python3 -u "$SCRIPT_DIR/05_bake_uv_textures.py" --work_dir "$WORK_DIR" --subject "$SUBJECT" --skin_res 4096

echo "=== [NEW-MV] Step 06: Train SH-1 Glossy Hair 3DGS & Package Zip ==="
DL_FLAG=""
[ "$COLAB_DL" -eq 1 ] && DL_FLAG="--colab_download"
OUT_ZIP="$WORK_DIR/${AVATAR_LOWER}_export_4k_hair.zip"
PYTHONUNBUFFERED=1 python3 -u "$SCRIPT_DIR/06_train_hybrid_3dgs.py" \
  --work_dir "$WORK_DIR" \
  --subject "$SUBJECT" \
  --avatar_name "$AVATAR_NAME" \
  --steps "$STEPS" \
  --max_gaussians "$MAX_GAUSSIANS" \
  --out_zip "$OUT_ZIP" \
  $DL_FLAG

echo "=== [NEW-MV] ALL DONE! Exported: $OUT_ZIP ==="
ls -lh "$OUT_ZIP"
