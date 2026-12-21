#!/usr/bin/env python3
"""
Step 08: Repair both Left (+X) and Right (-X) ears (back, helix rim, lobe, concha,
normal map, and roughness/SSS map) in public/assets/.

Root cause:
  - v05_left135.jpg is missing on disk, and v07_back180 / v11_top_back projected dark
    brown hair across ~41.5% of both ear pinnae in tex_skin_neutral.jpg.
  - Both front ear conchas also have a dark crescent sliver.
  - Because the back-of-ear pixels were dark, tex_skin_normal.jpg and
    tex_skin_roughness.jpg misclassified them as hair instead of skin cartilage.

Fix:
  1. One-time idempotent backup to avatars_backup/before_fine_hair/.
  2. Rasterize 4K UV G-buffer (pos_skin, nrm_skin, val_skin).
  3. Build an accurate 3D ear pinna mask (front, rim, lobe, back) per side.
  4. Project v06_right135.jpg onto Right (-X) ear back & horizontally flipped
     v06_right135.jpg (using v05_left135 camera) onto Left (+X) ear back with
     strict Z-buffer visibility + skin-color gating.
  5. LAB color-match projected ear-back pixels to each ear's clean front skin.
  6. Push-pull / Telea-inpaint remaining uncovered or dark hair-contaminated ear
     pixels (including the front concha sliver, excluding only the tiny real ear
     canal opening), then apply subtle anatomical warm retroauricular crease AO.
  7. Re-synthesize 4K tex_skin_normal.jpg and 2K tex_skin_roughness.jpg with
     is_skin=1, hair_matte=0, smooth cartilage roughness, and elevated SSS on ears.
  8. Save diagnostic ear comparison PNG to scratch/ear_fix_diag.png.
"""

import argparse
import json
import os
import shutil
import time
import cv2
import numpy as np
from scipy.spatial import cKDTree


def backup_once(assets_dir, backup_dir):
    os.makedirs(backup_dir, exist_ok=True)
    for fn in [
        "tex_skin_neutral.jpg",
        "tex_skin_normal.jpg",
        "tex_skin_roughness.jpg",
    ]:
        src = os.path.join(assets_dir, fn)
        dst = os.path.join(backup_dir, fn)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"  [backup] Saved {fn} -> {dst}")


def load_bundle(assets_dir):
    with open(os.path.join(assets_dir, "avatar_meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(assets_dir, "avatar_bundle.bin"), "rb") as f:
        buf = f.read()

    def load_arr(name):
        info = meta["layout"][name]
        dt = np.dtype(info["dtype"])
        return (
            np.frombuffer(buf, dtype=dt, count=info["byteLength"] // dt.itemsize, offset=info["offset"])
            .reshape(info["shape"])
            .copy()
        )

    arrays = {k: load_arr(k) for k in meta["layout"].keys()}
    return meta, arrays


def compute_vertex_normals(verts, tris):
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    nlen = np.linalg.norm(vn, axis=-1, keepdims=True)
    return (vn / np.maximum(nlen, 1e-8)).astype(np.float32)


def rasterize_uv_gbuffer(verts, vnorms, uv_to_gnm, uv_coords, uv_skin, S=4096):
    t0 = time.time()
    tri_id = np.full((S, S), -1, dtype=np.int32)
    uv_px = uv_coords * (S - 1)
    tri_uv = uv_px[uv_skin]

    pts_int = np.round(tri_uv).astype(np.int32)
    for i in range(len(uv_skin)):
        cv2.fillConvexPoly(tri_id, pts_int[i], int(i))

    valid = tri_id >= 0
    vy, vx = np.where(valid)
    tids = tri_id[vy, vx]

    p0, p1, p2 = tri_uv[tids, 0], tri_uv[tids, 1], tri_uv[tids, 2]
    v0x, v0y = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
    v1x, v1y = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
    v2x, v2y = vx.astype(np.float32) - p0[:, 0], vy.astype(np.float32) - p0[:, 1]
    denom = v0x * v1y - v1x * v0y
    inv_d = np.where(np.abs(denom) > 1e-8, 1.0 / np.where(np.abs(denom) > 1e-8, denom, 1.0), 0.0)
    w1 = np.clip((v2x * v1y - v1x * v2y) * inv_d, 0.0, 1.0)
    w2 = np.clip((v0x * v2y - v2x * v0y) * inv_d, 0.0, 1.0)
    w0 = np.clip(1.0 - w1 - w2, 0.0, 1.0)
    ws = np.maximum(w0 + w1 + w2, 1e-8)
    w0 /= ws; w1 /= ws; w2 /= ws

    g0 = uv_to_gnm[uv_skin[tids, 0]]
    g1 = uv_to_gnm[uv_skin[tids, 1]]
    g2 = uv_to_gnm[uv_skin[tids, 2]]

    pos_pts = verts[g0] * w0[:, None] + verts[g1] * w1[:, None] + verts[g2] * w2[:, None]
    nrm_pts = vnorms[g0] * w0[:, None] + vnorms[g1] * w1[:, None] + vnorms[g2] * w2[:, None]
    nrm_pts /= np.maximum(np.linalg.norm(nrm_pts, axis=-1, keepdims=True), 1e-8)

    pos_map = np.zeros((S, S, 3), dtype=np.float32)
    nrm_map = np.zeros((S, S, 3), dtype=np.float32)
    pos_map[vy, vx] = pos_pts
    nrm_map[vy, vx] = nrm_pts
    print(f"  [gbuf] Rasterized {S}x{S} UV G-buffer ({valid.sum()} px) in {time.time() - t0:.2f}s")
    return pos_map, nrm_map, valid


def compute_fg_mask(im_bgr):
    im_f = im_bgr.astype(np.float32)
    corners = np.concatenate([im_f[:24, :24].reshape(-1, 3), im_f[:24, -24:].reshape(-1, 3)], axis=0)
    bg_bgr = np.median(corners, axis=0)
    dist = np.linalg.norm(im_f - bg_bgr[None, None, :], axis=-1)
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    is_bg_cand = (dist < 14.0) & (grad < 22.0)

    _, labels = cv2.connectedComponents(is_bg_cand.astype(np.uint8) * 255, connectivity=4)
    border_labels = set(np.unique(labels[0, :])) | set(np.unique(labels[:, 0])) | set(np.unique(labels[:, -1]))
    border_labels.discard(0)
    fg = (~np.isin(labels, list(border_labels))).astype(np.uint8) * 255
    fg = cv2.erode(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return (fg > 127).astype(np.float32)


def render_exact_zbuffer(verts, tris, E, K, W, H):
    R, t = E[:3, :3], E[:3, 3]
    pc = verts @ R.T + t[None, :]
    z = pc[:, 2]
    u = K[0, 0] * (pc[:, 0] / np.maximum(z, 1e-4)) + K[0, 2]
    v = K[1, 1] * (pc[:, 1] / np.maximum(z, 1e-4)) + K[1, 2]

    z_tri = z[tris]
    v_idx = np.where(z_tri.min(axis=1) > 0.05)[0]
    order = v_idx[np.argsort(-z_tri[v_idx].mean(axis=1))]

    tri_id = np.full((H, W), -1, dtype=np.int32)
    tri_pts = np.stack([u[tris], v[tris]], axis=-1)
    pts_int = np.round(tri_pts).astype(np.int32)
    for tid in order:
        cv2.fillConvexPoly(tri_id, pts_int[tid], int(tid))

    zbuf = np.full((H, W), 1e9, dtype=np.float32)
    hy, hx = np.where(tri_id >= 0)
    tids = tri_id[hy, hx]
    q0, q1, q2 = tri_pts[tids, 0], tri_pts[tids, 1], tri_pts[tids, 2]
    v0x, v0y = q1[:, 0] - q0[:, 0], q1[:, 1] - q0[:, 1]
    v1x, v1y = q2[:, 0] - q0[:, 0], q2[:, 1] - q0[:, 1]
    v2x, v2y = hx.astype(np.float32) - q0[:, 0], hy.astype(np.float32) - q0[:, 1]
    denom = v0x * v1y - v1x * v0y
    inv_d = np.where(np.abs(denom) > 1e-8, 1.0 / np.where(np.abs(denom) > 1e-8, denom, 1.0), 0.0)
    w1 = np.clip((v2x * v1y - v1x * v2y) * inv_d, 0.0, 1.0)
    w2 = np.clip((v0x * v2y - v2x * v0y) * inv_d, 0.0, 1.0)
    w0 = np.clip(1.0 - w1 - w2, 0.0, 1.0)
    ws = np.maximum(w0 + w1 + w2, 1e-8)
    w0 /= ws; w1 /= ws; w2 /= ws
    zbuf[hy, hx] = z[tris[tids, 0]] * w0 + z[tris[tids, 1]] * w1 + z[tris[tids, 2]] * w2
    return zbuf


def project_ear_view(pos_map, nrm_map, target_mask, verts, tris, im_rgb, fg_mask, E, K, z_tol=0.0038):
    H_im, W_im = im_rgb.shape[:2]
    zbuf = render_exact_zbuffer(verts, tris, E, K, W_im, H_im)
    R, t = E[:3, :3], E[:3, 3]
    cam_pos = -R.T @ t

    vy, vx = np.where(target_mask)
    pts, nrm = pos_map[vy, vx], nrm_map[vy, vx]
    vdir = cam_pos[None, :] - pts
    vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-7)
    cos_ang = np.sum(nrm * vdir, axis=-1)

    pc = pts @ R.T + t[None, :]
    z = pc[:, 2]
    u = K[0, 0] * (pc[:, 0] / np.maximum(z, 1e-4)) + K[0, 2]
    v = K[1, 1] * (pc[:, 1] / np.maximum(z, 1e-4)) + K[1, 2]

    in_b = (z > 0.05) & (u >= 1.5) & (u < W_im - 2.5) & (v >= 1.5) & (v < H_im - 2.5) & (cos_ang > 0.14)
    H_roi, W_roi = pos_map.shape[:2]
    out_rgb = np.zeros((H_roi, W_roi, 3), dtype=np.float32)
    out_w = np.zeros((H_roi, W_roi), dtype=np.float32)
    if not in_b.any():
        return out_rgb, out_w

    idx = np.where(in_b)[0]
    ux_r = np.round(u[idx]).astype(np.int32)
    vy_r = np.round(v[idx]).astype(np.int32)
    vis = (z[idx] <= zbuf[vy_r, ux_r] + z_tol) & (fg_mask[vy_r, ux_r] > 0.5)
    idx = idx[vis]
    if len(idx) == 0:
        return out_rgb, out_w

    N = len(idx)
    W_blk = 2048
    H_blk = (N + W_blk - 1) // W_blk
    pad = H_blk * W_blk - N
    ux_f = u[idx].astype(np.float32)
    vy_f = v[idx].astype(np.float32)
    if pad > 0:
        ux_f = np.pad(ux_f, (0, pad), mode="edge")
        vy_f = np.pad(vy_f, (0, pad), mode="edge")
    sampled = cv2.remap(
        im_rgb, ux_f.reshape(H_blk, W_blk), vy_f.reshape(H_blk, W_blk),
        interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
    )
    sampled = np.clip(sampled.reshape(-1, 3)[:N], 0.0, 1.0)

    # Strict skin-color filter: reject dark brown hair overhang!
    lum = 0.299 * sampled[:, 0] + 0.587 * sampled[:, 1] + 0.114 * sampled[:, 2]
    is_skin_px = (sampled[:, 0] > 0.34) & ((sampled[:, 0] - sampled[:, 2]) > 0.065) & (lum > 0.25)
    # Also reject overly dark/shadowed hair-edge fringes
    r_g = sampled[:, 0] - sampled[:, 1]
    is_skin_px = is_skin_px & (r_g > 0.04)

    ok_idx = idx[is_skin_px]
    ok_rgb = sampled[is_skin_px]
    if len(ok_idx) > 0:
        out_rgb[vy[ok_idx], vx[ok_idx]] = ok_rgb
        out_w[vy[ok_idx], vx[ok_idx]] = np.maximum(cos_ang[ok_idx], 0.0) ** 3.0
    return out_rgb, out_w


def dilate_uv_border(img_u8, valid_uv, iters=16):
    mask_cur = valid_uv.astype(np.uint8)
    res = img_u8.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        dil = cv2.dilate(mask_cur, kernel)
        ring = (dil > 0) & (mask_cur == 0)
        if not ring.any():
            break
        masked_res = res.astype(np.float32) * mask_cur[..., None].astype(np.float32)
        blur = cv2.boxFilter(masked_res, -1, (3, 3), normalize=False)
        cnt = cv2.boxFilter(mask_cur.astype(np.float32), -1, (3, 3), normalize=False)
        ok = ring & (cnt > 0.5)
        res[ok] = np.clip(blur[ok] / cnt[ok][..., None], 0, 255).astype(np.uint8)
        mask_cur[ok] = 1
    return res


def lab_match_to_ref(src_rgb, src_mask, ref_rgb, ref_mask):
    """Smoothly shift median in LAB space from src_mask to ref_mask (no noisy std scaling)."""
    if src_mask.sum() < 100 or ref_mask.sum() < 100:
        return src_rgb
    src_u8 = np.clip(src_rgb * 255.0, 0, 255).astype(np.uint8)
    ref_u8 = np.clip(ref_rgb * 255.0, 0, 255).astype(np.uint8)
    src_lab = cv2.cvtColor(src_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    s_vals = src_lab[src_mask]
    r_vals = ref_lab[ref_mask]
    out_lab = src_lab.copy()
    for c in range(3):
        sm = np.median(s_vals[:, c])
        rm = np.median(r_vals[:, c])
        # Slightly softer luminance on posterior ear (-4 L*) so it reads naturally recessed behind helix
        target_m = rm - 4.0 if c == 0 else rm
        shift = np.clip(target_m - sm, -32.0, 32.0)
        out_lab[src_mask, c] = np.clip(s_vals[:, c] + shift, 0, 255)

    out_u8 = cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out_u8.astype(np.float32) / 255.0


def push_pull_fill(rgb_crop, valid_crop):
    """Multi-scale normalized Gaussian push-pull inpainting for smooth organic skin fill."""
    acc = rgb_crop * valid_crop[..., None].astype(np.float32)
    w = valid_crop.astype(np.float32)
    out = rgb_crop.copy()
    filled = valid_crop.copy()
    for sigma in [3.0, 8.0, 20.0, 48.0, 110.0]:
        if filled.all():
            break
        num = cv2.GaussianBlur(acc, (0, 0), sigma)
        den = cv2.GaussianBlur(w, (0, 0), sigma)
        ok = (~filled) & (den > 1e-4)
        out[ok] = num[ok] / den[ok][..., None]
        filled[ok] = True
        acc = out * filled[..., None].astype(np.float32)
        w = filled.astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def synthesize_crisp_4k_pbr(tex_skin_u8, pos_skin, valid_skin, ear_pbr_mask, eyeY, out_dir):
    S = tex_skin_u8.shape[0]
    rgb = tex_skin_u8.astype(np.float32) / 255.0
    lum = 0.25 * rgb[..., 0] + 0.62 * rgb[..., 1] + 0.13 * rgb[..., 2]

    lab = cv2.cvtColor(tex_skin_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    da_x = cv2.Sobel(lab[..., 1], cv2.CV_32F, 1, 0, ksize=3)
    da_y = cv2.Sobel(lab[..., 1], cv2.CV_32F, 0, 1, ksize=3)
    db_x = cv2.Sobel(lab[..., 2], cv2.CV_32F, 1, 0, ksize=3)
    db_y = cv2.Sobel(lab[..., 2], cv2.CV_32F, 0, 1, ksize=3)
    chroma_gate = np.exp(-((np.sqrt(da_x ** 2 + da_y ** 2 + db_x ** 2 + db_y ** 2) / 16.0) ** 2))

    b0 = cv2.GaussianBlur(lum, (0, 0), 0.7)
    b1 = cv2.GaussianBlur(lum, (0, 0), 2.2)
    b2 = cv2.GaussianBlur(lum, (0, 0), 6.0)
    b3 = cv2.GaussianBlur(lum, (0, 0), 14.0)

    h_skin = ((b0 - b1) * 1.85 + (b1 - b2) * 1.05 + (b2 - b3) * 0.40) * chroma_gate
    h_hair = (b0 - b1) * 1.65 + (b1 - b2) * 0.85

    is_skin = np.clip((lum - 0.22) / 0.15, 0.0, 1.0)
    # Force smooth skin micro-pore normal across ENTIRE ear pinna (front, rim, and back!)
    is_skin = np.maximum(is_skin, ear_pbr_mask.astype(np.float32))
    is_shirt = np.clip((eyeY - 0.145 - pos_skin[..., 1]) / 0.02, 0.0, 1.0)
    height = (h_skin * is_skin * 1.35 + h_hair * (1.0 - is_skin) * 0.95) * (1.0 - 0.7 * is_shirt)

    dx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    dy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    strength = 11.5
    nx = np.clip(-dx * strength, -0.75, 0.75)
    ny = np.clip(dy * strength, -0.75, 0.75)
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.25))
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= nlen; ny /= nlen; nz /= nlen

    nrm_u8 = np.zeros((S, S, 3), dtype=np.uint8)
    nrm_u8[..., 0] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrm_u8[..., 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrm_u8[..., 2] = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    valid_inner = cv2.erode(valid_skin.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    nrm_u8[~valid_inner] = (128, 128, 255)
    nrm_u8 = dilate_uv_border(nrm_u8, valid_inner, iters=12)
    nrm_path = os.path.join(out_dir, "tex_skin_normal.jpg")
    cv2.imwrite(nrm_path, cv2.cvtColor(nrm_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"  [pbr] Saved {nrm_path} ({S}x{S})")

    SR = 2048
    pos_r = cv2.resize(pos_skin, (SR, SR), interpolation=cv2.INTER_NEAREST)
    lum_r = cv2.resize(lum, (SR, SR), interpolation=cv2.INTER_AREA)
    h_r = cv2.resize(b0 - b1, (SR, SR), interpolation=cv2.INTER_AREA)
    val_r = cv2.resize(valid_skin.astype(np.uint8), (SR, SR), interpolation=cv2.INTER_NEAREST) > 0
    ear_r = cv2.GaussianBlur(
        cv2.resize(ear_pbr_mask.astype(np.float32), (SR, SR), interpolation=cv2.INTER_LINEAR),
        (0, 0), 3.0
    )

    nx_c = pos_r[..., 0]
    ny_norm = (pos_r[..., 1] - (eyeY - 0.115)) / 0.165
    rough = np.full((SR, SR), 0.52, dtype=np.float32)
    nose_mask = np.exp(-((nx_c / 0.018) ** 2 + ((ny_norm - 0.53) / 0.14) ** 2))
    forehead_mask = np.exp(-((nx_c / 0.048) ** 2 + ((ny_norm - 0.88) / 0.14) ** 2))
    cheek_l = np.exp(-(((nx_c - 0.045) / 0.032) ** 2 + ((ny_norm - 0.55) / 0.16) ** 2))
    cheek_r = np.exp(-(((nx_c + 0.045) / 0.032) ** 2 + ((ny_norm - 0.55) / 0.16) ** 2))
    lip_mask = np.exp(-((nx_c / 0.026) ** 2 + ((ny_norm - 0.28) / 0.065) ** 2))

    rough -= 0.15 * nose_mask + 0.09 * forehead_mask + 0.09 * np.maximum(cheek_l, cheek_r) + 0.20 * lip_mask
    rough -= np.clip(h_r * 2.2, -0.08, 0.08)

    # Zero hair matte on ears; set realistic ear cartilage roughness (0.43-0.50)
    hair_matte = np.clip((0.30 - lum_r) / 0.16, 0.0, 1.0) * (1.0 - np.clip(ear_r * 1.4, 0.0, 1.0))
    rough = np.clip(rough * (1.0 - hair_matte) + 0.84 * hair_matte, 0.24, 0.88)
    ear_target_rough = np.clip(0.46 - np.clip(h_r * 1.2, -0.03, 0.03), 0.43, 0.50)
    rough = rough * (1.0 - ear_r) + ear_target_rough * ear_r

    # Elevated SSS translucency across both ear pinnae (0.78-0.92)
    ear_sss_geom = np.clip((np.abs(nx_c) - 0.062) / 0.020, 0.0, 1.0) * np.exp(-(((ny_norm - 0.55) / 0.22) ** 2))
    sss = (0.38 + 0.35 * nose_mask + 0.32 * lip_mask + 0.45 * ear_sss_geom + 0.15 * np.maximum(cheek_l, cheek_r)) * (1.0 - hair_matte)
    ear_target_sss = np.clip(0.78 + 0.14 * np.clip((np.abs(nx_c) - 0.070) / 0.022, 0.0, 1.0), 0.78, 0.92)
    sss = np.clip(sss * (1.0 - ear_r) + ear_target_sss * ear_r, 0.0, 1.0)
    cavity = np.clip(0.95 + h_r * 3.0, 0.72, 1.0)

    pbr_u8 = np.zeros((SR, SR, 3), dtype=np.uint8)
    pbr_u8[..., 0] = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    pbr_u8[..., 1] = np.clip(sss * 255.0, 0, 255).astype(np.uint8)
    pbr_u8[..., 2] = np.clip(cavity * 255.0, 0, 255).astype(np.uint8)
    pbr_u8[~val_r] = (140, 90, 245)
    pbr_u8 = dilate_uv_border(pbr_u8, val_r, iters=6)
    pbr_path = os.path.join(out_dir, "tex_skin_roughness.jpg")
    cv2.imwrite(pbr_path, cv2.cvtColor(pbr_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"  [pbr] Saved {pbr_path} ({SR}x{SR})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets_dir", default="public/assets")
    ap.add_argument("--mv_dir", default="assets/mv_4k")
    ap.add_argument("--backup_dir", default="avatars_backup/before_fine_hair")
    ap.add_argument("--diag_out", default="")
    args = ap.parse_args()

    t0 = time.time()
    print("=== [08] FIX BOTH EARS (BACK, RIM, CONCHA, NORMAL, ROUGHNESS/SSS) ===")
    backup_once(args.assets_dir, args.backup_dir)

    meta, arrays = load_bundle(args.assets_dir)
    verts = arrays["baseVerts"].astype(np.float32)
    tris = arrays["triangles"].astype(np.int32)
    uv_to_gnm = arrays["uvVertToGnm"].astype(np.int32)
    uv_coords = arrays["uvCoords"].astype(np.float32)
    uv_skin = arrays["uvSkinIdx"].astype(np.int32).reshape(-1, 3)
    eyeY = 0.5 * (meta["leftEyeCenter"][1] + meta["rightEyeCenter"][1])
    vnorms = compute_vertex_normals(verts, tris)

    # Read idempotent base albedo from backup
    base_bgr = cv2.imread(os.path.join(args.backup_dir, "tex_skin_neutral.jpg"))
    orig_rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    S = orig_rgb.shape[0]
    assert S == 4096, f"Expected 4096x4096 tex_skin_neutral.jpg, got {orig_rgb.shape}"

    pos_skin, nrm_skin, val_skin = rasterize_uv_gbuffer(verts, vnorms, uv_to_gnm, uv_coords, uv_skin, S=S)

    # Precompute UV pixel coordinates grid (u, v in [0, 1])
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    uu = xx / (S - 1.0)
    vv = yy / (S - 1.0)

    # Load cameras & v06_right135 (and mirror horizontally for missing v05_left135)
    with open(os.path.join(args.mv_dir, "cameras_mv.json")) as f:
        cams = json.load(f)
    cam_map = {v["id"]: v for v in cams["views"]}

    im_r135_bgr = cv2.imread(os.path.join(args.mv_dir, "v06_right135.jpg"))
    im_r135_rgb = cv2.cvtColor(im_r135_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    fg_r135 = compute_fg_mask(im_r135_bgr)

    im_l135_bgr = im_r135_bgr[:, ::-1].copy()
    im_l135_rgb = im_r135_rgb[:, ::-1].copy()
    fg_l135 = fg_r135[:, ::-1].copy()

    # Load v03_left90 and v04_right90 too for clean helix rim / front ear reference if needed
    im_l90_bgr = cv2.imread(os.path.join(args.mv_dir, "v03_left90.jpg"))
    im_l90_rgb = cv2.cvtColor(im_l90_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    fg_l90 = compute_fg_mask(im_l90_bgr)

    im_r90_bgr = cv2.imread(os.path.join(args.mv_dir, "v04_right90.jpg"))
    im_r90_rgb = cv2.cvtColor(im_r90_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    fg_r90 = compute_fg_mask(im_r90_bgr)

    out_rgb = orig_rgb.copy()
    full_ear_mask = np.zeros((S, S), dtype=bool)
    ear_pbr_mask = np.zeros((S, S), dtype=bool)

    px = pos_skin[..., 0]
    py = pos_skin[..., 1]
    pz = pos_skin[..., 2]
    nx = nrm_skin[..., 0]
    nz = nrm_skin[..., 2]
    orig_lum = 0.299 * orig_rgb[..., 0] + 0.587 * orig_rgb[..., 1] + 0.114 * orig_rgb[..., 2]
    orig_rb = orig_rgb[..., 0] - orig_rgb[..., 2]

    # Measure skull lateral profile x_skull(y, z) around ear zone to avoid scalp hair
    # Build smooth bounding cylinder/ellipsoid for skull side excluding the protruding ears
    non_ear_v = verts[
        (verts[:, 1] > -0.02) & (verts[:, 1] < 0.105)
        & (verts[:, 2] > -0.085) & (verts[:, 2] < 0.045)
        & ((verts[:, 2] < -0.056) | (verts[:, 2] > 0.026) | (verts[:, 1] > 0.088))
    ]
    skull_max_abs_x = np.percentile(np.abs(non_ear_v[:, 0]), 95)
    print(f"  [ear] Estimated non-ear skull lateral width |x| p95 = {skull_max_abs_x:.4f}")

    # Exact tiny real ear canal opening deep inside medial concha
    in_ear_canal = (
        (np.abs(px) < 0.0755)
        & (py > 0.032) & (py < 0.052)
        & (pz > -0.015) & (pz < 0.002)
        & (np.abs(nx) > 0.55)
    )

    sides = [
        ("Left(+X)",  1.0, (0.752, 0.864), (0.312, 0.472), im_l135_rgb, fg_l135, cam_map["v05_left135"], im_l90_rgb, fg_l90, cam_map["v03_left90"]),
        ("Right(-X)", -1.0, (0.136, 0.248), (0.312, 0.472), im_r135_rgb, fg_r135, cam_map["v06_right135"], im_r90_rgb, fg_r90, cam_map["v04_right90"]),
    ]

    diag_crops = []
    for sname, sgn, (u0, u1), (v0, v1), im135, fg135, cam135, im90, fg90, cam90 in sides:
        # Strict UV box for this ear island
        uv_box = (uu >= u0) & (uu <= u1) & (vv >= v0) & (vv <= v1) & val_skin

        # 1. Clean FRONT-ear skin (mathematically impossible to touch dark temple hair!)
        clean_front_full = (
            uv_box
            & (px * sgn > 0.0680)
            & (py > 0.004) & (py < 0.068)
            & (pz > -0.028) & (pz < 0.014)
            & (nz > -0.10)
            & (orig_lum > 0.28)
            & (orig_rb > 0.075)
        )
        # Keep only largest connected component for the front ear skin
        num_f, lbl_f, stats_f, _ = cv2.connectedComponentsWithStats(clean_front_full.astype(np.uint8), connectivity=8)
        if num_f > 1:
            clean_front_full = lbl_f == (1 + int(np.argmax(stats_f[1:, cv2.CC_STAT_AREA])))

        # 2. Front concha dark crescent sliver ONLY (strictly interior holes surrounded by ear skin!)
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
        closed_front = cv2.morphologyEx(clean_front_full.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
        concha_sliver_full = closed_front & (~clean_front_full) & (orig_lum < 0.24) & (~in_ear_canal)

        # 3. Back of ear ONLY (strictly posterior-facing protruding auricle — ZERO temple/front bleed!)
        ear_back_raw = (
            uv_box
            & (nz < -0.15)
            & (px * sgn > 0.0725)
            & (py > 0.008) & (py < 0.060)
            & (pz > -0.026) & (pz < 0.002)
        )
        num_b, lbl_b, stats_b, _ = cv2.connectedComponentsWithStats(ear_back_raw.astype(np.uint8), connectivity=8)
        if num_b > 1:
            ear_back = lbl_b == (1 + int(np.argmax(stats_b[1:, cv2.CC_STAT_AREA])))
        else:
            ear_back = ear_back_raw

        ear_pinna_exact = clean_front_full | concha_sliver_full | ear_back
        ear_front = clean_front_full | concha_sliver_full

        # Measure BEFORE stats
        b_rgb_before = orig_rgb[ear_back] * 255.0 if ear_back.any() else np.zeros((1, 3))
        p_lum_before = orig_lum[ear_pinna_exact] * 255.0 if ear_pinna_exact.any() else np.zeros(1)
        print(f"  [{sname}] BEFORE: pinna={ear_pinna_exact.sum()} px, front={clean_front_full.sum()} px, "
              f"sliver={concha_sliver_full.sum()} px, back={ear_back.sum()} px, "
              f"back RGB med={np.median(b_rgb_before, 0).round(1)}, pinna dark(lum<55)={(p_lum_before < 55).mean()*100:.1f}%")

        # Crop working ROI around ear UV box
        x0 = max(0, int(u0 * S) - 48)
        x1 = min(S, int(u1 * S) + 48)
        y0 = max(0, int(v0 * S) - 48)
        y1 = min(S, int(v1 * S) + 48)

        # Project v06_right135 (or mirrored v05_left135) strictly inside interior of ear_back for high-pass skin detail
        proj_rgb, proj_w = project_ear_view(
            pos_skin[y0:y1, x0:x1], nrm_skin[y0:y1, x0:x1],
            ear_back[y0:y1, x0:x1],
            verts, tris, im135, fg135,
            np.array(cam135["viewmat_centered"], dtype=np.float64),
            np.array(cam135["K"], dtype=np.float64),
            z_tol=0.0038,
        )

        roi_orig = orig_rgb[y0:y1, x0:x1].copy()
        roi_ref_mask = clean_front_full[y0:y1, x0:x1]
        roi_sliver = concha_sliver_full[y0:y1, x0:x1]
        roi_back = ear_back[y0:y1, x0:x1]
        roi_pinna = ear_pinna_exact[y0:y1, x0:x1]
        roi_canal = in_ear_canal[y0:y1, x0:x1]
        roi_pos = pos_skin[y0:y1, x0:x1]
        roi_nrm = nrm_skin[y0:y1, x0:x1]

        proj_mask = proj_w > 0.01
        proj_matched = lab_match_to_ref(proj_rgb, proj_mask, roi_orig, roi_ref_mask)

        # Replace ONLY concha sliver + strictly posterior ear_back (NEVER front/temple hair!)
        replace_mask = (roi_sliver | roi_back) & (~roi_canal)
        use_135 = cv2.erode((proj_mask & roi_back).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

        # Seed push-pull exclusively from clean_front_full (pure ear skin!)
        valid_seed = roi_ref_mask & (orig_lum[y0:y1, x0:x1] > 0.30)
        print(f"  [{sname}] proj135_hp={use_135.sum()} px, replace_total={replace_mask.sum()} px")

        filled = push_pull_fill(roi_orig, valid_seed)
        filled_smooth = cv2.GaussianBlur(filled, (0, 0), 10.0)
        filled_base = np.where(roi_back[..., None], filled_smooth, filled)

        # Subtle natural skin grain so back-of-ear & concha look organic up close
        rng = np.random.default_rng(42 if sgn > 0 else 43)
        grain_lo = cv2.GaussianBlur(rng.normal(0.0, 0.009, size=roi_orig.shape[:2]).astype(np.float32), (0, 0), 3.0)
        grain_hi = cv2.GaussianBlur(rng.normal(0.0, 0.006, size=roi_orig.shape[:2]).astype(np.float32), (0, 0), 1.0)
        filled_textured = np.clip(filled_base + (grain_lo + grain_hi)[..., None], 0.0, 1.0)

        # Subtle anatomical warm retroauricular crease AO strictly on ear_back
        crease_x = np.clip((0.081 - roi_pos[..., 0] * sgn) / 0.011, 0.0, 1.0)
        crease_nz = np.clip((-roi_nrm[..., 2] - 0.12) / 0.68, 0.0, 1.0)
        crease_z = np.clip((-roi_pos[..., 2] - 0.004) / 0.018, 0.0, 1.0)
        crease_ao = 1.0 - 0.16 * (crease_x * crease_nz * crease_z) * roi_back.astype(np.float32)
        ao_rgb = np.stack([
            np.clip(crease_ao * 1.03, 0.84, 1.0),
            crease_ao * 0.97,
            crease_ao * 0.93,
        ], axis=-1)
        filled_textured = np.clip(filled_textured * ao_rgb, 0.0, 1.0)

        # Subtle high-pass texture detail from projected 135° photo strictly inside ear_back
        if use_135.any():
            p_hp = proj_matched - cv2.GaussianBlur(proj_matched, (0, 0), 8.0)
            p_w = cv2.GaussianBlur(use_135.astype(np.float32), (0, 0), 8.0)
            filled_textured = np.clip(filled_textured + p_hp * p_w[..., None] * 0.35, 0.0, 1.0)

        # Soft feather ONLY within replace_mask (zero bleed outside ear_back / concha_sliver!)
        blend_soft = cv2.GaussianBlur(replace_mask.astype(np.float32), (0, 0), 2.5)
        alpha = np.where(replace_mask, np.clip(blend_soft * 1.15, 0.35, 1.0), blend_soft * 0.35)
        canal_soft = cv2.GaussianBlur(roi_canal.astype(np.float32), (0, 0), 2.0)
        alpha = np.clip(alpha * (1.0 - canal_soft), 0.0, 1.0)

        roi_out = roi_orig * (1.0 - alpha[..., None]) + filled_textured * alpha[..., None]
        out_rgb[y0:y1, x0:x1] = np.clip(roi_out, 0.0, 1.0)

        # Strictly real ear pinna for PBR synthesis (zero temple hair!)
        full_ear_mask[y0:y1, x0:x1] |= roi_pinna
        ear_pbr_mask[y0:y1, x0:x1] |= roi_pinna

        # Measure AFTER stats
        after_back = out_rgb[ear_back] * 255.0 if ear_back.any() else np.zeros((1, 3))
        after_pinna = out_rgb[ear_pinna_exact] * 255.0 if ear_pinna_exact.any() else np.zeros((1, 3))
        after_lum = 0.299 * after_pinna[:, 0] + 0.587 * after_pinna[:, 1] + 0.114 * after_pinna[:, 2]
        print(f"  [{sname}] AFTER : back RGB med={np.median(after_back, 0).round(1)}, "
              f"pinna dark(lum<55)={(after_lum < 55).mean()*100:.1f}%")

        # Diagnostic side-by-side crop (before | mask | after)
        b_u8 = np.clip(roi_orig * 255.0, 0, 255).astype(np.uint8)
        a_u8 = np.clip(roi_out * 255.0, 0, 255).astype(np.uint8)
        m_vis = b_u8.copy()
        m_vis[roi_ref_mask] = (m_vis[roi_ref_mask] * 0.60 + np.array([0, 180, 120]) * 0.40).astype(np.uint8)
        m_vis[roi_sliver] = (m_vis[roi_sliver] * 0.30 + np.array([255, 220, 40]) * 0.70).astype(np.uint8)
        m_vis[roi_back] = (m_vis[roi_back] * 0.40 + np.array([255, 80, 80]) * 0.60).astype(np.uint8)
        row = np.concatenate([b_u8, m_vis, a_u8], axis=1)
        row = cv2.resize(row, (1200, int(1200 * row.shape[0] / row.shape[1])), interpolation=cv2.INTER_AREA)
        diag_crops.append(row)

    # Save updated 4K tex_skin_neutral.jpg
    out_u8 = dilate_uv_border(np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8), val_skin, iters=18)
    out_neutral = os.path.join(args.assets_dir, "tex_skin_neutral.jpg")
    cv2.imwrite(out_neutral, cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  [save] Wrote {out_neutral} ({S}x{S})")

    # Re-synthesize 4K normal + 2K roughness/SSS/cavity with forced skin PBR on both ears
    synthesize_crisp_4k_pbr(out_u8, pos_skin, val_skin, ear_pbr_mask, eyeY, args.assets_dir)

    if args.diag_out:
        os.makedirs(os.path.dirname(args.diag_out), exist_ok=True)
        diag = np.concatenate(diag_crops, axis=0)
        cv2.imwrite(args.diag_out, cv2.cvtColor(diag, cv2.COLOR_RGB2BGR))
        print(f"  [diag] Saved {args.diag_out}")

    print(f"=== [08] COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
