#!/usr/bin/env python3
"""
Step 07 (Local Zero-GPU Post-Processing):
  1. Re-bake crisp 4K multi-view skin & hair UV textures (tex_skin_neutral.jpg),
     calibrated 4K micro-pore & hair-strand tangent-space normal map (tex_skin_normal.jpg),
     and 2K Roughness/SSS/Cavity map (tex_skin_roughness.jpg) from aligned mv_4k studio views
     (balanced Winner-Take-Most weights so front view never crushes 45°/90° side cheeks,
      tight ear-bowl z_tol, and cos^18 collar transition to eliminate double-exposure bands).
  2. Surgically clean 3DGS hair & collar splats in avatar_bundle.bin / avatar_meta.json:
     - Cull 100% of shirt-collar splats (eliminates jagged neckline seams).
     - Cull skin-overlapping, forehead-front, ear-rim, lower-nape, spiky-floater, and haze splats.
     - Harmonize remaining hair splat RGB toward the 4K UV hair albedo and convert SH-1 to warm
       achromatic shading (eliminates purple/green chromatic hairline fringes).

Usage (Mac / Linux / Windows — no CUDA GPU required):
  uv run --with numpy --with opencv-python-headless python3 scripts/07_local_polish_mv4k.py
  # Or clean 3DGS only (without mv_4k re-baking):
  uv run --with numpy --with opencv-python-headless python3 scripts/07_local_polish_mv4k.py --skip_bake
"""

import argparse
import json
import os
import shutil
import time
import cv2
import numpy as np


def backup_once(assets_dir, backup_dir):
    os.makedirs(backup_dir, exist_ok=True)
    for fn in [
        "tex_skin_neutral.jpg",
        "tex_skin_normal.jpg",
        "tex_skin_roughness.jpg",
        "avatar_bundle.bin",
        "avatar_meta.json",
    ]:
        src = os.path.join(assets_dir, fn)
        dst = os.path.join(backup_dir, fn)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"  [backup] Saved original {fn} -> {dst}")


def load_bundle(src_dir):
    with open(os.path.join(src_dir, "avatar_meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(src_dir, "avatar_bundle.bin"), "rb") as f:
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
    print(f"  [bake] Rasterized {S}x{S} UV G-buffer ({valid.sum()} px) in {time.time() - t0:.2f}s")
    return pos_map, nrm_map, valid


def compute_fg_mask(im_bgr):
    """Accurate studio foreground mask via border flood-fill around uniform backdrop."""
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


def project_view(pos_map, nrm_map, valid_map, verts, tris, im_rgb, fg_mask, E, K, cos_power=7.0, min_cos=0.22, z_tol=0.0075, weight_mul=1.0):
    H_im, W_im = im_rgb.shape[:2]
    zbuf = render_exact_zbuffer(verts, tris, E, K, W_im, H_im)
    R, t = E[:3, :3], E[:3, 3]
    cam_pos = -R.T @ t

    vy, vx = np.where(valid_map)
    pts, nrm = pos_map[vy, vx], nrm_map[vy, vx]
    vdir = cam_pos[None, :] - pts
    vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-7)
    cos_ang = np.sum(nrm * vdir, axis=-1)

    pc = pts @ R.T + t[None, :]
    z = pc[:, 2]
    u = K[0, 0] * (pc[:, 0] / np.maximum(z, 1e-4)) + K[0, 2]
    v = K[1, 1] * (pc[:, 1] / np.maximum(z, 1e-4)) + K[1, 2]

    in_b = (z > 0.05) & (u >= 1.5) & (u < W_im - 2.5) & (v >= 1.5) & (v < H_im - 2.5) & (cos_ang > min_cos)
    S = pos_map.shape[0]
    out_rgb = np.zeros((S, S, 3), dtype=np.float32)
    out_w = np.zeros((S, S), dtype=np.float32)
    if not in_b.any():
        return out_rgb, out_w

    idx = np.where(in_b)[0]
    ui, vi, zi = u[idx], v[idx], z[idx]
    ux_r, vy_r = np.round(ui).astype(np.int32), np.round(vi).astype(np.int32)
    vis = (zi <= zbuf[vy_r, ux_r] + z_tol) & (fg_mask[vy_r, ux_r] > 0.5)
    in_ear_bowl = (np.abs(pts[idx, 0]) > 0.058) & (pts[idx, 2] > -0.032) & (pts[idx, 2] < 0.025) & (pts[idx, 1] > -0.020) & (pts[idx, 1] < 0.085)
    vis = vis & (~in_ear_bowl | (zi <= zbuf[vy_r, ux_r] + 0.0032))
    idx = idx[vis]
    if len(idx) == 0:
        return out_rgb, out_w

    N = len(idx)
    W_blk = 4096
    H_blk = (N + W_blk - 1) // W_blk
    pad = H_blk * W_blk - N
    ux_f = u[idx].astype(np.float32)
    vy_f = v[idx].astype(np.float32)
    if pad > 0:
        ux_f = np.pad(ux_f, (0, pad), mode="edge")
        vy_f = np.pad(vy_f, (0, pad), mode="edge")
    sampled = cv2.remap(im_rgb, ux_f.reshape(H_blk, W_blk), vy_f.reshape(H_blk, W_blk),
                        interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    sampled = np.clip(sampled.reshape(-1, 3)[:N], 0.0, 1.0)

    w = (np.maximum(cos_ang[idx], 0.0) ** cos_power) * weight_mul
    in_collar_zone = pts[idx, 1] < -0.060
    if in_collar_zone.any():
        w[in_collar_zone] = (np.maximum(cos_ang[idx[in_collar_zone]], 0.0) ** 18.0) * weight_mul
    out_rgb[vy[idx], vx[idx]] = sampled
    out_w[vy[idx], vx[idx]] = w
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


def synthesize_crisp_4k_pbr(tex_skin_u8, pos_skin, valid_skin, eyeY, out_dir):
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
    hair_matte = np.clip((0.30 - lum_r) / 0.16, 0.0, 1.0)
    rough = np.clip(rough * (1.0 - hair_matte) + 0.84 * hair_matte, 0.24, 0.88)

    ear_mask = np.clip((np.abs(nx_c) - 0.062) / 0.020, 0.0, 1.0) * np.exp(-(((ny_norm - 0.55) / 0.22) ** 2))
    sss = np.clip((0.38 + 0.35 * nose_mask + 0.32 * lip_mask + 0.45 * ear_mask + 0.15 * np.maximum(cheek_l, cheek_r)) * (1.0 - hair_matte), 0.0, 1.0)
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


def bake_mv4k_textures(meta, arrays, backup_dir, mv_dir, assets_dir, skin_res=4096):
    t0 = time.time()
    verts = arrays["baseVerts"].astype(np.float32)
    tris = arrays["triangles"].astype(np.int32)
    uv_to_gnm = arrays["uvVertToGnm"].astype(np.int32)
    uv_coords = arrays["uvCoords"].astype(np.float32)
    uv_skin = arrays["uvSkinIdx"].astype(np.int32).reshape(-1, 3)
    eyeY = 0.5 * (meta["leftEyeCenter"][1] + meta["rightEyeCenter"][1])
    vnorms = compute_vertex_normals(verts, tris)

    pos_skin, nrm_skin, val_skin = rasterize_uv_gbuffer(verts, vnorms, uv_to_gnm, uv_coords, uv_skin, S=skin_res)

    orig_rgb = cv2.cvtColor(cv2.imread(os.path.join(backup_dir, "tex_skin_neutral.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if orig_rgb.shape[0] != skin_res:
        orig_rgb = cv2.resize(orig_rgb, (skin_res, skin_res), interpolation=cv2.INTER_CUBIC)

    def ss(e0, e1, x):
        t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    px, py, pz = pos_skin[..., 0], pos_skin[..., 1], pos_skin[..., 2]
    front_core = (
        ss(0.58, 0.80, nrm_skin[..., 2])
        * ss(0.066, 0.044, np.abs(px))
        * ss(0.028, 0.056, pz)
        * ss(eyeY - 0.125, eyeY - 0.090, py)
        * ss(eyeY + 0.058, eyeY + 0.032, py)
        * val_skin.astype(np.float32)
    )

    acc_rgb = orig_rgb * (front_core * 2.5)[..., None]
    acc_w = front_core * 2.5

    cam_json = os.path.join(mv_dir, "cameras_mv.json")
    with open(cam_json) as f:
        cams = json.load(f)

    orig_lum = 0.299 * orig_rgb[..., 0] + 0.587 * orig_rgb[..., 1] + 0.114 * orig_rgb[..., 2]
    front_skin_ref = (front_core > 0.5) & (orig_lum > 0.30)

    for v in cams["views"]:
        vid = v["id"]
        if vid == "v00_front_check":
            continue
        path = os.path.join(mv_dir, f"{vid}.jpg")
        if not os.path.exists(path):
            print(f"  [bake] skip missing {vid}.jpg")
            continue

        im_bgr = cv2.imread(path)
        fg_mask = compute_fg_mask(im_bgr)
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blur_im = cv2.GaussianBlur(im_rgb, (0, 0), 1.0)
        im_rgb = np.clip(im_rgb + (im_rgb - blur_im) * 0.28, 0.0, 1.0)

        E = np.array(v["viewmat_centered"], dtype=np.float64)
        K = np.array(v["K"], dtype=np.float64)
        is_side = any(k in vid for k in ["left45", "right45", "left90", "right90"])
        is_top = "top" in vid
        w_mul = 1.6 if is_side else (1.3 if is_top else 1.4)
        cos_p = 7.0 if is_side else 6.0

        rm, wm = project_view(
            pos_skin, nrm_skin, val_skin, verts, tris, im_rgb, fg_mask, E, K,
            cos_power=cos_p, min_cos=0.22, z_tol=0.0075, weight_mul=w_mul
        )

        ov = front_skin_ref & (wm > 0.05)
        if ov.sum() > 2000:
            ratio = np.clip(np.median(orig_rgb[ov], axis=0) / np.maximum(np.median(rm[ov], axis=0), 0.05), 0.90, 1.12)
            rm = np.clip(rm * ratio[None, None, :], 0.0, 1.0)
        else:
            ov2 = (acc_w > 0.15) & (wm > 0.05)
            if ov2.sum() > 4000:
                ref_cur = acc_rgb[ov2] / acc_w[ov2][..., None]
                ratio = np.clip(np.median(ref_cur, axis=0) / np.maximum(np.median(rm[ov2], axis=0), 0.04), 0.90, 1.12)
                rm = np.clip(rm * ratio[None, None, :], 0.0, 1.0)

        acc_rgb += rm * wm[..., None]
        acc_w += wm
        print(f"  [bake] + {vid:15s}: hit={(wm > 0.02).sum():8d} px")

    fallback_w = 0.025 * val_skin.astype(np.float32)
    acc_rgb += orig_rgb * fallback_w[..., None]
    acc_w += fallback_w

    tex_rgb = np.zeros_like(acc_rgb)
    hit = acc_w > 1e-6
    tex_rgb[hit] = acc_rgb[hit] / acc_w[hit][..., None]

    tex_u8 = dilate_uv_border(np.clip(tex_rgb * 255.0, 0, 255).astype(np.uint8), val_skin, iters=18)
    out_neutral = os.path.join(assets_dir, "tex_skin_neutral.jpg")
    cv2.imwrite(out_neutral, cv2.cvtColor(tex_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  [bake] Saved {out_neutral} ({skin_res}x{skin_res}) in {time.time() - t0:.1f}s")
    synthesize_crisp_4k_pbr(tex_u8, pos_skin, val_skin, eyeY, assets_dir)


def clean_3dgs_bundle(meta, arrays, assets_dir):
    all_keys = list(meta["layout"].keys())
    verts = arrays["baseVerts"].astype(np.float32)
    tris = arrays["triangles"].astype(np.int32)
    uv_to_gnm = arrays["uvVertToGnm"].astype(np.int32)
    uv_coords = arrays["uvCoords"].astype(np.float32)
    uv_skin = arrays["uvSkinIdx"].astype(np.int32).reshape(-1, 3)

    tex_rgb = cv2.cvtColor(cv2.imread(os.path.join(assets_dir, "tex_skin_neutral.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    S = tex_rgb.shape[0]
    tex_soft = cv2.GaussianBlur(tex_rgb, (0, 0), 3.0)

    tri_lookup = {tuple(sorted((int(tris[t, 0]), int(tris[t, 1]), int(tris[t, 2])))): t for t in range(len(tris))}
    tri_uv_color = np.full((len(tris), 3), -1.0, dtype=np.float32)
    for i in range(len(uv_skin)):
        u0, u1, u2 = uv_skin[i]
        tid = tri_lookup.get(tuple(sorted((int(uv_to_gnm[u0]), int(uv_to_gnm[u1]), int(uv_to_gnm[u2])))))
        if tid is not None:
            uv_c = (uv_coords[u0] + uv_coords[u1] + uv_coords[u2]) / 3.0
            px = int(np.clip(round(uv_c[0] * (S - 1)), 0, S - 1))
            py = int(np.clip(round(uv_c[1] * (S - 1)), 0, S - 1))
            tri_uv_color[tid] = tex_soft[py, px]

    g_tri = arrays["gParentTri"].astype(np.int32)
    g_reg = arrays["gRegion"].copy()
    g_pos = arrays["gLocPos"].astype(np.float32).copy()
    g_rot = arrays["gLocRot"].astype(np.float32).copy()
    g_scl = arrays["gLocScale"].astype(np.float32).copy()
    g_rgba = arrays["gRgba"].copy()
    sh1_key = "gSh1" if "gSh1" in arrays else ("gSh1I8" if "gSh1I8" in arrays else None)
    g_sh1 = arrays[sh1_key].copy() if sh1_key else None

    v0, v1, v2 = verts[tris[g_tri, 0]], verts[tris[g_tri, 1]], verts[tris[g_tri, 2]]
    T = (v0 + v1 + v2) / 3.0
    e1, e2 = v1 - v0, v2 - v0
    l01 = np.linalg.norm(e1, axis=-1, keepdims=True)
    ex = e1 / np.maximum(l01, 1e-7)
    ez = np.cross(e1, e2); ez /= np.maximum(np.linalg.norm(ez, axis=-1, keepdims=True), 1e-7)
    ey = np.cross(ez, ex); ey /= np.maximum(np.linalg.norm(ey, axis=-1, keepdims=True), 1e-7)
    alt = np.linalg.norm(e2 - np.sum(e2 * ex, axis=-1, keepdims=True) * ex, axis=-1, keepdims=True)
    k = 0.5 * (l01 + alt)
    wp = T + k * (ex * g_pos[:, 0:1] + ey * g_pos[:, 1:2] + ez * g_pos[:, 2:3])
    ws_max = (k * np.exp(np.clip(g_scl, -4.8, 1.85))).max(axis=-1)
    surf_h = k[:, 0] * g_pos[:, 2]

    eyeY = 0.5 * (meta["leftEyeCenter"][1] + meta["rightEyeCenter"][1])
    parent_uv_rgb = tri_uv_color[g_tri]
    has_uv = parent_uv_rgb[:, 0] >= 0.0
    uv_lum = 0.299 * parent_uv_rgb[:, 0] + 0.587 * parent_uv_rgb[:, 1] + 0.114 * parent_uv_rgb[:, 2]
    parent_is_skin = has_uv & ((uv_lum > 0.26) | ((parent_uv_rgb[:, 0] > 0.32) & (parent_uv_rgb[:, 0] - parent_uv_rgb[:, 2] > 0.08)))

    is_collar = (wp[:, 1] < eyeY - 0.130) | (g_reg == 3)
    in_forehead_front = (wp[:, 2] > 0.026) & (wp[:, 1] < eyeY + 0.082)
    in_ear_zone = (np.abs(wp[:, 0]) > 0.060) & (wp[:, 2] > -0.040) & (wp[:, 2] < 0.032) & (wp[:, 1] > eyeY - 0.072) & (wp[:, 1] < eyeY + 0.026)
    in_nape_low = (wp[:, 1] < eyeY - 0.095) & (wp[:, 2] < 0.0)
    is_spiky = (surf_h > 0.0110) | (surf_h < -0.0005) | (ws_max > 0.0034)
    is_haze = g_rgba[:, 3] < 40

    keep = (~is_collar) & (~parent_is_skin) & (~in_forehead_front) & (~in_ear_zone) & (~in_nape_low) & (~is_spiky) & (~is_haze)
    print(f"  [3dgs] Original G={len(g_tri)} -> Cleaned G={keep.sum()} "
          f"(culled collar={is_collar.sum()}, skin={parent_is_skin.sum()}, spiky={is_spiky.sum()}, haze={is_haze.sum()})")

    g_tri_k = g_tri[keep].astype(np.uint16)
    g_reg_k = g_reg[keep]
    g_pos_k = g_pos[keep].copy()
    g_rot_k = g_rot[keep].copy()
    g_scl_k = g_scl[keep].copy()
    g_rgba_k = g_rgba[keep].copy()
    uv_rgb_k = parent_uv_rgb[keep]
    has_uv_k = has_uv[keep]

    g_pos_k[:, 2] *= 0.58
    k_k = k[keep, 0:1]
    ws_k = np.clip(k_k * np.exp(np.clip(g_scl_k, -4.8, 1.85)), 0.00014, 0.0025)
    g_scl_k = np.log(np.maximum(ws_k / np.maximum(k_k, 1e-6), 1e-5)).astype(np.float32)

    orig_rgb_k = g_rgba_k[:, :3].astype(np.float32) / 255.0
    r_c, g_c, b_c = orig_rgb_k[:, 0], orig_rgb_k[:, 1], orig_rgb_k[:, 2]
    g_c = np.minimum(g_c, r_c * 0.96 + 0.01)
    b_c = np.minimum(b_c, g_c * 0.96 + 0.01)
    orig_rgb_clean = np.stack([r_c, g_c, b_c], axis=-1)

    target_rgb = np.where(has_uv_k[:, None], 0.72 * uv_rgb_k + 0.28 * orig_rgb_clean, orig_rgb_clean)
    g_rgba_k[:, :3] = np.clip(target_rgb * 255.0, 0, 255).astype(np.uint8)
    g_rgba_k[:, 3] = np.clip(g_rgba_k[:, 3].astype(np.float32) * 0.72, 0, 220).astype(np.uint8)

    arrays["gParentTri"] = g_tri_k
    arrays["gRegion"] = g_reg_k
    arrays["gLocPos"] = g_pos_k
    arrays["gLocRot"] = g_rot_k
    arrays["gLocScale"] = g_scl_k
    arrays["gRgba"] = g_rgba_k

    if g_sh1 is not None:
        sh1_f = g_sh1[keep].astype(np.float32).reshape(-1, 3, 3)
        sh1_lum = (0.299 * sh1_f[:, :, 0] + 0.587 * sh1_f[:, :, 1] + 0.114 * sh1_f[:, :, 2]) * 0.35
        hair_tint = np.array([1.08, 0.96, 0.86], dtype=np.float32)[None, None, :]
        arrays[sh1_key] = np.clip(np.round((sh1_lum[:, :, None] * hair_tint).reshape(-1, 9)), -127, 127).astype(np.int8)

    out_chunks, new_layout, offset = [], {}, 0
    for kname in all_keys:
        arr = np.ascontiguousarray(arrays[kname])
        raw = arr.tobytes()
        new_layout[kname] = {
            "offset": offset,
            "byteLength": len(raw),
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
        }
        out_chunks.append(raw)
        offset += len(raw)
        pad = (4 - (offset % 4)) % 4
        if pad:
            out_chunks.append(b"\x00" * pad)
            offset += pad

    new_meta = dict(meta)
    new_meta["numGaussians"] = int(len(g_tri_k))
    new_meta["layout"] = new_layout

    out_bin = os.path.join(assets_dir, "avatar_bundle.bin")
    out_meta = os.path.join(assets_dir, "avatar_meta.json")
    with open(out_bin, "wb") as f:
        for ch in out_chunks:
            f.write(ch)
    with open(out_meta, "w") as f:
        json.dump(new_meta, f, indent=2)
    print(f"  [3dgs] Wrote {out_bin} ({offset / 1e6:.2f} MB) and {out_meta} (G={len(g_tri_k)})")


def main():
    ap = argparse.ArgumentParser(description="Local zero-GPU 4K MV UV re-baker + 3DGS hair/collar cleaner")
    ap.add_argument("--assets_dir", default="public/assets", help="Target runtime assets directory")
    ap.add_argument("--mv_dir", default="assets/mv_4k", help="Aligned multi-view portrait folder containing cameras_mv.json")
    ap.add_argument("--backup_dir", default="avatars_backup/raw_before_polish", help="One-time backup folder for unpolished assets")
    ap.add_argument("--skin_res", type=int, default=4096)
    ap.add_argument("--skip_bake", action="store_true", help="Skip 4K UV texture re-baking (only clean 3DGS splats)")
    ap.add_argument("--skip_clean_3dgs", action="store_true", help="Skip 3DGS splat cleanup (only re-bake 4K UV textures)")
    args = ap.parse_args()

    print(f"=== [07] LOCAL MV-4K POLISH | assets={args.assets_dir} | mv={args.mv_dir} ===")
    backup_once(args.assets_dir, args.backup_dir)
    meta, arrays = load_bundle(args.backup_dir)

    if not args.skip_bake:
        if os.path.exists(os.path.join(args.mv_dir, "cameras_mv.json")):
            bake_mv4k_textures(meta, arrays, args.backup_dir, args.mv_dir, args.assets_dir, skin_res=args.skin_res)
        else:
            print(f"  [bake] Skipped: {os.path.join(args.mv_dir, 'cameras_mv.json')} not found (use GPU 05_bake_uv_textures.py).")

    if not args.skip_clean_3dgs:
        clean_3dgs_bundle(meta, arrays, args.assets_dir)

    print("=== [07] POLISH COMPLETE! Hard-reload browser (Cmd/Ctrl+Shift+R) to inspect. ===")


if __name__ == "__main__":
    main()
