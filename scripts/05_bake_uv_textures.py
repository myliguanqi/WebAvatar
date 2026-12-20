#!/usr/bin/env python3
"""Step 05: Bake True 4K Skin Albedo + 4K Micro-Pore Normal Map + 2K PBR Roughness/SSS/AO
+ 2K Dynamic Blink/Smile Maps + 1K Teeth & Eyeball UV Textures.
"""
import argparse
import glob
import os
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def preprocess_exact_hd(img_bgr, mask_u8, out_w, out_h):
    """Align high-res image & soft alpha mask identically to HumanOrbit framing."""
    mask_u8 = np.asarray(mask_u8)
    if mask_u8.ndim == 3:
        mask_u8 = mask_u8[..., 0]
    if mask_u8.max() <= 1:
        mask_u8 = (mask_u8 > 0).astype(np.uint8) * 255
    else:
        mask_u8 = mask_u8.astype(np.uint8)
    if mask_u8.shape[:2] != img_bgr.shape[:2]:
        mask_u8 = cv2.resize(mask_u8, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    fg_bin = (mask_u8 > 127).astype(np.uint8)
    ys, xs = np.where(fg_bin > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bbox_w, bbox_h = x1 - x0 + 1, y1 - y0 + 1
    pad_x, pad_y = int(round(bbox_w * 0.08)), int(round(bbox_h * 0.08))

    img_p = cv2.copyMakeBorder(img_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(127, 127, 127))
    mk_p = cv2.copyMakeBorder(mask_u8, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)
    x0p, x1p, y0p, y1p = x0 + pad_x, x1 + pad_x, y0 + pad_y, y1 + pad_y
    img_c = img_p[y0p - pad_y : y1p + pad_y + 1, x0p - pad_x : x1p + pad_x + 1]
    mk_c = mk_p[y0p - pad_y : y1p + pad_y + 1, x0p - pad_x : x1p + pad_x + 1]

    ys2, xs2 = np.where(mk_c > 127)
    pw, ph = xs2.max() - xs2.min() + 1, ys2.max() - ys2.min() + 1
    sc = min((out_h * 0.92) / ph, (out_w * 0.88) / pw)
    nw, nh = max(1, int(round(img_c.shape[1] * sc))), max(1, int(round(img_c.shape[0] * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LANCZOS4
    im_r = cv2.resize(img_c, (nw, nh), interpolation=interp)
    mk_r = cv2.resize(mk_c, (nw, nh), interpolation=cv2.INTER_LINEAR)

    ys3, xs3 = np.where(mk_r > 127)
    fx0, fx1, fy0, fy1 = xs3.min(), xs3.max(), ys3.min(), ys3.max()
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


def compute_vertex_normals(verts, faces):
    norms = np.zeros_like(verts)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(norms, faces[:, 0], fn)
    np.add.at(norms, faces[:, 1], fn)
    np.add.at(norms, faces[:, 2], fn)
    return norms / np.maximum(np.linalg.norm(norms, axis=-1, keepdims=True), 1e-7)


def rasterize_uv_gbuffer_fast(verts, normals, faces, tri_uvs, tri_mask, tex_size=4096):
    """Fast vectorized UV G-buffer rasterizer (~2.5s at 4096x4096 using OpenCV C++ triangle ID map)."""
    sel_faces = faces[tri_mask]
    sel_uvs = tri_uvs[tri_mask]
    uv_px = np.empty_like(sel_uvs)
    uv_px[..., 0] = sel_uvs[..., 0] * (tex_size - 1)
    uv_px[..., 1] = (1.0 - sel_uvs[..., 1]) * (tex_size - 1)

    tri_rgb = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    uv_sub = np.round(uv_px * 16.0).astype(np.int32)
    for fi in range(len(sel_faces)):
        fid = fi + 1
        cv2.fillConvexPoly(tri_rgb, uv_sub[fi], (fid & 255, (fid >> 8) & 255, (fid >> 16) & 255), lineType=cv2.LINE_8, shift=4)

    tri_id_map = (
        tri_rgb[..., 0].astype(np.int32)
        | (tri_rgb[..., 1].astype(np.int32) << 8)
        | (tri_rgb[..., 2].astype(np.int32) << 16)
    ) - 1
    valid_map = tri_id_map >= 0
    vy, vx = np.where(valid_map)
    fids = tri_id_map[vy, vx]

    p0 = uv_px[fids, 0]
    p1 = uv_px[fids, 1]
    p2 = uv_px[fids, 2]
    denom = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1])
    ok = np.abs(denom) > 1e-6
    vy, vx, fids = vy[ok], vx[ok], fids[ok]
    p0, p1, p2, denom = p0[ok], p1[ok], p2[ok], denom[ok]

    gx = vx.astype(np.float32)
    gy = vy.astype(np.float32)
    w0 = ((p1[:, 1] - p2[:, 1]) * (gx - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (gy - p2[:, 1])) / denom
    w1 = ((p2[:, 1] - p0[:, 1]) * (gx - p2[:, 0]) + (p0[:, 0] - p2[:, 0]) * (gy - p2[:, 1])) / denom
    w2 = 1.0 - w0 - w1
    w0 = np.clip(w0, 0.0, 1.0)
    w1 = np.clip(w1, 0.0, 1.0)
    w2 = np.clip(w2, 0.0, 1.0)
    ws = np.maximum(w0 + w1 + w2, 1e-6)
    w0, w1, w2 = (w0 / ws)[:, None], (w1 / ws)[:, None], (w2 / ws)[:, None]

    i0, i1, i2 = sel_faces[fids, 0], sel_faces[fids, 1], sel_faces[fids, 2]
    pos_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    nrm_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    valid_out = np.zeros((tex_size, tex_size), dtype=bool)

    pos_map[vy, vx] = w0 * verts[i0] + w1 * verts[i1] + w2 * verts[i2]
    n = w0 * normals[i0] + w1 * normals[i1] + w2 * normals[i2]
    nrm_map[vy, vx] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-7)
    valid_out[vy, vx] = True
    return pos_map, nrm_map, valid_out


def render_mesh_depth_fast(verts, faces, E, K, W, H):
    """Fast depth rasterization at arbitrary resolution (sorts triangles back-to-front + C++ fillConvexPoly)."""
    R, t = E[:3, :3], E[:3, 3]
    pc = verts @ R.T + t[None, :]
    z = pc[:, 2]
    uv = (pc / np.maximum(z[:, None], 1e-4)) @ K.T
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    v0c, v1c, v2c = pc[f0], pc[f1], pc[f2]
    fn_c = np.cross(v1c - v0c, v2c - v0c)
    front = (z[f0] > 0.05) & (z[f1] > 0.05) & (z[f2] > 0.05) & (np.sum(fn_c * v0c, axis=-1) < 0)
    idx = np.where(front)[0]

    # Sort back-to-front by triangle centroid depth for exact painter-order front surface ID
    z_mid = (z[f0[idx]] + z[f1[idx]] + z[f2[idx]]) / 3.0
    order = np.argsort(-z_mid)
    idx = idx[order]

    tri_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    pts_sub = np.stack([
        np.round(uv[f0[idx], :2] * 16.0),
        np.round(uv[f1[idx], :2] * 16.0),
        np.round(uv[f2[idx], :2] * 16.0),
    ], axis=1).astype(np.int32)
    for k in range(len(idx)):
        fid = int(idx[k]) + 1
        cv2.fillConvexPoly(tri_rgb, pts_sub[k], (fid & 255, (fid >> 8) & 255, (fid >> 16) & 255), lineType=cv2.LINE_8, shift=4)

    tri_id_map = (
        tri_rgb[..., 0].astype(np.int32)
        | (tri_rgb[..., 1].astype(np.int32) << 8)
        | (tri_rgb[..., 2].astype(np.int32) << 16)
    ) - 1
    zbuf = np.full((H, W), 1e9, dtype=np.float32)
    vy, vx = np.where(tri_id_map >= 0)
    if len(vy) == 0:
        return zbuf
    fids = tri_id_map[vy, vx]
    p0 = uv[faces[fids, 0], :2]
    p1 = uv[faces[fids, 1], :2]
    p2 = uv[faces[fids, 2], :2]
    denom = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1])
    ok = np.abs(denom) > 1e-5
    vy, vx, fids = vy[ok], vx[ok], fids[ok]
    p0, p1, p2, denom = p0[ok], p1[ok], p2[ok], denom[ok]
    gx, gy = vx.astype(np.float32), vy.astype(np.float32)
    w0 = np.clip(((p1[:, 1] - p2[:, 1]) * (gx - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (gy - p2[:, 1])) / denom, 0.0, 1.0)
    w1 = np.clip(((p2[:, 1] - p0[:, 1]) * (gx - p2[:, 0]) + (p0[:, 0] - p2[:, 0]) * (gy - p2[:, 1])) / denom, 0.0, 1.0)
    w2 = np.clip(1.0 - w0 - w1, 0.0, 1.0)
    ws = np.maximum(w0 + w1 + w2, 1e-6)
    zbuf[vy, vx] = (w0 * z[faces[fids, 0]] + w1 * z[faces[fids, 1]] + w2 * z[faces[fids, 2]]) / ws
    return zbuf


def project_view_to_uv(pos_map, nrm_map, valid_map, verts_all, faces_all, img_rgb, img_mask, E, K, device="cuda",
                       weight_mul=1.0, cos_power=5.0, min_cos=0.18, z_tol=0.0045):
    H_im, W_im = img_rgb.shape[:2]
    zbuf = render_mesh_depth_fast(verts_all, faces_all, E, K, W_im, H_im)
    R, t = E[:3, :3], E[:3, 3]
    cam_pos = -R.T @ t
    vy, vx = np.where(valid_map)
    pts, nrm = pos_map[vy, vx], nrm_map[vy, vx]
    vdir = cam_pos[None, :] - pts
    vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-7)
    cos_ang = np.sum(nrm * vdir, axis=-1)
    pc = pts @ R.T + t[None, :]
    z = pc[:, 2]
    uv = (pc / np.maximum(z[:, None], 1e-4)) @ K.T
    u, v = uv[:, 0], uv[:, 1]
    in_bounds = (z > 0.05) & (u >= 1) & (u < W_im - 2) & (v >= 1) & (v < H_im - 2) & (cos_ang > min_cos)
    S = pos_map.shape[0]
    out_rgb = np.zeros((S, S, 3), dtype=np.float32)
    out_w = np.zeros((S, S), dtype=np.float32)
    if not in_bounds.any():
        return out_rgb, out_w
    idx = np.where(in_bounds)[0]
    ui, vi, zi = u[idx], v[idx], z[idx]
    ux_r, vy_r = np.round(ui).astype(np.int32), np.round(vi).astype(np.int32)
    visible = (zi <= zbuf[vy_r, ux_r] + z_tol) & (img_mask[vy_r, ux_r] > 0.45)
    idx = idx[visible]
    if len(idx) == 0:
        return out_rgb, out_w

    # Chunked GPU bicubic sampling so 4096x4096 (16M texels) never spikes VRAM
    img_t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    N = len(idx)
    sampled = np.empty((N, 3), dtype=np.float32)
    chunk = 2_000_000
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        c_idx = idx[s0:s1]
        gx = (torch.from_numpy(u[c_idx]).float().to(device) / max(W_im - 1, 1)) * 2.0 - 1.0
        gy = (torch.from_numpy(v[c_idx]).float().to(device) / max(H_im - 1, 1)) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
        sampled[s0:s1] = (
            F.grid_sample(img_t, grid, mode="bicubic", padding_mode="border", align_corners=True)[0, :, 0, :]
            .T.clamp(0.0, 1.0)
            .cpu()
            .numpy()
        )
    w = (np.maximum(cos_ang[idx], 0.0) ** cos_power) * weight_mul
    out_rgb[vy[idx], vx[idx]] = sampled
    out_w[vy[idx], vx[idx]] = w
    return out_rgb, out_w


def inpaint_uv(tex_rgb, valid_hit, valid_uv, dilate_iters=14):
    img_u8 = np.clip(tex_rgb * 255.0, 0, 255).astype(np.uint8)
    holes = (valid_uv & (~valid_hit)).astype(np.uint8) * 255
    if holes.any():
        # Fast multi-scale hole fill (inpaint at max 2048 then upsample holes for 4K speed)
        S = img_u8.shape[0]
        if S > 2048:
            im_half = cv2.resize(img_u8, (2048, 2048), interpolation=cv2.INTER_AREA)
            h_half = (cv2.resize(holes, (2048, 2048), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
            inp_half = cv2.inpaint(im_half, h_half, 7, cv2.INPAINT_TELEA)
            inp_full = cv2.resize(inp_half, (S, S), interpolation=cv2.INTER_LINEAR)
            img_u8[holes > 0] = inp_full[holes > 0]
        else:
            img_u8 = cv2.inpaint(img_u8, holes, 7, cv2.INPAINT_TELEA)
    mask_cur = valid_uv.astype(np.uint8)
    res = img_u8.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(dilate_iters):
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


def synthesize_4k_pbr_maps(tex_skin_4k_u8, pos_skin, valid_skin, lm_pts_n, out_dir):
    """Generate true 4K tangent-space micro-pore Normal Map & 2K Roughness/SSS/Cavity PBR Map."""
    S = tex_skin_4k_u8.shape[0]
    rgb = tex_skin_4k_u8.astype(np.float32) / 255.0

    # Green channel + luma captures genuine human skin micro-pore / wrinkle depth contrast
    lum = 0.25 * rgb[..., 0] + 0.62 * rgb[..., 1] + 0.13 * rgb[..., 2]

    # Chroma-edge suppression: avoid turning lipstick/brow/freckle color edges into fake plastic ridges
    lab = cv2.cvtColor(tex_skin_4k_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    da_x = cv2.Sobel(lab[..., 1], cv2.CV_32F, 1, 0, ksize=3)
    da_y = cv2.Sobel(lab[..., 1], cv2.CV_32F, 0, 1, ksize=3)
    db_x = cv2.Sobel(lab[..., 2], cv2.CV_32F, 1, 0, ksize=3)
    db_y = cv2.Sobel(lab[..., 2], cv2.CV_32F, 0, 1, ksize=3)
    chroma_grad = np.sqrt(da_x ** 2 + da_y ** 2 + db_x ** 2 + db_y ** 2)
    chroma_gate = np.exp(-((chroma_grad / 18.0) ** 2))

    # Multi-scale Difference-of-Gaussians micro-relief (pores @ 0.1-0.3mm + fine skin creases @ 0.3-0.8mm)
    b0 = cv2.GaussianBlur(lum, (0, 0), 0.7)
    b1 = cv2.GaussianBlur(lum, (0, 0), 2.2)
    b2 = cv2.GaussianBlur(lum, (0, 0), 6.0)
    b3 = cv2.GaussianBlur(lum, (0, 0), 14.0)
    h_pores = (b0 - b1) * 1.85 + (b1 - b2) * 1.05
    h_creases = (b2 - b3) * 0.40

    # Skin micro-pores + crisp 4K hair-strand relief (full strength on both face skin AND 4K multi-view scalp hair!)
    is_skin = np.clip((lum - 0.22) / 0.15, 0.0, 1.0)
    h_hair = (b0 - b1) * 1.65 + (b1 - b2) * 0.85
    height = (h_pores + h_creases) * chroma_gate * is_skin * 1.35 + h_hair * (1.0 - is_skin) * 0.95
    lm_ymax = float(lm_pts_n[:, 1].max())
    lm_ymin = float(lm_pts_n[:, 1].min())

    # Tangent-space derivatives -> crisp natural micro-pore normal map (calibrated for 4K UV!)
    dx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    dy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    strength = 11.5
    nx = np.clip(-dx * strength, -0.75, 0.75)
    ny = np.clip(dy * strength, -0.75, 0.75)  # WebGL UV v goes down in texture memory; tangent-Y aligns with +v
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.25))
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= nlen; ny /= nlen; nz /= nlen

    nrm_u8 = np.zeros((S, S, 3), dtype=np.uint8)
    nrm_u8[..., 0] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrm_u8[..., 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrm_u8[..., 2] = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    valid_inner = cv2.erode(valid_skin.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    nrm_u8[~valid_inner] = (128, 128, 255)
    nrm_u8 = inpaint_uv(nrm_u8.astype(np.float32) / 255.0, valid_inner, valid_inner, dilate_iters=12)
    # Dilate valid border 4px for clean mipmaps
    nrm_path = os.path.join(out_dir, "tex_skin_normal.jpg")
    cv2.imwrite(nrm_path, cv2.cvtColor(nrm_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"  Saved {nrm_path} ({S}x{S} 4K Tangent-Space Pore Normal Map)")

    # 2K Roughness (R) + Subsurface Scattering (G) + Micro-Cavity AO (B)
    SR = 2048
    pos_r = cv2.resize(pos_skin, (SR, SR), interpolation=cv2.INTER_NEAREST)
    lum_r = cv2.resize(lum, (SR, SR), interpolation=cv2.INTER_AREA)
    h_r = cv2.resize(h_pores, (SR, SR), interpolation=cv2.INTER_AREA)
    val_r = cv2.resize(valid_skin.astype(np.uint8), (SR, SR), interpolation=cv2.INTER_NEAREST) > 0

    face_h = max(lm_ymax - lm_ymin, 0.08)
    nx_c = pos_r[..., 0]
    ny_norm = (pos_r[..., 1] - lm_ymin) / face_h  # ~0 chin, ~0.32 lips, ~0.52 nose tip, ~0.72 eyes, ~0.95 forehead
    nz_c = pos_r[..., 2]

    # Anatomical T-zone & lip oil roughness map
    rough = np.full((SR, SR), 0.54, dtype=np.float32)
    # Nose bridge & tip (subtle natural sebum highlight)
    nose_mask = np.exp(-((nx_c / 0.018) ** 2 + ((ny_norm - 0.53) / 0.14) ** 2))
    # Forehead center sheen
    forehead_mask = np.exp(-((nx_c / 0.048) ** 2 + ((ny_norm - 0.88) / 0.14) ** 2))
    # Upper cheekbones sheen
    cheek_l = np.exp(-(((nx_c - 0.042) / 0.025) ** 2 + ((ny_norm - 0.58) / 0.12) ** 2))
    cheek_r = np.exp(-(((nx_c + 0.042) / 0.025) ** 2 + ((ny_norm - 0.58) / 0.12) ** 2))
    # Lips (moist lower/upper vermilion)
    lip_mask = np.exp(-((nx_c / 0.026) ** 2 + ((ny_norm - 0.28) / 0.065) ** 2))

    rough -= 0.16 * nose_mask
    rough -= 0.10 * forehead_mask
    rough -= 0.10 * np.maximum(cheek_l, cheek_r)
    rough -= 0.22 * lip_mask
    # Micro-pores are slightly rougher in valleys, smoother on skin ridges
    rough -= np.clip(h_r * 1.4, -0.06, 0.06)
    # Matte eyebrows, eyelashes, and hair-covered scalp
    hair_matte = np.clip((0.32 - lum_r) / 0.18, 0.0, 1.0)
    rough = rough * (1.0 - hair_matte) + 0.84 * hair_matte
    rough = np.clip(rough, 0.24, 0.88)

    # Subsurface scattering weight (ears, nose, lips, cheeks glow softly)
    ear_mask = np.clip((np.abs(nx_c) - 0.062) / 0.020, 0.0, 1.0) * np.exp(-(((ny_norm - 0.55) / 0.22) ** 2))
    sss = (0.38 + 0.35 * nose_mask + 0.32 * lip_mask + 0.45 * ear_mask + 0.15 * np.maximum(cheek_l, cheek_r)) * (1.0 - hair_matte)
    sss = np.clip(sss, 0.0, 1.0)

    # Micro-cavity AO from pore valleys (very clean, subtle depth)
    cavity = np.clip(0.95 + h_r * 2.2, 0.72, 1.0)

    pbr_u8 = np.zeros((SR, SR, 3), dtype=np.uint8)
    pbr_u8[..., 0] = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    pbr_u8[..., 1] = np.clip(sss * 255.0, 0, 255).astype(np.uint8)
    pbr_u8[..., 2] = np.clip(cavity * 255.0, 0, 255).astype(np.uint8)
    pbr_u8[~val_r] = (140, 90, 245)
    pbr_path = os.path.join(out_dir, "tex_skin_roughness.jpg")
    cv2.imwrite(pbr_path, cv2.cvtColor(pbr_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  Saved {pbr_path} ({SR}x{SR} 2K Roughness/SSS/Cavity Map)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/content/work")
    parser.add_argument("--subject", default="portrait_neutral")
    parser.add_argument("--neutral_img", default=None)
    parser.add_argument("--closed_img", default=None)
    parser.add_argument("--smile_img", default=None)
    parser.add_argument("--mv_json", default=None)
    parser.add_argument("--skin_res", type=int, default=4096)
    args = parser.parse_args()

    t0 = time.time()
    device = "cuda"
    sys.path.insert(0, os.path.join(args.work_dir, "HumanOrbit", "DiffSynth-Studio"))
    from image_utils import compute_initial_mask
    from rembg import new_session
    from gnm.prediction import gnm_loader
    from gnm.shape import gnm_numpy, gnm_pytorch, gnm_udim

    subj_dir = os.path.join(args.work_dir, "outputs", args.subject)
    hd4k_dir = os.path.join(args.work_dir, "hd4k")

    # Prefer 4K/2K Real-ESRGAN portraits if present, fallback to originals
    neutral_4k = os.path.join(hd4k_dir, "portrait_neutral_4k.png")
    closed_2k = os.path.join(hd4k_dir, "portrait_eyes_closed_2k.png")
    smile_2k = os.path.join(hd4k_dir, "portrait_smile_open_2k.png")

    neutral_orig = args.neutral_img or os.path.join(args.work_dir, "input", f"{args.subject}.jpg")
    neutral_src = neutral_4k if os.path.exists(neutral_4k) else neutral_orig
    closed_src = closed_2k if os.path.exists(closed_2k) else (args.closed_img or os.path.join(args.work_dir, "expr_refs", "portrait_eyes_closed.jpg"))
    smile_src = smile_2k if os.path.exists(smile_2k) else (args.smile_img or os.path.join(args.work_dir, "expr_refs", "portrait_smile_open.jpg"))

    print(f"=== [05] BAKE {args.skin_res}px 4K PBR SKIN + 2K EXPR + 1K EYES/TEETH ===")
    print(f"  neutral_src={neutral_src}")
    cam_data = np.load(os.path.join(subj_dir, "vggt_cameras.npz"))
    fit_data = np.load(os.path.join(subj_dir, "gnm_fitted.npz"))
    H_lo, W_lo = int(cam_data["H"]), int(cam_data["W"])

    # High-res projection target matching 4K portrait detail
    W_hd = 2560
    H_hd = int(round(H_lo * (W_hd / float(W_lo))))

    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD,
    )
    gnm_pt = gnm_pytorch.GNM.from_gnm(gnm_np).to(device)
    faces_np = gnm_np.triangles.astype(np.int64)
    tri_uvs_np = gnm_np.triangle_uvs.astype(np.float32)
    tri_tiles = gnm_udim.assign_tiles(gnm_np, gnm_np.triangles)

    with torch.no_grad(), torch.device(device):
        id_t = torch.from_numpy(fit_data["identity"]).float().to(device)
        z_tr = torch.zeros(1, 3, device=device)
        v_neutral = gnm_pt(id_t, torch.from_numpy(fit_data["expr_neutral"]).float().to(device),
                           torch.from_numpy(fit_data["rot_neutral"]).float().to(device), z_tr)[0].cpu().numpy()
        v_closed = gnm_pt(id_t, torch.from_numpy(fit_data["expr_eyes_closed"]).float().to(device),
                          torch.from_numpy(fit_data["rot_eyes_closed"]).float().to(device), z_tr)[0].cpu().numpy()
        v_smile = gnm_pt(id_t, torch.from_numpy(fit_data["expr_smile_open"]).float().to(device),
                         torch.from_numpy(fit_data["rot_smile_open"]).float().to(device), z_tr)[0].cpu().numpy()

    # Compute foreground mask on original 1K portrait (exact match to HumanOrbit framing)
    orig_neutral_bgr = cv2.imread(neutral_orig)
    session = new_session("birefnet-general")
    neutral_mask = compute_initial_mask(orig_neutral_bgr, session)
    del session

    hd_imgs, hd_masks = {}, {}
    for ename, src in [("neutral", neutral_src), ("eyes_closed", closed_src), ("smile_open", smile_src)]:
        actual_src = src if (src and os.path.exists(src)) else neutral_src
        im_hd, mk_hd = preprocess_exact_hd(cv2.imread(actual_src), neutral_mask, W_hd, H_hd)
        hd_imgs[ename] = cv2.cvtColor(im_hd, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        hd_masks[ename] = mk_hd.astype(np.float32) / 255.0

    sw = float(fit_data["world_scale"])
    Rw = fit_data["world_R"].astype(np.float64)
    tw = fit_data["world_t"].astype(np.float64)
    extri_w = cam_data["extrinsics"].astype(np.float64)
    intri_lo = cam_data["intrinsics"].astype(np.float32)
    K0_hd = intri_lo[0].copy()
    K0_hd[0, 0] *= (W_hd / float(W_lo)); K0_hd[0, 2] *= (W_hd / float(W_lo))
    K0_hd[1, 1] *= (H_hd / float(H_lo)); K0_hd[1, 2] *= (H_hd / float(H_lo))

    viewmats = []
    for i in range(len(extri_w)):
        Ri, ti = extri_w[i, :, :3], extri_w[i, :, 3]
        M = np.eye(4, dtype=np.float32)
        M[:3, :3] = (Ri @ Rw).astype(np.float32)
        M[:3, 3] = ((Ri @ tw + ti) / sw).astype(np.float32)
        viewmats.append(M)
    viewmats = np.stack(viewmats)

    # Prefer 2x super-resolved orbit views if available
    orbit_2x_dir = os.path.join(subj_dir, "orbit_2x")
    use_2x_orbit = os.path.isdir(os.path.join(orbit_2x_dir, "images_segmented")) and len(glob.glob(os.path.join(orbit_2x_dir, "images_segmented", "*.jpg"))) > 0
    orbit_dir = orbit_2x_dir if use_2x_orbit else os.path.join(subj_dir, "orbit")
    orb_imgs_chk = sorted(glob.glob(os.path.join(orbit_dir, "images_segmented", "*.jpg")))
    if orb_imgs_chk:
        _im_chk = cv2.imread(orb_imgs_chk[0])
        orb_scale = float(_im_chk.shape[1]) / float(W_lo)
    else:
        orb_scale = 2.0 if use_2x_orbit else 1.0
    print(f"  Using orbit source: {orbit_dir} (scale={orb_scale:.3f}x)")

    TEX_S = args.skin_res
    skin_mask = (tri_tiles == int(gnm_udim.UdimTile.SKIN))
    n_neutral = compute_vertex_normals(v_neutral, faces_np)
    pos_skin, nrm_skin, val_skin = rasterize_uv_gbuffer_fast(v_neutral, n_neutral, faces_np, tri_uvs_np, skin_mask, TEX_S)

    # Prefer aligned 2K/4K Multi-Angle Studio Portraits (top crown, left, right, back!) over blurry 480P orbit!
    mv_json_path = args.mv_json or os.path.join(subj_dir, "mv_2k_aligned", "mv_aligned.json")
    has_mv = os.path.exists(mv_json_path)

    acc_rgb = np.zeros((TEX_S, TEX_S, 3), dtype=np.float32)
    acc_w = np.zeros((TEX_S, TEX_S), dtype=np.float32)
    # When multi-angle portraits exist, keep front projection strictly to the central frontal core (cos^7, min_cos=0.45)
    # so grazing front pixels NEVER overpower 45°/90° side-cheek portraits and wipe out side-face pores!
    front_w_mul = 65.0 if has_mv else 180.0
    front_cos_p = 7.0 if has_mv else 4.0
    front_min_cos = 0.45 if has_mv else 0.22
    rgb_f, w_f = project_view_to_uv(pos_skin, nrm_skin, val_skin, v_neutral, faces_np, hd_imgs["neutral"], hd_masks["neutral"],
                                    viewmats[0], K0_hd, device=device, weight_mul=front_w_mul, cos_power=front_cos_p, min_cos=front_min_cos, z_tol=0.004)
    acc_rgb += rgb_f * w_f[..., None]; acc_w += w_f
    front_hit = w_f > 0.5

    if has_mv:
        import json as _json
        with open(mv_json_path) as _f:
            mv_data = _json.load(_f)
        mv_views = [v for v in mv_data.get("views", []) if float(v.get("iou", 0.0)) >= 0.80]
        print(f"  [05] Baking 4K UV from {len(mv_views)} aligned 2K multi-angle studio portraits (Balanced Winner-Take-Most cos^6.5)!")
        for mv in mv_views:
            im = cv2.cvtColor(cv2.imread(mv["image"]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mk = cv2.imread(mv["mask"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            E_mv = np.array(mv["viewmat_gnm"], dtype=np.float32)
            K_mv = np.array(mv["K"], dtype=np.float32)
            w_mul = 55.0 * (float(mv["iou"]) ** 2)
            rm, wm = project_view_to_uv(pos_skin, nrm_skin, val_skin, v_neutral, faces_np, im, mk,
                                        E_mv, K_mv, device=device, weight_mul=w_mul, cos_power=6.5, min_cos=0.22, z_tol=0.0070)
            ov = front_hit & (wm > 0.05)
            if ov.sum() > 800:
                ratio = np.clip(np.median(rgb_f[ov], axis=0) / np.maximum(np.median(rm[ov], axis=0), 0.05), 0.88, 1.14)
                rm = np.clip(rm * ratio[None, None, :], 0.0, 1.0)
            acc_rgb += rm * wm[..., None]; acc_w += wm
            print(f"    + Baked {mv['id']:15s} (IoU={mv['iou']:.3f}, hit={(wm > 0.05).sum():7d} px)")

    orbit_img_paths = sorted(glob.glob(os.path.join(orbit_dir, "images_segmented", "*.jpg")))
    orbit_mk_paths = sorted(glob.glob(os.path.join(orbit_dir, "masks", "*.png")))
    N_orb = len(orbit_img_paths)
    if N_orb > 1 and (not has_mv or N_orb > 20):
        # For real/AI multi-angle photo sets without mv_aligned.json, bake ALL views 1..N_orb-1!
        if (not has_mv) and N_orb <= 40:
            sample_ois = list(range(1, N_orb))
            cos_p = 7.0
        else:
            sample_ois = sorted(set(int(round(x)) for x in np.linspace(3, max(3, N_orb - 4), 15)))
            cos_p = 5.0
        orb_w_mul = 0.015 if has_mv else 2.5  # Tiny crevice fallback if mv_aligned exists; crisp multi-view otherwise!
        for oi in sample_ois:
            im = cv2.cvtColor(cv2.imread(orbit_img_paths[oi]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mk = cv2.imread(orbit_mk_paths[oi], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            Ki = intri_lo[oi].copy()
            Ki[0, 0] *= orb_scale; Ki[0, 2] *= orb_scale
            Ki[1, 1] *= orb_scale; Ki[1, 2] *= orb_scale
            ro, wo = project_view_to_uv(pos_skin, nrm_skin, val_skin, v_neutral, faces_np, im, mk,
                                        viewmats[oi], Ki, device=device, weight_mul=orb_w_mul, cos_power=cos_p, min_cos=0.24, z_tol=0.006)
            ov = front_hit & (wo > 0.002)
            if ov.sum() > 800:
                ratio = np.clip(np.median(rgb_f[ov], axis=0) / np.maximum(np.median(ro[ov], axis=0), 0.05), 0.85, 1.18)
                ro = np.clip(ro * ratio[None, None, :], 0.0, 1.0)
            acc_rgb += ro * wo[..., None]; acc_w += wo

    skin_hit = acc_w > 1e-4
    skin_raw = np.zeros_like(acc_rgb)
    skin_raw[skin_hit] = acc_rgb[skin_hit] / acc_w[skin_hit][..., None]
    tex_skin_neutral = inpaint_uv(skin_raw, skin_hit, val_skin, dilate_iters=16)
    cv2.imwrite(os.path.join(args.work_dir, "tex_skin_neutral.jpg"),
                cv2.cvtColor(tex_skin_neutral, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"  Saved tex_skin_neutral.jpg ({TEX_S}x{TEX_S}, coverage={skin_hit.sum()/val_skin.sum()*100:.1f}%, t={time.time()-t0:.1f}s)")

    # Synthesize 4K tangent-space micro-pore normal map & 2K PBR roughness/SSS/cavity map
    lm_pts_n = v_neutral[fit_data["landmark_indices"].astype(np.int64)]
    synthesize_4k_pbr_maps(tex_skin_neutral, pos_skin, val_skin, lm_pts_n, args.work_dir)

    # 2K Dynamic Blink & Smile Expression Maps (4x sharper than before)
    TEX_EXPR = 2048
    skin_base_2k = cv2.resize(tex_skin_neutral, (TEX_EXPR, TEX_EXPR), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    for ename, v_pose in [("eyes_closed", v_closed), ("smile_open", v_smile)]:
        n_p = compute_vertex_normals(v_pose, faces_np)
        pos_p, nrm_p, val_p = rasterize_uv_gbuffer_fast(v_pose, n_p, faces_np, tri_uvs_np, skin_mask, TEX_EXPR)
        rp, wp = project_view_to_uv(pos_p, nrm_p, val_p, v_pose, faces_np, hd_imgs[ename], hd_masks[ename],
                                    viewmats[0], K0_hd, device=device, weight_mul=1.0, cos_power=2.0, min_cos=0.22, z_tol=0.004)
        # Match overall skin exposure to neutral map & feather widely so zero seam appears on cheeks
        ov_p = wp > 0.35
        if ov_p.sum() > 2000:
            ratio_p = np.clip(np.median(skin_base_2k[ov_p], axis=0) / np.maximum(np.median(rp[ov_p], axis=0), 0.05), 0.90, 1.12)
            rp = np.clip(rp * ratio_p[None, None, :], 0.0, 1.0)
        alpha = cv2.GaussianBlur(np.clip(wp * 3.0, 0.0, 1.0), (51, 51), 16.0)
        blended = rp * alpha[..., None] + skin_base_2k * (1.0 - alpha[..., None])
        cv2.imwrite(os.path.join(args.work_dir, f"tex_skin_{ename}.jpg"),
                    cv2.cvtColor(np.clip(blended * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
        print(f"  Saved tex_skin_{ename}.jpg ({TEX_EXPR}x{TEX_EXPR})")

    # 1K Real UV Teeth & Gums
    teeth_mask = (tri_tiles == int(gnm_udim.UdimTile.TEETH_AND_GUMS))
    n_smile = compute_vertex_normals(v_smile, faces_np)
    pos_t, nrm_t, val_t = rasterize_uv_gbuffer_fast(v_smile, n_smile, faces_np, tri_uvs_np, teeth_mask, 1024)
    rt, wt = project_view_to_uv(pos_t, nrm_t, val_t, v_smile, faces_np, hd_imgs["smile_open"], hd_masks["smile_open"],
                                viewmats[0], K0_hd, device=device, weight_mul=1.0, cos_power=1.5, min_cos=0.10, z_tol=0.006)
    t_hit = wt > 1e-4
    t_base = np.full((1024, 1024, 3), np.array([0.84, 0.80, 0.74], dtype=np.float32))
    t_base[t_hit] = rt[t_hit]
    cv2.imwrite(os.path.join(args.work_dir, "tex_teeth.jpg"),
                cv2.cvtColor(inpaint_uv(t_base, t_hit, val_t, dilate_iters=10), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])

    # 1K Photographic Eyeballs
    for side_name, u_id in [("left", int(gnm_udim.UdimTile.LEFT_EYE_EXTERIOR)), ("right", int(gnm_udim.UdimTile.RIGHT_EYE_EXTERIOR))]:
        emask = (tri_tiles == u_id)
        pos_e, nrm_e, val_e = rasterize_uv_gbuffer_fast(v_neutral, n_neutral, faces_np, tri_uvs_np, emask, 1024)
        re, we = project_view_to_uv(pos_e, nrm_e, val_e, v_neutral, faces_np, hd_imgs["neutral"], hd_masks["neutral"],
                                    viewmats[0], K0_hd, device=device, weight_mul=1.0, cos_power=1.0, min_cos=0.15, z_tol=0.004)
        e_hit = we > 1e-4
        e_base = np.full((1024, 1024, 3), np.array([0.82, 0.79, 0.77], dtype=np.float32))
        e_base[e_hit] = re[e_hit]
        cv2.imwrite(os.path.join(args.work_dir, f"tex_eye_{side_name}.jpg"),
                    cv2.cvtColor(inpaint_uv(e_base, e_hit, val_e, dilate_iters=10), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"=== [05] ALL 8 4K/2K/1K PBR TEXTURES BAKED IN {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
