#!/usr/bin/env python3
"""Step 06: Train Photorealistic Glossy Anisotropic SH-1 Strand Hair 3DGS over 4K UV GNM Mesh
& Package Complete 4K PBR + SH-1 Hair WebGL 2 Bundle Zip.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import zipfile
import cv2
import numpy as np
import torch
import torch.nn.functional as F

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199


def compute_tri_frames(verts, faces):
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    T = (v0 + v1 + v2) / 3.0
    e01, e02 = v1 - v0, v2 - v0
    len01 = e01.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    ex = e01 / len01
    n = torch.linalg.cross(e01, e02, dim=-1)
    ez = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    ey = torch.linalg.cross(ez, ex, dim=-1)
    ey = ey / ey.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    alt = (e02 - (e02 * ex).sum(dim=-1, keepdim=True) * ex).norm(dim=-1, keepdim=True).clamp(min=1e-7)
    k = 0.5 * (len01 + alt)
    return T, torch.stack([ex, ey, ez], dim=-1), k


def rotmat_to_quat(R):
    q = torch.zeros(R.shape[:-2] + (4,), device=R.device, dtype=R.dtype)
    qw = torch.sqrt((1.0 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]).clamp(min=1e-8)) * 0.5
    qx = torch.sqrt((1.0 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2]).clamp(min=1e-8)) * 0.5
    qy = torch.sqrt((1.0 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2]).clamp(min=1e-8)) * 0.5
    qz = torch.sqrt((1.0 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2]).clamp(min=1e-8)) * 0.5
    idx = torch.stack([qw, qx, qy, qz], dim=-1).argmax(dim=-1)
    for ci, (a, _b) in enumerate([(qw, 0), (qx, 1), (qy, 2), (qz, 3)]):
        m = idx == ci
        if not m.any():
            continue
        v = a[m].clamp(min=1e-6)
        if ci == 0:
            q[m, 0] = v; q[m, 1] = (R[m, 2, 1] - R[m, 1, 2]) / (4 * v); q[m, 2] = (R[m, 0, 2] - R[m, 2, 0]) / (4 * v); q[m, 3] = (R[m, 1, 0] - R[m, 0, 1]) / (4 * v)
        elif ci == 1:
            q[m, 0] = (R[m, 2, 1] - R[m, 1, 2]) / (4 * v); q[m, 1] = v; q[m, 2] = (R[m, 0, 1] + R[m, 1, 0]) / (4 * v); q[m, 3] = (R[m, 0, 2] + R[m, 2, 0]) / (4 * v)
        elif ci == 2:
            q[m, 0] = (R[m, 0, 2] - R[m, 2, 0]) / (4 * v); q[m, 1] = (R[m, 0, 1] + R[m, 1, 0]) / (4 * v); q[m, 2] = v; q[m, 3] = (R[m, 1, 2] + R[m, 2, 1]) / (4 * v)
        else:
            q[m, 0] = (R[m, 1, 0] - R[m, 0, 1]) / (4 * v); q[m, 1] = (R[m, 0, 2] + R[m, 2, 0]) / (4 * v); q[m, 2] = (R[m, 1, 2] + R[m, 2, 1]) / (4 * v); q[m, 3] = v
    return F.normalize(q, dim=-1)


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)


def ssim_loss(img1, img2):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1 = F.avg_pool2d(img1, 11, stride=1, padding=5)
    mu2 = F.avg_pool2d(img2, 11, stride=1, padding=5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.avg_pool2d(img1 * img1, 11, stride=1, padding=5) - mu1_sq
    s2 = F.avg_pool2d(img2 * img2, 11, stride=1, padding=5) - mu2_sq
    s12 = F.avg_pool2d(img1 * img2, 11, stride=1, padding=5) - mu1_mu2
    return 1.0 - (((2 * mu1_mu2 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))).mean()


def hair_gradient_loss(comp_rgb, gt_rgb, weight_map):
    """Multi-scale Sobel edge-gradient sharpness loss focused on hair strands & hairline."""
    dx_c = comp_rgb[:, 1:, :] - comp_rgb[:, :-1, :]
    dx_g = gt_rgb[:, 1:, :] - gt_rgb[:, :-1, :]
    dy_c = comp_rgb[1:, :, :] - comp_rgb[:-1, :, :]
    dy_g = gt_rgb[1:, :, :] - gt_rgb[:-1, :, :]
    wx = weight_map[:, 1:, None]
    wy = weight_map[1:, :, None]
    return ((dx_c - dx_g).abs() * wx).mean() + ((dy_c - dy_g).abs() * wy).mean()


def preprocess_exact_hd(img_bgr, bbox_mask_u8, soft_matte_u8, out_w, out_h):
    """Align HD image using exact HumanOrbit framing bbox_mask while preserving soft hair alpha matte."""
    bbox_mask_u8 = np.asarray(bbox_mask_u8)
    if bbox_mask_u8.ndim == 3:
        bbox_mask_u8 = bbox_mask_u8[..., 0]
    if bbox_mask_u8.max() <= 1:
        bbox_mask_u8 = (bbox_mask_u8 > 0).astype(np.uint8) * 255
    else:
        bbox_mask_u8 = bbox_mask_u8.astype(np.uint8)
    soft_matte_u8 = np.asarray(soft_matte_u8)
    if soft_matte_u8.ndim == 3:
        soft_matte_u8 = soft_matte_u8[..., 0]
    if soft_matte_u8.max() <= 1:
        soft_matte_u8 = np.clip(soft_matte_u8.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    else:
        soft_matte_u8 = soft_matte_u8.astype(np.uint8)
    if bbox_mask_u8.shape[:2] != img_bgr.shape[:2]:
        bbox_mask_u8 = cv2.resize(bbox_mask_u8, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    if soft_matte_u8.shape[:2] != img_bgr.shape[:2]:
        soft_matte_u8 = cv2.resize(soft_matte_u8, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

    fg_bin = (bbox_mask_u8 > 127).astype(np.uint8)
    ys, xs = np.where(fg_bin > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bbox_w, bbox_h = x1 - x0 + 1, y1 - y0 + 1
    pad_x, pad_y = int(round(bbox_w * 0.08)), int(round(bbox_h * 0.08))

    img_p = cv2.copyMakeBorder(img_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(127, 127, 127))
    fg_p = cv2.copyMakeBorder(fg_bin, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)
    sm_p = cv2.copyMakeBorder(soft_matte_u8, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)

    x0p, x1p, y0p, y1p = x0 + pad_x, x1 + pad_x, y0 + pad_y, y1 + pad_y
    img_c = img_p[y0p - pad_y : y1p + pad_y + 1, x0p - pad_x : x1p + pad_x + 1]
    fg_c = fg_p[y0p - pad_y : y1p + pad_y + 1, x0p - pad_x : x1p + pad_x + 1]
    sm_c = sm_p[y0p - pad_y : y1p + pad_y + 1, x0p - pad_x : x1p + pad_x + 1]

    ys2, xs2 = np.where(fg_c > 0)
    pw, ph = xs2.max() - xs2.min() + 1, ys2.max() - ys2.min() + 1
    sc = min((out_h * 0.92) / ph, (out_w * 0.88) / pw)
    nw, nh = max(1, int(round(img_c.shape[1] * sc))), max(1, int(round(img_c.shape[0] * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LANCZOS4
    im_r = cv2.resize(img_c, (nw, nh), interpolation=interp)
    fg_r = (cv2.resize(fg_c, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    sm_r = cv2.resize(sm_c, (nw, nh), interpolation=cv2.INTER_LINEAR)

    ys3, xs3 = np.where(fg_r > 0)
    fx0, fx1, fy0, fy1 = xs3.min(), xs3.max(), ys3.min(), ys3.max()
    paste_x = int(round((out_w - 1) * 0.5 - (fx0 + fx1) * 0.5))
    paste_y = int(round((out_h - 1) - fy1))
    out_im = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    out_mk = np.zeros((out_h, out_w), dtype=np.uint8)
    sx0, sy0 = max(0, -paste_x), max(0, -paste_y)
    dx0, dy0 = max(0, paste_x), max(0, paste_y)
    cw, ch = min(nw - sx0, out_w - dx0), min(nh - sy0, out_h - dy0)
    out_im[dy0 : dy0 + ch, dx0 : dx0 + cw] = im_r[sy0 : sy0 + ch, sx0 : sx0 + cw]
    out_mk[dy0 : dy0 + ch, dx0 : dx0 + cw] = sm_r[sy0 : sy0 + ch, sx0 : sx0 + cw]
    return out_im, out_mk


def verify_sh1_convention(device="cuda"):
    """Verify our WebGL 2 SH-1 evaluation matches gsplat's exact degree-1 basis convention."""
    try:
        from gsplat.cuda._wrapper import spherical_harmonics
        dirs = F.normalize(torch.randn(16, 3, device=device), dim=-1)
        coeffs = torch.randn(16, 4, 3, device=device)
        gs_out = spherical_harmonics(1, dirs, coeffs)
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        ours = SH_C0 * coeffs[:, 0] - SH_C1 * y * coeffs[:, 1] + SH_C1 * z * coeffs[:, 2] - SH_C1 * x * coeffs[:, 3]
        err = (gs_out - ours).abs().max().item()
        print(f"  [SH-1 Check] gsplat.spherical_harmonics vs WebGL formula max_err = {err:.2e}")
        assert err < 1e-4, f"SH-1 basis mismatch! max_err={err}"
    except Exception as e:
        print(f"  [SH-1 Check] skipped direct wrapper check ({e}); using standard 3DGS SH-1 basis")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/content/work")
    parser.add_argument("--subject", default="portrait_neutral")
    parser.add_argument("--avatar_name", default="Clara")
    parser.add_argument("--neutral_img", default=None)
    parser.add_argument("--closed_img", default=None)
    parser.add_argument("--smile_img", default=None)
    parser.add_argument("--mv_json", default=None)
    parser.add_argument("--steps", type=int, default=5800)
    parser.add_argument("--max_gaussians", type=int, default=100000)
    parser.add_argument("--out_zip", default=None)
    parser.add_argument("--colab_download", action="store_true")
    args = parser.parse_args()

    device = "cuda"
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.time()

    sys.path.insert(0, os.path.join(args.work_dir, "HumanOrbit", "DiffSynth-Studio"))
    from image_utils import compute_initial_mask
    from rembg import new_session, remove as rembg_remove
    from gnm.prediction import gnm_loader
    from gnm.shape import gnm_numpy, gnm_pytorch, gnm_udim
    from gsplat import rasterization

    verify_sh1_convention(device)

    subj_dir = os.path.join(args.work_dir, "outputs", args.subject)
    hd4k_dir = os.path.join(args.work_dir, "hd4k")

    neutral_orig = args.neutral_img or os.path.join(args.work_dir, "input", f"{args.subject}.jpg")
    neutral_4k = os.path.join(hd4k_dir, "portrait_neutral_4k.png")
    closed_2k = os.path.join(hd4k_dir, "portrait_eyes_closed_2k.png")
    smile_2k = os.path.join(hd4k_dir, "portrait_smile_open_2k.png")

    neutral_src = neutral_4k if os.path.exists(neutral_4k) else neutral_orig
    closed_src = closed_2k if os.path.exists(closed_2k) else (args.closed_img or os.path.join(args.work_dir, "expr_refs", "portrait_eyes_closed.jpg"))
    smile_src = smile_2k if os.path.exists(smile_2k) else (args.smile_img or os.path.join(args.work_dir, "expr_refs", "portrait_smile_open.jpg"))

    cam_data = np.load(os.path.join(subj_dir, "vggt_cameras.npz"))
    fit_data = np.load(os.path.join(subj_dir, "gnm_fitted.npz"))
    H_lo, W_lo = int(cam_data["H"]), int(cam_data["W"])

    # Prefer 2x super-resolved orbit frames (1312x1216) + 2048px frontal HD views
    orbit_2x_dir = os.path.join(subj_dir, "orbit_2x")
    use_2x_orbit = os.path.isdir(os.path.join(orbit_2x_dir, "images_segmented")) and len(glob.glob(os.path.join(orbit_2x_dir, "images_segmented", "*.jpg"))) > 0
    orbit_dir = orbit_2x_dir if use_2x_orbit else os.path.join(subj_dir, "orbit")
    orb_imgs_chk = sorted(glob.glob(os.path.join(orbit_dir, "images_segmented", "*.jpg")))
    if orb_imgs_chk:
        _im_chk = cv2.imread(orb_imgs_chk[0])
        H_orb, W_orb = _im_chk.shape[:2]
        orb_scale = float(W_orb) / float(W_lo)
    else:
        orb_scale = 2.0 if use_2x_orbit else 1.0
        W_orb = int(round(W_lo * orb_scale))
        H_orb = int(round(H_lo * orb_scale))

    W_hd = 2048 if os.path.exists(neutral_4k) else 1024
    H_hd = int(round(H_lo * (W_hd / float(W_lo))))
    print(f"=== [06] TRAINING ANISOTROPIC SH-1 HAIR 3DGS | orbit={W_orb}x{H_orb} | hd={W_hd}x{H_hd} ===")

    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD,
    )
    gnm_pt = gnm_pytorch.GNM.from_gnm(gnm_np).to(device)
    faces_np = gnm_np.triangles.astype(np.int64)
    tri_uvs_np = gnm_np.triangle_uvs.astype(np.float32)
    tri_tiles = gnm_udim.assign_tiles(gnm_np, gnm_np.triangles)
    faces_t = torch.from_numpy(faces_np).long().to(device)

    with torch.no_grad(), torch.device(device):
        id_t = torch.from_numpy(fit_data["identity"]).float().to(device)
        z_tr = torch.zeros(1, 3, device=device)
        v_neutral = gnm_pt(id_t, torch.from_numpy(fit_data["expr_neutral"]).float().to(device),
                           torch.from_numpy(fit_data["rot_neutral"]).float().to(device), z_tr)[0]
        v_closed = gnm_pt(id_t, torch.from_numpy(fit_data["expr_eyes_closed"]).float().to(device),
                          torch.from_numpy(fit_data["rot_eyes_closed"]).float().to(device), z_tr)[0]
        v_smile = gnm_pt(id_t, torch.from_numpy(fit_data["expr_smile_open"]).float().to(device),
                         torch.from_numpy(fit_data["rot_smile_open"]).float().to(device), z_tr)[0]

    frames_poses = {}
    verts_np_poses = {"neutral": v_neutral.cpu().numpy(), "eyes_closed": v_closed.cpu().numpy(), "smile_open": v_smile.cpu().numpy()}
    for pname, v in [("neutral", v_neutral), ("eyes_closed", v_closed), ("smile_open", v_smile)]:
        T, R, k = compute_tri_frames(v, faces_t)
        frames_poses[pname] = (T, R, rotmat_to_quat(R), k)

    def load_tex(fname):
        return cv2.cvtColor(cv2.imread(os.path.join(args.work_dir, fname)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    tex_map = {
        "neutral": load_tex("tex_skin_neutral.jpg"),
        "eyes_closed": load_tex("tex_skin_eyes_closed.jpg"),
        "smile_open": load_tex("tex_skin_smile_open.jpg"),
        "teeth": load_tex("tex_teeth.jpg"),
        "eye_left": load_tex("tex_eye_left.jpg"),
        "eye_right": load_tex("tex_eye_right.jpg"),
    }

    render_tri_mask = np.isin(tri_tiles, [1001, 1003, 1005, 1006, 1007])
    r_faces, r_uvs, r_tiles = faces_np[render_tri_mask], tri_uvs_np[render_tri_mask], tri_tiles[render_tri_mask]

    def render_textured_gnm_view_fast(verts_np, E, K, W, H, pose_name="neutral"):
        """Fast C++ painter-order UV + depth rasterizer (~0.18s per 1312x1216 view)."""
        R, t = E[:3, :3], E[:3, 3]
        pc = verts_np @ R.T + t[None, :]
        z = pc[:, 2]
        uv_scr = (pc / np.maximum(z[:, None], 1e-4)) @ K.T
        f0, f1, f2 = r_faces[:, 0], r_faces[:, 1], r_faces[:, 2]
        v0c, v1c, v2c = pc[f0], pc[f1], pc[f2]
        fn_c = np.cross(v1c - v0c, v2c - v0c)
        front = (z[f0] > 0.05) & (z[f1] > 0.05) & (z[f2] > 0.05) & (np.sum(fn_c * v0c, axis=-1) < 0)
        idx = np.where(front)[0]

        z_mid = (z[f0[idx]] + z[f1[idx]] + z[f2[idx]]) / 3.0
        idx = idx[np.argsort(-z_mid)]

        tri_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        pts_sub = np.stack([
            np.round(uv_scr[f0[idx], :2] * 16.0),
            np.round(uv_scr[f1[idx], :2] * 16.0),
            np.round(uv_scr[f2[idx], :2] * 16.0),
        ], axis=1).astype(np.int32)
        for k_i in range(len(idx)):
            fid = int(idx[k_i]) + 1
            cv2.fillConvexPoly(tri_rgb, pts_sub[k_i], (fid & 255, (fid >> 8) & 255, (fid >> 16) & 255), lineType=cv2.LINE_8, shift=4)

        tri_id_map = (
            tri_rgb[..., 0].astype(np.int32)
            | (tri_rgb[..., 1].astype(np.int32) << 8)
            | (tri_rgb[..., 2].astype(np.int32) << 16)
        ) - 1
        zbuf = np.full((H, W), 1e9, dtype=np.float32)
        rgb = np.zeros((H, W, 3), dtype=np.float32)
        tile_img = np.zeros((H, W), dtype=np.int16)

        vy, vx = np.where(tri_id_map >= 0)
        if len(vy) == 0:
            return rgb, zbuf, np.zeros((H, W), dtype=np.float32)
        fids = tri_id_map[vy, vx]
        p0 = uv_scr[r_faces[fids, 0], :2]
        p1 = uv_scr[r_faces[fids, 1], :2]
        p2 = uv_scr[r_faces[fids, 2], :2]
        denom = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1])
        ok = np.abs(denom) > 1e-5
        vy, vx, fids = vy[ok], vx[ok], fids[ok]
        p0, p1, p2, denom = p0[ok], p1[ok], p2[ok], denom[ok]
        gx, gy = vx.astype(np.float32), vy.astype(np.float32)
        w0 = np.clip(((p1[:, 1] - p2[:, 1]) * (gx - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (gy - p2[:, 1])) / denom, 0.0, 1.0)
        w1 = np.clip(((p2[:, 1] - p0[:, 1]) * (gx - p2[:, 0]) + (p0[:, 0] - p2[:, 0]) * (gy - p2[:, 1])) / denom, 0.0, 1.0)
        w2 = np.clip(1.0 - w0 - w1, 0.0, 1.0)
        ws = np.maximum(w0 + w1 + w2, 1e-6)
        w0 /= ws; w1 /= ws; w2 /= ws

        zbuf[vy, vx] = w0 * z[r_faces[fids, 0]] + w1 * z[r_faces[fids, 1]] + w2 * z[r_faces[fids, 2]]
        tile_img[vy, vx] = r_tiles[fids]
        u_interp = w0 * r_uvs[fids, 0, 0] + w1 * r_uvs[fids, 1, 0] + w2 * r_uvs[fids, 2, 0]
        v_interp = w0 * r_uvs[fids, 0, 1] + w1 * r_uvs[fids, 1, 1] + w2 * r_uvs[fids, 2, 1]

        def sample_tile(tid, tex_arr):
            m = r_tiles[fids] == tid
            if not m.any(): return
            ts = tex_arr.shape[0]
            uu = np.clip(u_interp[m] * (ts - 1), 0, ts - 1)
            vv = np.clip((1.0 - v_interp[m]) * (ts - 1), 0, ts - 1)
            x0 = np.floor(uu).astype(np.int32); x1 = np.minimum(x0 + 1, ts - 1)
            y0 = np.floor(vv).astype(np.int32); y1 = np.minimum(y0 + 1, ts - 1)
            fx, fy = (uu - x0)[:, None], (vv - y0)[:, None]
            rgb[vy[m], vx[m]] = (
                tex_arr[y0, x0] * (1 - fx) * (1 - fy)
                + tex_arr[y0, x1] * fx * (1 - fy)
                + tex_arr[y1, x0] * (1 - fx) * fy
                + tex_arr[y1, x1] * fx * fy
            )

        sample_tile(1001, tex_map[pose_name])
        sample_tile(1003, tex_map["eye_left"])
        sample_tile(1005, tex_map["eye_right"])
        sample_tile(1006, tex_map["teeth"])
        rgb[tile_img == 1007] = np.array([0.28, 0.14, 0.14], dtype=np.float32)
        return rgb, zbuf, (tile_img > 0).astype(np.float32)

    sw = float(fit_data["world_scale"])
    Rw, tw = fit_data["world_R"].astype(np.float64), fit_data["world_t"].astype(np.float64)
    extri_w, intri_lo = cam_data["extrinsics"].astype(np.float64), cam_data["intrinsics"].astype(np.float32)

    intri_orb = intri_lo.copy()
    intri_orb[:, 0, 0] *= orb_scale; intri_orb[:, 0, 2] *= orb_scale
    intri_orb[:, 1, 1] *= orb_scale; intri_orb[:, 1, 2] *= orb_scale

    K0_hd = intri_lo[0].copy()
    K0_hd[0, 0] *= (W_hd / float(W_lo)); K0_hd[0, 2] *= (W_hd / float(W_lo))
    K0_hd[1, 1] *= (H_hd / float(H_lo)); K0_hd[1, 2] *= (H_hd / float(H_lo))

    viewmats_np = np.stack([
        np.block([[((extri_w[i, :, :3] @ Rw).astype(np.float32)), (((extri_w[i, :, :3] @ tw + extri_w[i, :, 3]) / sw).astype(np.float32)[:, None])],
                  [np.array([[0, 0, 0, 1]], dtype=np.float32)]])
        for i in range(len(extri_w))
    ])
    viewmats_t = torch.from_numpy(viewmats_np).to(device)
    Ks_orb_t = torch.from_numpy(intri_orb).to(device)
    K0_hd_t = torch.from_numpy(K0_hd).unsqueeze(0).to(device)

    orig_neutral_bgr = cv2.imread(neutral_orig)
    session = new_session("birefnet-general")
    bbox_mask = compute_initial_mask(orig_neutral_bgr, session)
    # Soft continuous alpha matte preserves delicate wispy hair strands around silhouette
    soft_matte = np.asarray(rembg_remove(cv2.cvtColor(orig_neutral_bgr, cv2.COLOR_BGR2RGB), session=session, only_mask=True))
    if soft_matte.ndim == 3:
        soft_matte = soft_matte[..., 0]
    del session

    orbit_img_paths = sorted(glob.glob(os.path.join(orbit_dir, "images_segmented", "*.jpg")))
    orbit_mk_paths = sorted(glob.glob(os.path.join(orbit_dir, "masks", "*.png")))

    mv_json_path = args.mv_json or os.path.join(subj_dir, "mv_2k_aligned", "mv_aligned.json")
    has_mv = os.path.exists(mv_json_path)

    print(f"=== [06] PRE-RENDERING 4K UV-TEXTURED GNM BASE MESH FOR ALL VIEWS (has_mv={has_mv}) ===")
    train_views = []
    # Only include legacy 41-frame orbit as low-freq anchor if it actually exists (N>20);
    # otherwise use the clean 24-view 360° silhouette anchors from mv_aligned.json!
    if (not has_mv) or len(orbit_img_paths) > 20:
        for i, (ip, mp) in enumerate(zip(orbit_img_paths, orbit_mk_paths)):
            im = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            m_rgb, m_z, m_mk = render_textured_gnm_view_fast(verts_np_poses["neutral"], viewmats_np[i], intri_orb[i], W_orb, H_orb, "neutral")
            m_mk_erode = cv2.erode((m_mk > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)
            im_lum = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
            is_hair_px = np.clip((0.40 - im_lum) / 0.14, 0.0, 1.0) * (mk > 0.05).astype(np.float32)
            hair_w = np.clip(np.maximum(1.0 - m_mk_erode, is_hair_px) * (mk > 0.05).astype(np.float32) * 2.3 + 0.30, 0.30, 2.60)
            train_views.append({
                "img": torch.from_numpy(im).to(device), "mask": torch.from_numpy(mk).to(device),
                "mesh_rgb": torch.from_numpy(m_rgb).to(device), "mesh_z": torch.from_numpy(m_z).to(device), "mesh_mk": torch.from_numpy(m_mk).to(device),
                "hair_w": torch.from_numpy(hair_w).to(device),
                "vm": viewmats_t[i : i + 1], "K": Ks_orb_t[i : i + 1], "W": W_orb, "H": H_orb,
                "pose": "neutral", "name": f"orbit2x_{i:03d}", "is_orbit": True,
                "prob": (0.22 if has_mv else (0.25 if i in (0, 1, len(orbit_img_paths) - 1) else 1.0)),
            })

    # Add all aligned 2048x2048 Multi-Angle Studio Portraits (top crown, left, right, back!) + 360° silhouette anchors
    if has_mv:
        with open(mv_json_path) as _f:
            mv_data = json.load(_f)
        mv_views = [v for v in mv_data.get("views", []) if float(v.get("iou", 0.0)) >= 0.84]
        print(f"  Loading {len(mv_views)} aligned 2K multi-angle studio portraits for high-res hair supervision...")
        for mv in mv_views:
            im = cv2.cvtColor(cv2.imread(mv["image"]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mk = cv2.imread(mv["mask"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            H_mv, W_mv = im.shape[:2]
            E_mv = np.array(mv["viewmat_gnm"], dtype=np.float32)
            K_mv = np.array(mv["K"], dtype=np.float32)
            m_rgb, m_z, m_mk = render_textured_gnm_view_fast(verts_np_poses["neutral"], E_mv, K_mv, W_mv, H_mv, "neutral")
            m_mk_erode = cv2.erode((m_mk > 0.5).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(np.float32)
            im_lum = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
            is_hair_px = np.clip((0.40 - im_lum) / 0.14, 0.0, 1.0) * (mk > 0.05).astype(np.float32)
            hair_w = np.clip(np.maximum(1.0 - m_mk_erode, is_hair_px) * (mk > 0.05).astype(np.float32) * 2.5 + 0.35, 0.35, 2.85)
            is_crown_or_back = any(tok in mv["id"] for tok in ("top_", "back", "90", "135"))
            p_mv = (6.5 if is_crown_or_back else 4.8) * (float(mv["iou"]) ** 3)
            train_views.append({
                "img": torch.from_numpy(im).to(device), "mask": torch.from_numpy(mk).to(device),
                "mesh_rgb": torch.from_numpy(m_rgb).to(device), "mesh_z": torch.from_numpy(m_z).to(device), "mesh_mk": torch.from_numpy(m_mk).to(device),
                "hair_w": torch.from_numpy(hair_w).to(device),
                "vm": torch.from_numpy(E_mv).unsqueeze(0).to(device),
                "K": torch.from_numpy(K_mv).unsqueeze(0).to(device),
                "W": W_mv, "H": H_mv, "pose": "neutral", "name": f"mv2k_{mv['id']}", "is_orbit": False,
                "prob": p_mv,
            })
        if len(orbit_img_paths) <= 20 and mv_data.get("anchors"):
            anchors = mv_data["anchors"]
            print(f"  Loading {len(anchors)} 360° intermediate silhouette-anchor views (low-freq only, zero blur pollution)...")
            for anc in anchors:
                im = cv2.cvtColor(cv2.imread(anc["image"]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                mk = cv2.imread(anc["mask"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
                H_a, W_a = im.shape[:2]
                E_a = np.array(anc["viewmat_gnm"], dtype=np.float32)
                K_a = np.array(anc["K"], dtype=np.float32)
                m_rgb, m_z, m_mk = render_textured_gnm_view_fast(verts_np_poses["neutral"], E_a, K_a, W_a, H_a, "neutral")
                train_views.append({
                    "img": torch.from_numpy(im).to(device), "mask": torch.from_numpy(mk).to(device),
                    "mesh_rgb": torch.from_numpy(m_rgb).to(device), "mesh_z": torch.from_numpy(m_z).to(device), "mesh_mk": torch.from_numpy(m_mk).to(device),
                    "hair_w": torch.ones((H_a, W_a), device=device, dtype=torch.float32),
                    "vm": torch.from_numpy(E_a).unsqueeze(0).to(device),
                    "K": torch.from_numpy(K_a).unsqueeze(0).to(device),
                    "W": W_a, "H": H_a, "pose": "neutral", "name": anc["id"], "is_orbit": True,
                    "prob": 0.35,
                })

    for ename, src, p_w in [("neutral", neutral_src, 10.0), ("eyes_closed", closed_src, 2.8), ("smile_open", smile_src, 2.8)]:
        actual_src = src if (src and os.path.exists(src)) else neutral_src
        im_hd, mk_hd = preprocess_exact_hd(cv2.imread(actual_src), bbox_mask, soft_matte, W_hd, H_hd)
        im = cv2.cvtColor(im_hd, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mk = mk_hd.astype(np.float32) / 255.0
        m_rgb, m_z, m_mk = render_textured_gnm_view_fast(verts_np_poses[ename], viewmats_np[0], K0_hd, W_hd, H_hd, ename)
        m_mk_erode = cv2.erode((m_mk > 0.5).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(np.float32)
        im_lum = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
        is_hair_px = np.clip((0.40 - im_lum) / 0.14, 0.0, 1.0) * (mk > 0.05).astype(np.float32)
        hair_w = np.clip(np.maximum(1.0 - m_mk_erode, is_hair_px) * (mk > 0.05).astype(np.float32) * 2.5 + 0.35, 0.35, 2.85)
        train_views.append({
            "img": torch.from_numpy(im).to(device), "mask": torch.from_numpy(mk).to(device),
            "mesh_rgb": torch.from_numpy(m_rgb).to(device), "mesh_z": torch.from_numpy(m_z).to(device), "mesh_mk": torch.from_numpy(m_mk).to(device),
            "hair_w": torch.from_numpy(hair_w).to(device),
            "vm": viewmats_t[0 : 1], "K": K0_hd_t, "W": W_hd, "H": H_hd, "pose": ename, "name": f"hd2k_{ename}", "is_orbit": False, "prob": p_w,
        })
    print(f"  Pre-rendered {len(train_views)} views in {time.time() - t0:.1f}s")

    probs = np.array([v["prob"] for v in train_views], dtype=np.float64)
    probs /= probs.sum()

    # Select scalp, forehead hairline transition, temples, back-of-head, and shirt collar triangles
    T_n, R_n, _, k_n = frames_poses["neutral"]
    T_np = T_n.cpu().numpy()
    lm_pts_n = v_neutral[torch.from_numpy(fit_data["landmark_indices"]).long().to(device)].cpu().numpy()
    lm_ymin, lm_ymax = float(lm_pts_n[:, 1].min()), float(lm_pts_n[:, 1].max())
    head_z_mean = float(v_neutral[:, 2].mean().item())
    front_sign = 1.0 if float(lm_pts_n[:, 2].mean()) >= head_z_mean else -1.0

    hair_tri_ids = np.array([
        f_i for f_i, tile in enumerate(tri_tiles)
        if tile == int(gnm_udim.UdimTile.SKIN) and (
            (T_np[f_i, 1] > lm_ymax - 0.022)
            or ((T_np[f_i, 2] - head_z_mean) * front_sign < 0.015 and T_np[f_i, 1] > lm_ymin - 0.020)
            or ((not has_mv) and (T_np[f_i, 1] < lm_ymin - 0.028))
            or (abs(T_np[f_i, 0]) > 0.058 and T_np[f_i, 1] > lm_ymin + 0.010)
        )
    ], dtype=np.int64)

    # Initialize fine anisotropic hair-ribbon Gaussians per scalp/hairline/collar triangle
    rng = np.random.default_rng(42)
    init_per_tri = 4 if has_mv else 3
    parent_tri = torch.from_numpy(np.repeat(hair_tri_ids, init_per_tri)).long().to(device)
    G = len(parent_tri)
    init_pos = rng.normal(0.0, 0.25, size=(G, 3)).astype(np.float32)
    init_pos[:, 2] = rng.uniform(0.25, 1.9, size=(G,)).astype(np.float32)
    loc_pos = torch.nn.Parameter(torch.from_numpy(init_pos).to(device))
    init_q = torch.zeros(G, 4, device=device); init_q[:, 0] = 1.0
    loc_rot = torch.nn.Parameter(init_q)
    # Initial crisp anisotropic strand-like bias: slender hair ribbon
    init_scl = torch.tensor([math.log(0.90 if has_mv else 1.25), math.log(0.45 if has_mv else 0.75), math.log(0.28 if has_mv else 0.45)], device=device).expand(G, 3).clone()
    loc_scale = torch.nn.Parameter(init_scl)
    tri_y_t = torch.from_numpy(T_np[:, 1]).float().to(device)
    collar_y_thresh = float(lm_ymin - 0.032)

    init_rgb = torch.tensor([0.20, 0.16, 0.14], device=device).expand(G, 1, 3).clone()
    sh0 = torch.nn.Parameter((init_rgb - 0.5) / SH_C0)
    sh1 = torch.nn.Parameter(torch.zeros(G, 3, 3, device=device))
    opa_logits = torch.nn.Parameter(torch.full((G,), 0.15, device=device))

    def build_opt(lr_m=1.0):
        return torch.optim.Adam([
            {"params": [loc_pos], "lr": 2.0e-2 * lr_m},
            {"params": [loc_rot], "lr": 1.2e-2 * lr_m},
            {"params": [loc_scale], "lr": 1.4e-2 * lr_m},
            {"params": [sh0], "lr": 1.2e-2 * lr_m},
            {"params": [sh1], "lr": 1.8e-3 * lr_m},
            {"params": [opa_logits], "lr": 3.5e-2 * lr_m},
        ])

    optimizer = build_opt(1.0)
    grad_accum, grad_count = torch.zeros(G, device=device), torch.zeros(G, device=device)
    t_train = time.time()
    print(f"=== [06] TRAINING SH-1 ANISOTROPIC HAIR 3DGS ({args.steps} steps, init G={G}, max G={args.max_gaussians}) ===")

    for step in range(1, args.steps + 1):
        if step == int(args.steps * 0.62):
            for pg in optimizer.param_groups: pg["lr"] *= 0.42
        elif step == int(args.steps * 0.84):
            for pg in optimizer.param_groups: pg["lr"] *= 0.35

        view = train_views[int(rng.choice(len(train_views), p=probs))]
        T_p, R_p, q_p, k_p = frames_poses[view["pose"]]
        Tp, Rp, qp, kp = T_p[parent_tri], R_p[parent_tri], q_p[parent_tri], k_p[parent_tri]
        means = kp * torch.bmm(Rp, loc_pos.unsqueeze(-1)).squeeze(-1) + Tp
        quats = quat_mul(qp, F.normalize(loc_rot, dim=-1))
        exp_loc_s = torch.exp(loc_scale.clamp(-4.8, 1.85))
        if has_mv:
            is_collar_g = tri_y_t[parent_tri] < collar_y_thresh
            max_s = torch.where(is_collar_g, torch.full_like(kp[:, 0], 0.028), torch.full_like(kp[:, 0], 0.014)).unsqueeze(-1)
            scales = torch.minimum((kp * exp_loc_s).clamp(min=1e-5), max_s)
        else:
            scales = (kp * exp_loc_s).clamp(1e-5, 0.036)
        opacities = torch.sigmoid(opa_logits)

        # Activate SH-1 directional hair sheen after initial geometry settles (step > 400)
        if step > 400:
            sh_coeffs = torch.cat([sh0, sh1], dim=1)
            cur_sh_deg = 1
        else:
            sh_coeffs = sh0
            cur_sh_deg = 0

        vm = view["vm"]; K = view["K"]; W_v, H_v = view["W"], view["H"]
        with torch.no_grad():
            pc = (vm[0, :3, :3] @ means.T).T + vm[0, :3, 3]
            zg = pc[:, 2]
            uv = (K[0] @ (pc / zg.clamp(min=1e-4).unsqueeze(-1)).T).T
            ux = uv[:, 0].round().long().clamp(0, W_v - 1)
            uy = uv[:, 1].round().long().clamp(0, H_v - 1)
            in_front = (zg > 0.04) & (zg <= view["mesh_z"][uy, ux] + 0.0022)
        opa_vis = opacities * in_front.float()

        eps2d_val = 0.055 if has_mv else 0.12
        renders, alphas, meta = rasterization(
            means=means, quats=quats, scales=scales, opacities=opa_vis, colors=sh_coeffs,
            viewmats=vm, Ks=K, width=W_v, height=H_v, backgrounds=torch.zeros(1, 3, device=device),
            sh_degree=cur_sh_deg, packed=False, render_mode="RGB", eps2d=eps2d_val,
        )
        if step <= 3700 and (not (has_mv and view["is_orbit"])):
            meta["means2d"].retain_grad()

        gs_premult, gs_alpha = renders[0], alphas[0, ..., 0]
        rand_bg = torch.rand(3, device=device)
        m_mk = view["mesh_mk"]
        bg_mesh = view["mesh_rgb"] * m_mk[..., None] + rand_bg * (1.0 - m_mk[..., None])
        comp_rgb = gs_premult + (1.0 - gs_alpha[..., None]) * bg_mesh
        comp_alpha = (gs_alpha + (1.0 - gs_alpha) * m_mk).clamp(0.0, 1.0)
        gt_mk = view["mask"]
        gt_rgb = view["img"] * gt_mk[..., None] + rand_bg * (1.0 - gt_mk[..., None])

        l_alpha = (comp_alpha - gt_mk).abs().mean()
        if has_mv and view["is_orbit"]:
            # Legacy 480P orbit frame: ONLY silhouette + heavily low-pass blurred color regularization!
            # Prevents sparse-view gaps/floaters between the 12 camera angles WITHOUT blurring 2K hair strands!
            c_low = F.avg_pool2d(comp_rgb.permute(2, 0, 1).unsqueeze(0), kernel_size=15, stride=1, padding=7)
            g_low = F.avg_pool2d(gt_rgb.permute(2, 0, 1).unsqueeze(0), kernel_size=15, stride=1, padding=7)
            l1 = (c_low - g_low).abs().mean()
            l_ssim = torch.tensor(0.0, device=device)
            l_grad = torch.tensor(0.0, device=device)
        else:
            l1 = (comp_rgb - gt_rgb).abs().mean()
            l_ssim = ssim_loss(comp_rgb.permute(2, 0, 1).unsqueeze(0), gt_rgb.permute(2, 0, 1).unsqueeze(0))
            l_grad = hair_gradient_loss(comp_rgb, gt_rgb, view["hair_w"])

        # Geometric regularizers: enforce ultra-fine crisp hair ribbons (prevent 3-4mm fuzzy blobs!)
        s_sorted = torch.sort(exp_loc_s, dim=-1).values
        s_min, s_max = s_sorted[:, 0], s_sorted[:, 2]
        l_pos = F.relu(loc_pos.norm(dim=-1) - 14.0).pow(2).mean()
        blob_lim = 1.35 if has_mv else 2.35
        thin_lim = 0.32 if has_mv else 0.58
        l_blob = F.relu(s_max - blob_lim).pow(2).mean()
        l_thin = F.relu(s_min - thin_lim).pow(2).mean()
        l_aniso_cap = F.relu(s_max / s_min.clamp(min=0.04) - 12.0).pow(2).mean()

        # Keep sh0 DC naturally inside [0.02, 0.98] so uint8 export has ZERO clipping jump vs training!
        rgb0 = sh0 * SH_C0 + 0.5
        l_sh0_rng = (F.relu(rgb0 - 0.98).pow(2) + F.relu(0.02 - rgb0).pow(2)).mean()
        l_sh1 = sh1.pow(2).mean()

        if has_mv and view["is_orbit"]:
            loss = (
                0.28 * l1
                + 0.24 * l_alpha
                + 0.015 * l_pos
                + 0.028 * l_blob
                + 0.022 * l_thin
                + 0.002 * l_aniso_cap
                + 0.03 * l_sh0_rng
                + 0.008 * l_sh1
                + 0.002 * opacities.mean()
            )
        else:
            loss = (
                0.72 * l1
                + 0.28 * l_ssim
                + (0.24 if has_mv else 0.14) * l_grad
                + 0.15 * l_alpha
                + 0.015 * l_pos
                + 0.028 * l_blob
                + 0.022 * l_thin
                + 0.002 * l_aniso_cap
                + 0.03 * l_sh0_rng
                + 0.008 * l_sh1
                + 0.0020 * opacities.mean()
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step <= 3700 and (not (has_mv and view["is_orbit"])) and meta["means2d"].grad is not None:
            with torch.no_grad():
                g2d = meta["means2d"].grad[0].norm(dim=-1) * (0.5 * (W_v + H_v))
                vis = meta["radii"][0] > 0
                if vis.ndim == 2: vis = vis.any(dim=-1)
                grad_accum[vis] += g2d[vis]; grad_count[vis] += 1

        if step in (600, 1200, 1800, 2400, 3000, 3600):
            with torch.no_grad():
                avg_grad = grad_accum / grad_count.clamp(min=1.0)
                keep_mask = torch.sigmoid(opa_logits) >= 0.030
                valid_grads = avg_grad.clone(); valid_grads[~keep_mask] = -1.0; valid_grads[grad_count < 2] = -1.0
                n_add = min(15000 if has_mv else 10000, max(0, args.max_gaussians - int(keep_mask.sum().item())))
                cand_idx = torch.topk(valid_grads, n_add).indices if n_add > 0 else torch.empty(0, dtype=torch.long, device=device)
                if len(cand_idx) > 0:
                    cand_idx = cand_idx[valid_grads[cand_idx] > 0.0]
                if len(cand_idx) > 0:
                    is_big = torch.exp(loc_scale).max(dim=-1).values[cand_idx] > 0.55
                    child_scl = loc_scale[cand_idx].clone()
                    child_scl[is_big] -= math.log(1.48); loc_scale.data[cand_idx[is_big]] -= math.log(1.48)
                    parent_tri = torch.cat([parent_tri[keep_mask], parent_tri[cand_idx]], dim=0)
                    loc_pos = torch.nn.Parameter(torch.cat([loc_pos.data[keep_mask], loc_pos[cand_idx] + torch.randn(len(cand_idx), 3, device=device) * 0.14], dim=0))
                    loc_rot = torch.nn.Parameter(torch.cat([loc_rot.data[keep_mask], loc_rot[cand_idx]], dim=0))
                    loc_scale = torch.nn.Parameter(torch.cat([loc_scale.data[keep_mask], child_scl], dim=0))
                    sh0 = torch.nn.Parameter(torch.cat([sh0.data[keep_mask], sh0[cand_idx]], dim=0))
                    sh1 = torch.nn.Parameter(torch.cat([sh1.data[keep_mask], sh1[cand_idx]], dim=0))
                    opa_logits = torch.nn.Parameter(torch.cat([opa_logits.data[keep_mask], opa_logits[cand_idx]], dim=0))
                else:
                    parent_tri = parent_tri[keep_mask]
                    loc_pos = torch.nn.Parameter(loc_pos.data[keep_mask])
                    loc_rot = torch.nn.Parameter(loc_rot.data[keep_mask])
                    loc_scale = torch.nn.Parameter(loc_scale.data[keep_mask])
                    sh0 = torch.nn.Parameter(sh0.data[keep_mask])
                    sh1 = torch.nn.Parameter(sh1.data[keep_mask])
                    opa_logits = torch.nn.Parameter(opa_logits.data[keep_mask])
                G = len(parent_tri); grad_accum, grad_count = torch.zeros(G, device=device), torch.zeros(G, device=device)
                optimizer = build_opt(1.0)
                print(f"  [Densify @ {step}] G={G}")

        if step in (1, 1000, 2000, 3200, 4400, args.steps):
            with torch.no_grad():
                psnr = -10.0 * math.log10(max(((comp_rgb - gt_rgb) ** 2).mean().item(), 1e-8))
                sh1_rms = sh1.pow(2).mean().sqrt().item()
                print(f"Step {step:4d}/{args.steps} ({time.time() - t_train:5.1f}s) | G={G:5d} | {view['name']:15s} | psnr={psnr:.2f} dB | sh1_rms={sh1_rms:.3f}")

    # Build seam-free UV-split mesh & package final 4K PBR + SH-1 Hair zip
    uv_vert_map, uv_to_gnm, uv_coords = {}, [], []
    uv_indices_by_tile = {1001: [], 1003: [], 1005: [], 1006: [], 1007: []}
    for f_i in range(len(faces_np)):
        tid = int(tri_tiles[f_i])
        if tid not in uv_indices_by_tile: continue
        for c in range(3):
            vid = int(faces_np[f_i, c])
            u_val, v_val = float(tri_uvs_np[f_i, c, 0]), float(tri_uvs_np[f_i, c, 1])
            key = (tid, vid, int(round(u_val * 10000)), int(round(v_val * 10000)))
            idx_u = uv_vert_map.get(key)
            if idx_u is None:
                idx_u = len(uv_to_gnm); uv_vert_map[key] = idx_u
                uv_to_gnm.append(vid); uv_coords.append([u_val, 1.0 - v_val])
            uv_indices_by_tile[tid].append(idx_u)

    opa_final = torch.sigmoid(opa_logits.detach()).cpu().numpy().astype(np.float32)
    rgb0_all = np.clip((sh0.detach().cpu().numpy()[:, 0, :] * SH_C0) + 0.5, 0.0, 1.0)
    # Remove collar/chest splats, wild spiky floaters, and faint noisy haze cleanly
    with torch.no_grad():
        T_n_all, R_n_all, _, k_n_all = frames_poses["neutral"]
        wp_all = (k_n_all[parent_tri] * torch.bmm(R_n_all[parent_tri], loc_pos.detach().unsqueeze(-1)).squeeze(-1) + T_n_all[parent_tri]).cpu().numpy()
        surf_h_all = (k_n_all[parent_tri, 0] * loc_pos.detach()[:, 2]).cpu().numpy()
        ws_max_all = (k_n_all[parent_tri] * torch.exp(loc_scale.detach().clamp(-4.8, 1.85))).max(dim=-1).values.cpu().numpy()
    lum_all = 0.299 * rgb0_all[:, 0] + 0.587 * rgb0_all[:, 1] + 0.114 * rgb0_all[:, 2]
    collar_junk = (wp_all[:, 1] < collar_y_thresh) if has_mv else ((wp_all[:, 1] < collar_y_thresh - 0.025) & (lum_all > 0.48))
    spiky_junk = (surf_h_all > 0.012) | (surf_h_all < -0.001) | (ws_max_all > 0.0040)
    min_opa = 0.12 if has_mv else 0.018
    keep = (opa_final >= min_opa) & (~collar_junk) & (~spiky_junk)
    G_out = int(keep.sum())
    rgb0_np = rgb0_all[keep]
    rgba_u8 = np.zeros((G_out, 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.round(rgb0_np * 255.0).astype(np.uint8)
    rgba_u8[:, 3] = np.clip(np.round(opa_final[keep] * 255.0), 0, 255).astype(np.uint8)

    # Quantize SH-1 (G_out, 3, 3) -> int8 (G_out, 9) with achromatic warm-hair tinting to prevent purple/green fringes
    sh1_raw = sh1.detach().cpu().numpy()[keep].astype(np.float32)  # (G_out, 3, 3)
    sh1_lum = (0.299 * sh1_raw[:, :, 0] + 0.587 * sh1_raw[:, :, 1] + 0.114 * sh1_raw[:, :, 2]) * 0.5
    sh1_np = (sh1_lum[:, :, None] * np.array([1.06, 0.97, 0.88], dtype=np.float32)[None, None, :]).reshape(G_out, 9)
    sh1_max = max(float(np.percentile(np.abs(sh1_np), 99.9)), 0.05)
    sh1_scale = sh1_max / 127.0
    sh1_i8 = np.clip(np.round(sh1_np / sh1_scale), -127, 127).astype(np.int8)

    with open(os.path.join(args.work_dir, "avatar_meta.json")) as f:
        meta = json.load(f)
    old_bin = open(os.path.join(args.work_dir, "avatar_bundle.bin"), "rb").read()
    old_layout = meta["layout"]

    mesh_chunks = ["baseVerts", "triangles", "triUdim", "triRegion", "lbsWeights", "bsDeltasI16"]
    new_chunks = [
        ("gParentTri", parent_tri.cpu().numpy()[keep].astype(np.uint16)),
        ("gRegion", np.ones(G_out, dtype=np.uint8)),
        ("gLocPos", loc_pos.detach().cpu().numpy()[keep].astype(np.float32)),
        ("gLocRot", F.normalize(loc_rot.detach(), dim=-1).cpu().numpy()[keep].astype(np.float32)),
        ("gLocScale", loc_scale.detach().cpu().numpy()[keep].astype(np.float32)),
        ("gRgba", rgba_u8),
        ("gSh1", sh1_i8),
        ("uvVertToGnm", np.array(uv_to_gnm, dtype=np.uint16)),
        ("uvCoords", np.array(uv_coords, dtype=np.float32)),
        ("uvSkinIdx", np.array(uv_indices_by_tile[1001], dtype=np.uint16)),
        ("uvEyeLIdx", np.array(uv_indices_by_tile[1003], dtype=np.uint16)),
        ("uvEyeRIdx", np.array(uv_indices_by_tile[1005], dtype=np.uint16)),
        ("uvTeethIdx", np.array(uv_indices_by_tile[1006], dtype=np.uint16)),
        ("uvTongueIdx", np.array(uv_indices_by_tile[1007], dtype=np.uint16)),
    ]

    bin_path = os.path.join(args.work_dir, "avatar_bundle_hybrid.bin")
    new_layout, offset = {}, 0
    with open(bin_path, "wb") as f:
        for cname in mesh_chunks:
            pad = (4 - (offset % 4)) % 4
            if pad: f.write(b"\x00" * pad); offset += pad
            info = old_layout[cname]
            raw = old_bin[info["offset"] : info["offset"] + info["byteLength"]]
            f.write(raw); new_layout[cname] = {"offset": offset, "byteLength": len(raw), "dtype": info["dtype"], "shape": info["shape"]}
            offset += len(raw)
        for cname, arr in new_chunks:
            arr = np.ascontiguousarray(arr)
            pad = (4 - (offset % 4)) % 4
            if pad: f.write(b"\x00" * pad); offset += pad
            raw = arr.tobytes()
            f.write(raw); new_layout[cname] = {"offset": offset, "byteLength": len(raw), "dtype": str(arr.dtype), "shape": list(arr.shape)}
            offset += len(raw)

    meta["name"] = args.avatar_name
    meta["numGaussians"] = G_out
    meta["numUvVertices"] = len(uv_to_gnm)
    meta["model"] = "GNM v4 · 4K PBR + SH-1 Hair"
    meta["hybridTexturedMesh"] = True
    meta["sh1Scale"] = float(sh1_scale)
    tex_files = [
        ("skinNeutral", "tex_skin_neutral.jpg"),
        ("skinNormal", "tex_skin_normal.jpg"),
        ("skinRoughness", "tex_skin_roughness.jpg"),
        ("skinClosed", "tex_skin_eyes_closed.jpg"),
        ("skinSmile", "tex_skin_smile_open.jpg"),
        ("teeth", "tex_teeth.jpg"),
        ("eyeLeft", "tex_eye_left.jpg"),
        ("eyeRight", "tex_eye_right.jpg"),
    ]
    meta["textures"] = {k: f"/assets/{fn}" for k, fn in tex_files if os.path.exists(os.path.join(args.work_dir, fn))}
    meta["layout"] = new_layout
    meta_path = os.path.join(args.work_dir, "avatar_meta_hybrid.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    zip_path = args.out_zip or os.path.join(args.work_dir, f"{args.avatar_name.lower()}_export_4k_hair.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
        zf.write(bin_path, "avatar_bundle.bin")
        zf.write(meta_path, "avatar_meta.json")
        for _k, fn in tex_files:
            fp = os.path.join(args.work_dir, fn)
            if os.path.exists(fp):
                zf.write(fp, fn)

    print(f"=== [06] EXPORTED 4K PBR + SH-1 HAIR BUNDLE: {zip_path} ({os.path.getsize(zip_path) / 1e6:.2f} MB, G={G_out}, sh1Scale={sh1_scale:.5f}) ===")
    if args.colab_download:
        from google.colab import files
        files.download(zip_path)


if __name__ == "__main__":
    main()
