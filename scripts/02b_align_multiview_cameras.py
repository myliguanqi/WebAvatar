#!/usr/bin/env python3
"""Step 02b: Super-resolve (2x Real-ESRGAN -> 2048px), soft-matte (BiRefNet), and
sub-pixel 6-DOF differentiably align multi-angle studio portraits to the fitted GNM v4 3D head.

Works both for:
  - AI-generated multi-angle studio portraits (e.g., 10-12 views around head + top crown)
  - Real 4K multi-view photographs / video frames (passes >= 2048px natively without SR!)
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- Pure-PyTorch RRDBNet (Real-ESRGAN x4plus, zero broken torchvision imports) ----------
class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def load_realesrgan(work_dir, device="cuda"):
    w_path = os.path.join(work_dir, "weights", "RealESRGAN_x4plus.pth")
    os.makedirs(os.path.dirname(w_path), exist_ok=True)
    if not os.path.exists(w_path):
        import urllib.request
        url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        print(f"Downloading RealESRGAN_x4plus.pth -> {w_path}")
        urllib.request.urlretrieve(url, w_path)
    net = RRDBNet().to(device).eval()
    ckpt = torch.load(w_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("params_ema", ckpt.get("params", ckpt))
    net.load_state_dict(sd, strict=True)
    return net.half()


@torch.no_grad()
def sr_upscale_to(net, img_bgr, target_res=2048, tile=512, pad=24, device="cuda"):
    h, w = img_bgr.shape[:2]
    if max(h, w) >= target_res:
        if h == target_res and w == target_res:
            return img_bgr
        return cv2.resize(img_bgr, (target_res, target_res), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).half()
    scale = 4
    out = torch.zeros((1, 3, h * scale, w * scale), device=device, dtype=torch.float16)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w, x + tile + pad), min(h, y + tile + pad)
            patch = inp[:, :, y0:y1, x0:x1]
            sr_p = net(patch).clamp(0.0, 1.0)
            ox0, oy0 = (x - x0) * scale, (y - y0) * scale
            ox1, oy1 = ox0 + min(tile, w - x) * scale, oy0 + min(tile, h - y) * scale
            out[:, :, y * scale : min(h, y + tile) * scale, x * scale : min(w, x + tile) * scale] = sr_p[:, :, oy0:oy1, ox0:ox1]
    out_np = (out[0].float().permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
    if out_bgr.shape[0] != target_res or out_bgr.shape[1] != target_res:
        out_bgr = cv2.resize(out_bgr, (target_res, target_res), interpolation=cv2.INTER_AREA)
    return out_bgr


def build_camera_viewmat_k(yaw, pitch, roll, dist, target, fov_y, W, H, head_center):
    """Differentiable OpenCV viewmat (4x4) in unshifted GNM space + intrinsics K (3x3)."""
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    sy, cy = torch.sin(yaw), torch.cos(yaw)
    cam_pos = torch.stack([
        target[0] + dist * cp * sy,
        target[1] + dist * sp,
        target[2] + dist * cp * cy,
    ])
    fwd = F.normalize(target - cam_pos, dim=0)
    world_up = torch.tensor([0.0, 1.0, 0.0], device=yaw.device, dtype=yaw.dtype)
    right0 = F.normalize(torch.linalg.cross(fwd, world_up), dim=0)
    down0 = F.normalize(torch.linalg.cross(fwd, right0), dim=0)
    cr, sr = torch.cos(roll), torch.sin(roll)
    right = cr * right0 + sr * down0
    down = -sr * right0 + cr * down0

    R = torch.stack([right, down, fwd], dim=0)  # (3, 3)
    t_c = -(R @ cam_pos)
    t_gnm = t_c - (R @ head_center)
    vm = torch.eye(4, device=yaw.device, dtype=yaw.dtype)
    vm[:3, :3] = R
    vm[:3, 3] = t_gnm

    fy = (0.5 * H) / torch.tan(0.5 * fov_y)
    fx = fy
    K = torch.zeros((3, 3), device=yaw.device, dtype=yaw.dtype)
    K[0, 0] = fx
    K[1, 1] = fy
    K[0, 2] = 0.5 * W
    K[1, 2] = 0.5 * H
    K[2, 2] = 1.0
    return vm, K


def build_proxy_scene(work_dir, subj_dir, device="cuda"):
    """Build a static unified 3DGS proxy (GNM textured mesh surfels + existing hair/collar 3DGS)
    in unshifted GNM space for fast sub-pixel differentiable camera alignment."""
    from gnm.prediction import gnm_loader
    from gnm.shape import gnm_numpy, gnm_pytorch, gnm_udim

    fit_data = np.load(os.path.join(subj_dir, "gnm_fitted.npz"))
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD,
    )
    gnm_pt = gnm_pytorch.GNM.from_gnm(gnm_np).to(device)
    faces_np = gnm_np.triangles.astype(np.int64)
    tri_uvs_np = gnm_np.triangle_uvs.astype(np.float32)
    tri_tiles = gnm_udim.assign_tiles(gnm_np, gnm_np.triangles)

    with torch.no_grad(), torch.device(device):
        id_t = torch.from_numpy(fit_data["identity"]).float().to(device)
        v_neutral = gnm_pt(
            id_t,
            torch.from_numpy(fit_data["expr_neutral"]).float().to(device),
            torch.from_numpy(fit_data["rot_neutral"]).float().to(device),
            torch.zeros(1, 3, device=device),
        )[0].cpu().numpy()

    # Compute exact headCenter identical to 04_export_base_rig.py
    eye_l_tris = (tri_tiles == int(gnm_udim.UdimTile.LEFT_EYE_INTERIOR)) | (tri_tiles == int(gnm_udim.UdimTile.LEFT_EYE_EXTERIOR))
    eye_r_tris = (tri_tiles == int(gnm_udim.UdimTile.RIGHT_EYE_INTERIOR)) | (tri_tiles == int(gnm_udim.UdimTile.RIGHT_EYE_EXTERIOR))
    l_eye_c = v_neutral[np.unique(faces_np[eye_l_tris])].mean(axis=0)
    r_eye_c = v_neutral[np.unique(faces_np[eye_r_tris])].mean(axis=0)
    head_center = np.array([
        float((l_eye_c[0] + r_eye_c[0]) * 0.5),
        float((v_neutral[:, 1].min() + v_neutral[:, 1].max()) * 0.52),
        float((v_neutral[:, 2].min() + v_neutral[:, 2].max()) * 0.5),
    ], dtype=np.float32)

    # 1. Mesh surfel Gaussians from skin + eyes
    tex_skin_path = os.path.join(work_dir, "tex_skin_neutral.jpg")
    tex_skin = cv2.cvtColor(cv2.imread(tex_skin_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 if os.path.exists(tex_skin_path) else None

    keep_t = np.isin(tri_tiles, [1001, 1003, 1005])
    sel_f = faces_np[keep_t]
    sel_uv = tri_uvs_np[keep_t].mean(axis=1)  # (Nt, 2)
    v0, v1, v2 = v_neutral[sel_f[:, 0]], v_neutral[sel_f[:, 1]], v_neutral[sel_f[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    e1, e2 = v1 - v0, v2 - v0
    l1 = np.linalg.norm(e1, axis=-1)
    l2 = np.linalg.norm(e2, axis=-1)
    r_tri = np.clip(0.55 * np.maximum(l1, l2), 0.0008, 0.0045)
    mesh_scales = np.stack([r_tri, r_tri, r_tri * 0.5], axis=-1).astype(np.float32)
    mesh_quats = np.zeros((len(centers), 4), dtype=np.float32)
    mesh_quats[:, 0] = 1.0
    mesh_opas = np.full((len(centers),), 0.98, dtype=np.float32)
    mesh_cols = np.full((len(centers), 3), 0.55, dtype=np.float32)
    if tex_skin is not None:
        ts = tex_skin.shape[0]
        uu = np.clip(np.round(sel_uv[:, 0] * (ts - 1)).astype(np.int32), 0, ts - 1)
        vv = np.clip(np.round((1.0 - sel_uv[:, 1]) * (ts - 1)).astype(np.int32), 0, ts - 1)
        mesh_cols = tex_skin[vv, uu].astype(np.float32)

    all_means = [centers.astype(np.float32)]
    all_quats = [mesh_quats]
    all_scales = [mesh_scales]
    all_opas = [mesh_opas]
    all_cols = [mesh_cols]

    # 2. Add existing trained 3DGS hair + collar silhouette if available!
    meta_p = os.path.join(work_dir, "avatar_meta_hybrid.json")
    bin_p = os.path.join(work_dir, "avatar_bundle_hybrid.bin")
    if not os.path.exists(meta_p):
        meta_p = os.path.join(work_dir, "seed_avatar_meta.json")
        bin_p = os.path.join(work_dir, "seed_avatar_bundle.bin")
    if os.path.exists(meta_p) and os.path.exists(bin_p):
        with open(meta_p) as f:
            m_info = json.load(f)
        buf = open(bin_p, "rb").read()
        lay = m_info["layout"]
        if "gParentTri" in lay and "gRgba" in lay:
            def rd(name, dt):
                e = lay[name]
                return np.frombuffer(buf, dtype=dt, count=e["byteLength"] // np.dtype(dt).itemsize, offset=e["offset"]).reshape(e["shape"]).copy()
            gp = rd("gParentTri", np.uint16).astype(np.int64)
            glp = rd("gLocPos", np.float32)
            glr = rd("gLocRot", np.float32)
            gls = rd("gLocScale", np.float32)
            grgba = rd("gRgba", np.uint8)
            eyeY_c = float(0.5 * (l_eye_c[1] + r_eye_c[1]) - head_center[1])

            f0, f1, f2 = v_neutral[faces_np[:, 0]], v_neutral[faces_np[:, 1]], v_neutral[faces_np[:, 2]]
            T_t = (f0 + f1 + f2) / 3.0
            e01, e02 = f1 - f0, f2 - f0
            len01 = np.maximum(np.linalg.norm(e01, axis=-1, keepdims=True), 1e-7)
            ex = e01 / len01
            n = np.cross(e01, e02)
            ez = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-7)
            ey = np.cross(ez, ex)
            ey /= np.maximum(np.linalg.norm(ey, axis=-1, keepdims=True), 1e-7)
            alt = np.maximum(np.linalg.norm(e02 - np.sum(e02 * ex, axis=-1, keepdims=True) * ex, axis=-1, keepdims=True), 1e-7)
            k_t = 0.5 * (len01 + alt)
            R_t = np.stack([ex, ey, ez], axis=-1)  # (T, 3, 3)

            g_means = T_t[gp] + k_t[gp] * np.einsum("nij,nj->ni", R_t[gp], glp)
            g_scales = np.clip(k_t[gp] * np.exp(np.clip(gls, -4.8, 1.85)), 1e-5, 0.032).astype(np.float32)
            g_cols = grgba[:, :3].astype(np.float32) / 255.0
            g_opas = grgba[:, 3].astype(np.float32) / 255.0
            # Drop white background chest artifacts & low-alpha splats
            wy_c = g_means[:, 1] - head_center[1]
            lum = 0.299 * g_cols[:, 0] + 0.587 * g_cols[:, 1] + 0.114 * g_cols[:, 2]
            ok_g = (g_opas > 0.06) & (~((wy_c < eyeY_c - 0.135) & (lum > 0.42)))
            g_quats = np.zeros((int(ok_g.sum()), 4), dtype=np.float32)
            g_quats[:, 0] = 1.0
            # Approximate world rotation via spherical average scale for alignment proxy (fast & smooth)
            s_iso = np.clip(np.mean(g_scales[ok_g], axis=-1, keepdims=True) * np.ones((1, 3)), 0.0008, 0.014).astype(np.float32)
            all_means.append(g_means[ok_g].astype(np.float32))
            all_quats.append(g_quats)
            all_scales.append(s_iso)
            all_opas.append(g_opas[ok_g])
            all_cols.append(g_cols[ok_g])
            print(f"  Proxy scene: {len(centers)} mesh surfels + {int(ok_g.sum())} hair/collar 3DGS splats")

    return (
        torch.from_numpy(np.concatenate(all_means, axis=0)).to(device),
        torch.from_numpy(np.concatenate(all_quats, axis=0)).to(device),
        torch.from_numpy(np.concatenate(all_scales, axis=0)).to(device),
        torch.from_numpy(np.concatenate(all_opas, axis=0)).to(device),
        torch.from_numpy(np.concatenate(all_cols, axis=0)).to(device),
        torch.from_numpy(head_center).to(device),
    )


def gaussian_blur_t(x_hwc, ksize=15, sigma=4.0):
    c = x_hwc.shape[-1]
    coords = torch.arange(ksize, device=x_hwc.device, dtype=x_hwc.dtype) - (ksize - 1) * 0.5
    g1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1 = g1 / g1.sum()
    k = (g1[:, None] * g1[None, :]).view(1, 1, ksize, ksize).expand(c, 1, ksize, ksize)
    t = x_hwc.permute(2, 0, 1).unsqueeze(0)
    out = F.conv2d(F.pad(t, (ksize // 2,) * 4, mode="reflect"), k, groups=c)
    return out[0].permute(1, 2, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/content/work")
    parser.add_argument("--subject", default="portrait_neutral")
    parser.add_argument("--mv_dir", default=None)
    parser.add_argument("--target_res", type=int, default=2048)
    parser.add_argument("--align_steps", type=int, default=220)
    args = parser.parse_args()

    t0 = time.time()
    device = "cuda"
    mv_dir = args.mv_dir or os.path.join(args.work_dir, "mv_4k")
    subj_dir = os.path.join(args.work_dir, "outputs", args.subject)
    out_dir = os.path.join(subj_dir, "mv_2k_aligned")
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "masks"), exist_ok=True)

    cam_json = os.path.join(mv_dir, "cameras_mv.json")
    assert os.path.exists(cam_json), f"Missing {cam_json}"
    with open(cam_json) as f:
        cam_cfg = json.load(f)

    # Filter views that actually have an image file (skip v00_front_check; v00_front uses exact GNM camera 0)
    specs = []
    for v in cam_cfg["views"]:
        vid = v["id"]
        if vid == "v00_front_check":
            continue
        p = os.path.join(mv_dir, f"{vid}.jpg")
        if not os.path.exists(p):
            p = os.path.join(mv_dir, f"{vid}.png")
        if os.path.exists(p):
            specs.append((v, p))
    assert len(specs) > 0, f"No multi-view images found in {mv_dir}"
    print(f"=== [02b] MULTI-VIEW 2K SR + BIREFNET MATTING + 6-DOF CAMERA ALIGNMENT ({len(specs)} views) ===")

    # Step 1: 2x Real-ESRGAN super-resolution -> 2048x2048 (passes >= 2048px natively!)
    sr_net = load_realesrgan(args.work_dir, device=device)
    sr_paths = {}
    for v, p in specs:
        vid = v["id"]
        out_im_p = os.path.join(out_dir, "images", f"{vid}.jpg")
        if not os.path.exists(out_im_p):
            bgr = cv2.imread(p)
            sr_bgr = sr_upscale_to(sr_net, bgr, target_res=args.target_res, device=device)
            cv2.imwrite(out_im_p, sr_bgr, [cv2.IMWRITE_JPEG_QUALITY, 96])
            print(f"  [SR] {vid}: {bgr.shape[1]}x{bgr.shape[0]} -> {sr_bgr.shape[1]}x{sr_bgr.shape[0]}")
        sr_paths[vid] = out_im_p
    del sr_net
    torch.cuda.empty_cache()

    # Step 2: Native 2K BiRefNet soft hair alpha matting
    from rembg import new_session, remove as rembg_remove
    session = new_session("birefnet-general")
    mk_paths = {}
    for v, _ in specs:
        vid = v["id"]
        out_mk_p = os.path.join(out_dir, "masks", f"{vid}.png")
        if not os.path.exists(out_mk_p):
            bgr = cv2.imread(sr_paths[vid])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            matte = np.asarray(rembg_remove(rgb, session=session, only_mask=True))
            if matte.ndim == 3:
                matte = matte[..., 0]
            if matte.shape[:2] != rgb.shape[:2]:
                matte = cv2.resize(matte, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            if matte.max() <= 1:
                matte = np.clip(matte.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(out_mk_p, matte.astype(np.uint8))
            print(f"  [Matte] {vid}: fg={(matte > 127).mean()*100:.1f}%")
        mk_paths[vid] = out_mk_p
    del session
    torch.cuda.empty_cache()

    # Step 3: Differentiable 6-DOF + FOV camera alignment against Clara's fitted 3D head
    from gsplat import rasterization
    means, quats, scales, opas, cols, head_center = build_proxy_scene(args.work_dir, subj_dir, device=device)

    ALIGN_S = 512
    aligned_records = []
    preview_tiles = []

    for v, _ in specs:
        vid = v["id"]
        im_2k = cv2.cvtColor(cv2.imread(sr_paths[vid]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mk_2k = cv2.imread(mk_paths[vid], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        im_512 = torch.from_numpy(cv2.resize(im_2k, (ALIGN_S, ALIGN_S), interpolation=cv2.INTER_AREA)).to(device)
        mk_512 = torch.from_numpy(cv2.resize(mk_2k, (ALIGN_S, ALIGN_S), interpolation=cv2.INTER_AREA)).to(device)
        gt_blur = gaussian_blur_t(im_512 * mk_512[..., None], ksize=15, sigma=4.0)

        yaw0 = math.radians(float(v["yaw_deg"]))
        pitch0 = math.radians(float(v["pitch_deg"]))
        dist0 = float(v["dist"])
        ty0 = float(v["targetY"])
        fov0 = math.radians(float(cam_cfg.get("fovY_deg", 34.0)))

        # Coarse grid search (handles larger pitch/scale drift such as v11_top_back!)
        best_score = 1e9
        best_init = (yaw0, pitch0, dist0, ty0)
        pitch_cands = [pitch0]
        dist_cands = [dist0 * 0.92, dist0, dist0 * 1.12]
        if abs(v["pitch_deg"]) > 20:
            pitch_cands = [math.radians(15.0), math.radians(30.0), pitch0]
            dist_cands = [dist0 * 0.90, dist0, dist0 * 1.18, dist0 * 1.32]
        with torch.no_grad():
            for pc in pitch_cands:
                for dc in dist_cands:
                    for dyc in (-0.025, 0.0, 0.025):
                        vm, K = build_camera_viewmat_k(
                            torch.tensor(yaw0, device=device),
                            torch.tensor(pc, device=device),
                            torch.tensor(0.0, device=device),
                            torch.tensor(dc, device=device),
                            torch.tensor([0.0, ty0 + dyc, 0.0], device=device),
                            torch.tensor(fov0, device=device),
                            ALIGN_S, ALIGN_S, head_center,
                        )
                        _, al, _ = rasterization(
                            means=means, quats=quats, scales=scales, opacities=opas, colors=cols,
                            viewmats=vm[None], Ks=K[None], width=ALIGN_S, height=ALIGN_S,
                            backgrounds=torch.zeros(1, 3, device=device), packed=False, render_mode="RGB", eps2d=0.3,
                        )
                        sc = (al[0, ..., 0] - mk_512).abs().mean().item()
                        if sc < best_score:
                            best_score = sc
                            best_init = (yaw0, pc, dc, ty0 + dyc)

        yaw_p = nn.Parameter(torch.tensor(best_init[0], device=device))
        pitch_p = nn.Parameter(torch.tensor(best_init[1], device=device))
        roll_p = nn.Parameter(torch.tensor(0.0, device=device))
        log_dist_p = nn.Parameter(torch.tensor(math.log(best_init[2]), device=device))
        target_p = nn.Parameter(torch.tensor([0.0, best_init[3], 0.0], device=device))
        log_fov_p = nn.Parameter(torch.tensor(math.log(fov0), device=device))

        opt = torch.optim.Adam([
            {"params": [yaw_p, pitch_p], "lr": 1.4e-2},
            {"params": [roll_p], "lr": 6.0e-3},
            {"params": [log_dist_p, log_fov_p], "lr": 1.2e-2},
            {"params": [target_p], "lr": 4.0e-3},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.align_steps, eta_min=1e-4)

        for step in range(args.align_steps):
            dist_c = torch.exp(log_dist_p).clamp(0.32, 1.15)
            fov_c = torch.exp(log_fov_p).clamp(math.radians(24.0), math.radians(44.0))
            pitch_c = pitch_p.clamp(math.radians(-30.0), math.radians(82.0))
            vm, K = build_camera_viewmat_k(yaw_p, pitch_c, roll_p, dist_c, target_p, fov_c, ALIGN_S, ALIGN_S, head_center)
            rgb_r, al_r, _ = rasterization(
                means=means, quats=quats, scales=scales, opacities=opas, colors=cols,
                viewmats=vm[None], Ks=K[None], width=ALIGN_S, height=ALIGN_S,
                backgrounds=torch.zeros(1, 3, device=device), packed=False, render_mode="RGB", eps2d=0.25,
            )
            pred_rgb = rgb_r[0]
            pred_al = al_r[0, ..., 0]
            l_sil = (pred_al - mk_512).abs().mean()
            pred_blur = gaussian_blur_t(pred_rgb, ksize=15, sigma=4.0)
            l_low = (pred_blur - gt_blur).abs().mean()
            l_rgb = ((pred_rgb - im_512 * mk_512[..., None]).abs() * (mk_512[..., None] * 0.8 + 0.2)).mean()
            l_reg = 0.08 * (roll_p ** 2) + 0.15 * ((fov_c - fov0) ** 2) + 0.10 * ((yaw_p - yaw0) ** 2)
            loss = 1.6 * l_sil + 1.0 * l_low + 0.45 * l_rgb + l_reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            dist_c = torch.exp(log_dist_p).clamp(0.32, 1.15)
            fov_c = torch.exp(log_fov_p).clamp(math.radians(24.0), math.radians(44.0))
            pitch_c = pitch_p.clamp(math.radians(-30.0), math.radians(82.0))
            vm_512, K_512 = build_camera_viewmat_k(yaw_p, pitch_c, roll_p, dist_c, target_p, fov_c, ALIGN_S, ALIGN_S, head_center)
            rgb_r, al_r, _ = rasterization(
                means=means, quats=quats, scales=scales, opacities=opas, colors=cols,
                viewmats=vm_512[None], Ks=K_512[None], width=ALIGN_S, height=ALIGN_S,
                backgrounds=torch.zeros(1, 3, device=device), packed=False, render_mode="RGB", eps2d=0.25,
            )
            p_bin = al_r[0, ..., 0] > 0.5
            g_bin = mk_512 > 0.5
            iou = float((p_bin & g_bin).sum().item() / max(1, (p_bin | g_bin).sum().item()))

            # Scale K cleanly to native target_res (2048x2048)
            vm_2k, K_2k = build_camera_viewmat_k(yaw_p, pitch_c, roll_p, dist_c, target_p, fov_c, args.target_res, args.target_res, head_center)

            # Save blended alignment check tile (50% 3D proxy + 50% target photo)
            ov = (0.5 * rgb_r[0].clamp(0, 1) + 0.5 * im_512 * mk_512[..., None]).cpu().numpy()
            ov_u8 = cv2.cvtColor(np.clip(ov * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.putText(ov_u8, f"{vid} IoU={iou:.3f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 255, 140), 2)
            preview_tiles.append(cv2.resize(ov_u8, (320, 320)))

        print(
            f"  [Aligned] {vid:15s} | IoU={iou:.3f} | "
            f"yaw={math.degrees(yaw_p.item()):+6.1f}° (was {v['yaw_deg']:+5.0f}°) | "
            f"pitch={math.degrees(pitch_c.item()):+5.1f}° (was {v['pitch_deg']:+4.0f}°) | "
            f"dist={dist_c.item():.3f} | fov={math.degrees(fov_c.item()):.1f}°"
        )
        aligned_records.append({
            "id": vid,
            "image": sr_paths[vid],
            "mask": mk_paths[vid],
            "W": args.target_res,
            "H": args.target_res,
            "iou": iou,
            "yaw_deg": float(math.degrees(yaw_p.item())),
            "pitch_deg": float(math.degrees(pitch_c.item())),
            "roll_deg": float(math.degrees(roll_p.item())),
            "dist": float(dist_c.item()),
            "fovY_deg": float(math.degrees(fov_c.item())),
            "viewmat_gnm": vm_2k.cpu().numpy().tolist(),
            "K": K_2k.cpu().numpy().tolist(),
        })

    # Write 24 clean 360° intermediate silhouette-anchor masks (every 15°) from the 3D proxy
    # so 100K fine-strand 3DGS never creates sparse-view floaters between our 12 camera angles!
    anchor_dir = os.path.join(out_dir, "anchors")
    os.makedirs(anchor_dir, exist_ok=True)
    anchor_records = []
    ANC_S = 512
    fov_anc = math.radians(34.0)
    with torch.no_grad():
        for ai in range(24):
            yaw_a = math.radians(ai * 15.0)
            pitch_a = math.radians(3.0)
            vm_a, K_a = build_camera_viewmat_k(
                torch.tensor(yaw_a, device=device),
                torch.tensor(pitch_a, device=device),
                torch.tensor(0.0, device=device),
                torch.tensor(0.58, device=device),
                torch.tensor([0.0, 0.015, 0.0], device=device),
                torch.tensor(fov_anc, device=device),
                ANC_S, ANC_S, head_center,
            )
            rgb_a, al_a, _ = rasterization(
                means=means, quats=quats, scales=scales, opacities=opas, colors=cols,
                viewmats=vm_a[None], Ks=K_a[None], width=ANC_S, height=ANC_S,
                backgrounds=torch.zeros(1, 3, device=device), packed=False, render_mode="RGB", eps2d=0.25,
            )
            im_a = cv2.cvtColor(np.clip(rgb_a[0].cpu().numpy() * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            mk_a = np.clip(al_a[0, ..., 0].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            im_ap = os.path.join(anchor_dir, f"anc_{ai:02d}.jpg")
            mk_ap = os.path.join(anchor_dir, f"anc_{ai:02d}_mask.png")
            cv2.imwrite(im_ap, im_a, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(mk_ap, mk_a)
            anchor_records.append({
                "id": f"anc_{ai:02d}",
                "image": im_ap,
                "mask": mk_ap,
                "W": ANC_S, "H": ANC_S,
                "viewmat_gnm": vm_a.cpu().numpy().tolist(),
                "K": K_a.cpu().numpy().tolist(),
            })
    print(f"  Generated {len(anchor_records)} 360° silhouette-anchor views ({ANC_S}x{ANC_S})")

    # Write alignment preview grid
    cols_n = 4
    rows_n = math.ceil(len(preview_tiles) / cols_n)
    grid = np.zeros((rows_n * 320, cols_n * 320, 3), dtype=np.uint8)
    for i, tile in enumerate(preview_tiles):
        r, c = i // cols_n, i % cols_n
        grid[r * 320 : (r + 1) * 320, c * 320 : (c + 1) * 320] = tile
    cv2.imwrite(os.path.join(out_dir, "mv_alignment_check.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])

    out_json = os.path.join(out_dir, "mv_aligned.json")
    with open(out_json, "w") as f:
        json.dump({"target_res": args.target_res, "views": aligned_records, "anchors": anchor_records}, f, indent=2)
    print(f"=== [02b] SAVED {len(aligned_records)} ALIGNED 2K VIEWS -> {out_json} in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
