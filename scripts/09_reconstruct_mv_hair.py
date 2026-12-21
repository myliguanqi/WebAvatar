#!/usr/bin/env python3
"""
Step 09: Paper-Backed Multi-View 3D Hair Reconstruction (Clara)

References:
  - Nam et al., CVPR 2019 (facebookresearch/multiview_hair_capture):
      32-orientation 2D Gabor filter bank -> multi-view 3D orientation field triangulation
      via plane-normal covariance eigendecomposition -> RK2 strand tracing.
  - MonoHair / NeuralHaircut (ICCV 2023):
      Multi-view visual-hull 3D hair outer shell via marching cubes + Taubin smoothing
      + multi-view photographic surface baking.
  - GaussianHaircut (ECCV 2024) / HairGS (BMVC 2024):
      Photo-faithful outer hair volume paired with tens of thousands of strand-aligned
      fine 3D hair fibers rendered with dual-lobe Marschner / Kajiya-Kay shading.

Outputs:
  - public/assets/tex_hair_shell.jpg       (2048x2048 multi-view baked hair albedo)
  - public/assets/tex_hair_shell_norm.jpg  (2048x2048 micro-strand normal map)
  - public/assets/hair_groom.bin           (Compact photo hair shell + 40k Gabor strands)
  - public/assets/hair_meta.json           (Metadata, buffer offsets, bounds, counts)
"""

import argparse
import json
import os
import time
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


# =============================================================================
# 1. MESH & BUNDLE UTILITIES
# =============================================================================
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


def taubin_smooth(verts, tris, iters=8, lam=0.45, mu=-0.47):
    """Volume-preserving Taubin mesh smoothing."""
    V = len(verts)
    v = verts.astype(np.float64).copy()
    # Build adjacency list once via vectorized COO accumulation
    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    edges_a = np.concatenate([i0, i1, i1, i2, i2, i0])
    edges_b = np.concatenate([i1, i0, i2, i1, i0, i2])
    deg = np.zeros(V, dtype=np.float64)
    np.add.at(deg, edges_a, 1.0)
    deg = np.maximum(deg, 1.0)

    for _ in range(iters):
        for w in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, edges_a, v[edges_b])
            lap = acc / deg[:, None] - v
            v += w * lap
    return v.astype(np.float32)


def keep_largest_component(verts, tris):
    """Keep the largest connected triangle component."""
    V = len(verts)
    parent = np.arange(V, dtype=np.int32)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tris:
        ra, rb, rc = find(a), find(b), find(c)
        if ra != rb:
            parent[rb] = ra
        rc = find(c)
        ra = find(a)
        if ra != rc:
            parent[rc] = ra

    roots = np.array([find(i) for i in range(V)], dtype=np.int32)
    tri_roots = roots[tris[:, 0]]
    vals, counts = np.unique(tri_roots, return_counts=True)
    best_root = vals[int(np.argmax(counts))]
    keep_t = tris[tri_roots == best_root]

    used = np.unique(keep_t)
    remap = np.full(V, -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return verts[used].astype(np.float32), remap[keep_t].astype(np.int32)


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
    if len(hy) == 0:
        return zbuf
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


def push_pull_fill_rgb(img_rgb, valid_mask, sigmas=(2.0, 6.0, 16.0, 40.0, 96.0)):
    acc = img_rgb * valid_mask[..., None].astype(np.float32)
    w = valid_mask.astype(np.float32)
    out = img_rgb.copy()
    filled = valid_mask.copy()
    for s in sigmas:
        if filled.all():
            break
        num = cv2.GaussianBlur(acc, (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)
        ok = (~filled) & (den > 1e-4)
        out[ok] = num[ok] / den[ok][..., None]
        filled[ok] = True
        acc = out * filled[..., None].astype(np.float32)
        w = filled.astype(np.float32)
    return np.clip(out, 0.0, 1.0)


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


# =============================================================================
# 2. SEGMENTATION + 32-ORIENTATION GABOR FILTER BANK (Nam et al. CVPR 2019)
# =============================================================================
def compute_fg_and_hair_masks(im_bgr):
    im_f = im_bgr.astype(np.float32)
    corners = np.concatenate([im_f[:28, :28].reshape(-1, 3), im_f[:28, -28:].reshape(-1, 3)], axis=0)
    bg_bgr = np.median(corners, axis=0)
    dist = np.linalg.norm(im_f - bg_bgr[None, None, :], axis=-1)
    is_bg = dist < 12.5
    _, labels = cv2.connectedComponents(is_bg.astype(np.uint8) * 255, connectivity=4)
    border_labels = set(np.unique(labels[0, :])) | set(np.unique(labels[:, 0])) | set(np.unique(labels[:, -1]))
    border_labels.discard(0)
    fg = (~np.isin(labels, list(border_labels))).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Reject warm human skin (face, ears, neck) and cool neutral gray t-shirt
    is_skin = (rgb[..., 0] > 0.34) & ((rgb[..., 0] - rgb[..., 2]) > 0.068) & (lum > 0.24)
    is_shirt = (np.abs(rgb[..., 0] - rgb[..., 2]) < 0.052) & (lum > 0.14) & (lum < 0.36)
    # Dark brown brunette hair has warm R >= G >= B and low-to-mid luminance
    is_hair = (fg > 0) & (~is_skin) & (~is_shirt) & (lum < 0.44)
    # Keep tiny subtle parting skin inside hair mask closed only where tiny
    is_hair_u8 = is_hair.astype(np.uint8)
    is_hair_u8 = cv2.morphologyEx(is_hair_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    is_hair_u8 = cv2.morphologyEx(is_hair_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return fg > 0, is_hair_u8 > 0, rgb


def compute_gabor_orientation(im_bgr, n_angles=32):
    """
    32-orientation Gabor filter bank matching Nam et al. (CVPR 2019).
    Returns:
      dir_2d: (H, W, 2) float32 unit 2D hair tangent vector (dx, dy) in image coords.
      conf_2d: (H, W) float32 orientation confidence in [0, 1].
    """
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # Slight CLAHE / high-pass contrast boost helps dark brunette hair strands pop!
    blur = cv2.GaussianBlur(gray, (0, 0), 5.0)
    hp = gray - blur

    H, W = gray.shape
    thetas = np.linspace(0.0, np.pi, n_angles, endpoint=False, dtype=np.float32)
    max_resp = np.full((H, W), -1.0, dtype=np.float32)
    sum_resp = np.zeros((H, W), dtype=np.float32)
    best_theta = np.zeros((H, W), dtype=np.float32)

    for th in thetas:
        # In OpenCV getGaborKernel, theta is normal to stripe wave; strands run perpendicular!
        kern = cv2.getGaborKernel((15, 15), sigma=2.0, theta=float(th), lambd=4.8, gamma=0.45, psi=0.0, ktype=cv2.CV_32F)
        kern -= kern.mean()
        r = np.abs(cv2.filter2D(hp, cv2.CV_32F, kern))
        sum_resp += r
        better = r > max_resp
        max_resp[better] = r[better]
        best_theta[better] = th

    mean_resp = sum_resp / float(n_angles)
    raw_conf = np.maximum(max_resp - mean_resp, 0.0)
    # Normalize smoothly per image using 96th percentile
    norm_c = max(float(np.percentile(raw_conf, 96)), 1e-4)
    conf_2d = np.clip(raw_conf / norm_c, 0.0, 1.0)

    # Strand tangent vector is perpendicular to Gabor wave normal (cos th, sin th)
    dx = -np.sin(best_theta)
    dy = np.cos(best_theta)
    dir_2d = np.stack([dx, dy], axis=-1).astype(np.float32)
    return dir_2d, conf_2d


def load_mv_views(mv_dir, gnm_verts, gnm_tris):
    t0 = time.time()
    with open(os.path.join(mv_dir, "cameras_mv.json")) as f:
        cams = json.load(f)
    cam_map = {v["id"]: v for v in cams["views"]}

    use_ids = [
        "v01_left45", "v02_right45", "v03_left90", "v04_right90",
        "v05_left135", "v06_right135", "v07_back180",
        "v08_top_front", "v09_top_left", "v10_top_right", "v11_top_back", "v12_top_zenith",
    ]
    im_r135 = cv2.imread(os.path.join(mv_dir, "v06_right135.jpg"))
    views = []
    for vid in use_ids:
        if vid == "v05_left135":
            im_bgr = im_r135[:, ::-1].copy()
        else:
            im_bgr = cv2.imread(os.path.join(mv_dir, f"{vid}.jpg"))
        fg, hair, rgb = compute_fg_and_hair_masks(im_bgr)
        dir_2d, conf_2d = compute_gabor_orientation(im_bgr, n_angles=32)

        v = cam_map[vid]
        E = np.array(v["viewmat_centered"], dtype=np.float64)
        K = np.array(v["K"], dtype=np.float64)
        R, t = E[:3, :3], E[:3, 3]
        cam_pos = (-R.T @ t).astype(np.float32)
        H, W = int(v["H"]), int(v["W"])
        zbuf_gnm = render_exact_zbuffer(gnm_verts, gnm_tris, E, K, W, H)

        views.append({
            "id": vid,
            "bgr": im_bgr,
            "rgb": rgb,
            "fg": fg,
            "hair": hair,
            "dir_2d": dir_2d,
            "conf_2d": conf_2d,
            "zbuf_gnm": zbuf_gnm,
            "R": R.astype(np.float32),
            "t": t.astype(np.float32),
            "K": K.astype(np.float32),
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
            "H": H,
            "W": W,
            "cam_pos": cam_pos,
        })
    print(f"  [views] Loaded 12 views + 32-angle Gabor orientation maps in {time.time() - t0:.2f}s")
    return views


# =============================================================================
# 3. DENSE MULTI-VIEW VISUAL HULL CARVING -> SMOOTH 3D HAIR SHELL
# =============================================================================
def reconstruct_hair_shell(views, skull_verts, skull_norms, ear_verts, res=160):
    t0 = time.time()
    bmin = np.array([-0.125, -0.100, -0.160], dtype=np.float32)
    bmax = np.array([ 0.125,  0.205,  0.130], dtype=np.float32)
    xs = np.linspace(bmin[0], bmax[0], res, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], res, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], res, dtype=np.float32)
    dx, dy, dz = (bmax - bmin) / (res - 1)

    skull_tree = cKDTree(skull_verts)
    ear_tree = cKDTree(ear_verts)

    occ = np.zeros((res, res, res), dtype=np.float32)

    # Evaluate slice-by-slice along X for ultra-low memory & blazing speed (~3s!)
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    yy_f = yy.ravel()
    zz_f = zz.ravel()
    n_sl = len(yy_f)

    # Exclude lower shirt collar & central face early
    base_ok = (yy_f > -0.088) & ~((zz_f > 0.052) & (yy_f < 0.118))

    for ix, xv in enumerate(xs):
        pts = np.empty((n_sl, 3), dtype=np.float32)
        pts[:, 0] = xv
        pts[:, 1] = yy_f
        pts[:, 2] = zz_f

        # Exclude central face box explicitly
        ok = base_ok & ~((pts[:, 2] > 0.048) & (pts[:, 1] < 0.120) & (abs(xv) < 0.068))
        # Exclude lower jaw/chin front area
        ok &= ~((pts[:, 2] > 0.002) & (pts[:, 1] < 0.055) & (abs(xv) < 0.072))
        if not ok.any():
            continue

        idx_ok = np.where(ok)[0]
        p_ok = pts[idx_ok]

        # Signed distance to skull (keep outside -3.5mm so shell wraps tightly onto scalp)
        d_sk, i_sk = skull_tree.query(p_ok)
        sd_sk = np.sum((p_ok - skull_verts[i_sk]) * skull_norms[i_sk], axis=-1)
        near_ok = (sd_sk > -0.0040) & (sd_sk < 0.048)
        if not near_ok.any():
            continue
        idx_ok = idx_ok[near_ok]
        p_ok = p_ok[near_ok]
        sd_sk = sd_sk[near_ok]

        # Ear clearance so hair shell NEVER engulfs either ear pinna!
        d_ear, _ = ear_tree.query(p_ok)
        ear_ok = d_ear > 0.0032
        if not ear_ok.any():
            continue
        idx_ok = idx_ok[ear_ok]
        p_ok = p_ok[ear_ok]
        sd_sk = sd_sk[ear_ok]

        # Multi-view silhouette & hair-color consistency voting!
        n_fg_out = np.zeros(len(p_ok), dtype=np.int32)
        n_vis = np.zeros(len(p_ok), dtype=np.int32)
        n_hair = np.zeros(len(p_ok), dtype=np.int32)
        for v in views:
            pc = p_ok @ v["R"].T + v["t"][None, :]
            zv = np.maximum(pc[:, 2], 1e-4)
            u = np.round(v["fx"] * (pc[:, 0] / zv) + v["cx"]).astype(np.int32)
            vv = np.round(v["fy"] * (pc[:, 1] / zv) + v["cy"]).astype(np.int32)
            inb = (u >= 0) & (u < v["W"]) & (vv >= 0) & (vv < v["H"]) & (pc[:, 2] > 0.05)
            if not inb.any():
                continue
            ii = np.where(inb)[0]
            ui, vi, zi = u[ii], vv[ii], pc[ii, 2]
            fg_hit = v["fg"][vi, ui]
            n_fg_out[ii[~fg_hit]] += 1

            # Check unoccluded visibility against GNM head/ear/neck z-buffer
            vis = zi <= (v["zbuf_gnm"][vi, ui] + 0.0055)
            ii_v = ii[vis]
            if len(ii_v) > 0:
                n_vis[ii_v] += 1
                hair_hit = v["hair"][vv[ii_v], u[ii_v]]
                n_hair[ii_v[hair_hit]] += 1

        # Inside silhouette (allow <=1 outlier view for slight v11_top_back framing gap at lower nape)
        # AND >=58% of visible views agree it is HAIR (NOT skin, ear, or shirt!)
        hair_ratio = np.where(n_vis > 0, n_hair / np.maximum(n_vis, 1), 0.0)
        keep = (n_fg_out <= 1) & (n_vis >= 2) & (hair_ratio >= 0.58)
        if keep.any():
            sl_occ = np.zeros(n_sl, dtype=np.float32)
            sl_occ[idx_ok[keep]] = 1.0
            occ[ix] = sl_occ.reshape(res, res)

    print(f"  [hull] Carved {res}^3 volume: {(occ > 0.5).sum()} hair voxels in {time.time() - t0:.2f}s")

    # Smooth occupancy softly -> marching cubes -> keep largest component -> Taubin smooth
    occ_sm = gaussian_filter(occ, sigma=1.45)
    verts_mc, tris_mc, _, _ = marching_cubes(occ_sm, level=0.45, spacing=(dx, dy, dz))
    verts_mc += bmin[None, :]
    # Ensure outward-pointing triangle winding
    c_mid = np.array([0.0, 0.048, -0.015], dtype=np.float32)
    v0, v1, v2 = verts_mc[tris_mc[:, 0]], verts_mc[tris_mc[:, 1]], verts_mc[tris_mc[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    tc = (v0 + v1 + v2) / 3.0
    if np.median(np.sum(fn * (tc - c_mid[None, :]), axis=-1)) < 0:
        tris_mc = tris_mc[:, [0, 2, 1]]

    verts_mc, tris_mc = keep_largest_component(verts_mc, tris_mc)
    verts_mc = taubin_smooth(verts_mc, tris_mc, iters=16, lam=0.46, mu=-0.48)

    # Trim inner buried faces strictly inside the skull (sd_sk < -0.0045) to keep clean outer shell!
    _, idx_sk = skull_tree.query(verts_mc)
    sd_v = np.sum((verts_mc - skull_verts[idx_sk]) * skull_norms[idx_sk], axis=-1)
    # Keep triangles where at least 2 vertices are outside -4.0mm
    keep_tri = (sd_v[tris_mc] > -0.0040).sum(axis=1) >= 2
    tris_out = tris_mc[keep_tri]
    used = np.unique(tris_out)
    remap = np.full(len(verts_mc), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    s_verts = verts_mc[used].astype(np.float32)
    s_tris = remap[tris_out].astype(np.int32)
    s_verts, s_tris = keep_largest_component(s_verts, s_tris)
    s_norms = compute_vertex_normals(s_verts, s_tris)
    print(f"  [shell] Final smooth outer hair shell: {len(s_verts)} verts, {len(s_tris)} tris")
    return s_verts, s_tris, s_norms


def assign_polar_uv(verts, tris):
    """
    Seamless polar-equirectangular UV centered at C=(0, 0.045, -0.015).
    phi = 0 sits at the BACK of the head (-Z); seam at +/-pi falls across empty FRONT face opening!
    Triangles crossing the front seam are dropped (none should exist over the hair).
    """
    C = np.array([0.0, 0.045, -0.015], dtype=np.float32)
    d = verts - C[None, :]
    r = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
    dn = d / r[:, None]

    # Azimuth: 0 at back (-Z), +pi/2 at left (+X), -pi/2 at right (-X), +/-pi at front (+Z)
    phi = np.arctan2(dn[:, 0], -dn[:, 2])
    u = (phi + np.pi) / (2.0 * np.pi)  # 0..1, center 0.5 is back (-Z)
    # Elevation mapped smoothly from top crown (y=+1 -> v=0.04) to bottom nape (y=-1 -> v=0.96)
    theta = np.arccos(np.clip(dn[:, 1], -1.0, 1.0))  # 0 at zenith, pi at bottom
    v = 0.03 + 0.94 * (theta / np.pi)
    uvs = np.stack([u, v], axis=-1).astype(np.float32)

    # Filter any rare wrap-around triangles crossing the +/-pi seam
    tu = u[tris]
    seam_cross = (tu.max(axis=1) - tu.min(axis=1)) > 0.45
    if seam_cross.any():
        print(f"  [uv] Dropped {seam_cross.sum()} front-seam wrap triangles")
        tris = tris[~seam_cross]
    return uvs, tris


def bake_hair_shell_textures(s_verts, s_tris, s_norms, s_uvs, gnm_verts, gnm_tris, views, out_dir, S=2048):
    t0 = time.time()
    # Combine Head + Hair Shell for exact occlusion z-buffers!
    comb_verts = np.concatenate([gnm_verts, s_verts], axis=0)
    comb_tris = np.concatenate([gnm_tris, s_tris + len(gnm_verts)], axis=0)

    # Rasterize Hair Shell UV G-buffer
    tri_id = np.full((S, S), -1, dtype=np.int32)
    tri_uv = s_uvs[s_tris] * (S - 1)
    pts_int = np.round(tri_uv).astype(np.int32)
    for i in range(len(s_tris)):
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

    i0, i1, i2 = s_tris[tids, 0], s_tris[tids, 1], s_tris[tids, 2]
    pts = s_verts[i0] * w0[:, None] + s_verts[i1] * w1[:, None] + s_verts[i2] * w2[:, None]
    nrm = s_norms[i0] * w0[:, None] + s_norms[i1] * w1[:, None] + s_norms[i2] * w2[:, None]
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)

    acc_rgb = np.zeros((S, S, 3), dtype=np.float32)
    acc_w = np.zeros((S, S), dtype=np.float32)

    for v in views:
        zbuf = render_exact_zbuffer(comb_verts, comb_tris, np.vstack([np.hstack([v["R"], v["t"][:, None]]), [0, 0, 0, 1]]), v["K"], v["W"], v["H"])
        v["zbuf_comb"] = zbuf  # Save for exact 3D Gabor orientation triangulation!

        vdir = v["cam_pos"][None, :] - pts
        vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-6)
        cos_a = np.sum(nrm * vdir, axis=-1)
        pc = pts @ v["R"].T + v["t"][None, :]
        z = pc[:, 2]
        u = v["fx"] * (pc[:, 0] / np.maximum(z, 1e-4)) + v["cx"]
        vv = v["fy"] * (pc[:, 1] / np.maximum(z, 1e-4)) + v["cy"]

        inb = (z > 0.05) & (u >= 1.5) & (u < v["W"] - 2.5) & (vv >= 1.5) & (vv < v["H"] - 2.5) & (cos_a > 0.14)
        if not inb.any():
            continue
        idx = np.where(inb)[0]
        ux_r = np.round(u[idx]).astype(np.int32)
        vy_r = np.round(vv[idx]).astype(np.int32)
        vis = (z[idx] <= zbuf[vy_r, ux_r] + 0.0055) & v["hair"][vy_r, ux_r]
        idx = idx[vis]
        if len(idx) == 0:
            continue

        # Lanczos4 high-sharpness sampling from real 1024px studio photo
        N = len(idx)
        W_blk = 4096
        H_blk = (N + W_blk - 1) // W_blk
        pad = H_blk * W_blk - N
        ux_f = u[idx].astype(np.float32)
        vy_f = vv[idx].astype(np.float32)
        if pad > 0:
            ux_f = np.pad(ux_f, (0, pad), mode="edge")
            vy_f = np.pad(vy_f, (0, pad), mode="edge")
        # Gentle unsharp lift so baked hair shell strands stay razor-crisp!
        im_src = v["rgb"]
        im_sharp = np.clip(im_src + (im_src - cv2.GaussianBlur(im_src, (0, 0), 0.9)) * 0.35, 0.0, 1.0)
        samp = cv2.remap(im_sharp, ux_f.reshape(H_blk, W_blk), vy_f.reshape(H_blk, W_blk),
                         interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        samp = np.clip(samp.reshape(-1, 3)[:N], 0.0, 1.0)

        # Reject warm neck/ear skin fringe pixels & ultra-black pinholes!
        s_lum = 0.299 * samp[:, 0] + 0.587 * samp[:, 1] + 0.114 * samp[:, 2]
        s_rb = samp[:, 0] - samp[:, 2]
        pure_hair = (s_lum > 0.055) & (s_lum < 0.38) & (s_rb < 0.125)
        if not pure_hair.any():
            continue
        idx = idx[pure_hair]
        samp = samp[pure_hair]

        w = (np.maximum(cos_a[idx], 0.0) ** 5.5)
        acc_rgb[vy[idx], vx[idx]] += samp * w[:, None]
        acc_w[vy[idx], vx[idx]] += w

    hit = acc_w > 1e-5
    tex = np.zeros((S, S, 3), dtype=np.float32)
    tex[hit] = acc_rgb[hit] / acc_w[hit][..., None]
    # Remove any isolated dark/warm outlier specks before push-pull filling crevices cleanly!
    t_lum = 0.299 * tex[..., 0] + 0.587 * tex[..., 1] + 0.114 * tex[..., 2]
    t_rb = tex[..., 0] - tex[..., 2]
    clean_hit = hit & (t_lum > 0.050) & (t_rb < 0.120)
    if valid.any():
        tex = push_pull_fill_rgb(tex, clean_hit)
    tex_u8 = dilate_uv_border(np.clip(tex * 255.0, 0, 255).astype(np.uint8), valid, iters=18)
    p_alb = os.path.join(out_dir, "tex_hair_shell.jpg")
    cv2.imwrite(p_alb, cv2.cvtColor(tex_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Synthesize crisp 2K micro-strand tangent-space normal map from baked hair shell luminance
    rgb_f = tex_u8.astype(np.float32) / 255.0
    lum = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    b0 = cv2.GaussianBlur(lum, (0, 0), 0.7)
    b1 = cv2.GaussianBlur(lum, (0, 0), 2.4)
    b2 = cv2.GaussianBlur(lum, (0, 0), 6.0)
    height = (b0 - b1) * 1.9 + (b1 - b2) * 0.9
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    strength = 13.0
    nx = np.clip(-gx * strength, -0.78, 0.78)
    ny = np.clip(gy * strength, -0.78, 0.78)
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.22))
    nl = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm_u8 = np.zeros((S, S, 3), dtype=np.uint8)
    nrm_u8[..., 0] = np.clip((nx / nl * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrm_u8[..., 1] = np.clip((ny / nl * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrm_u8[..., 2] = np.clip((nz / nl * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrm_u8[~valid] = (128, 128, 255)
    nrm_u8 = dilate_uv_border(nrm_u8, valid, iters=12)
    p_nrm = os.path.join(out_dir, "tex_hair_shell_norm.jpg")
    cv2.imwrite(p_nrm, cv2.cvtColor(nrm_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])

    print(f"  [bake] Saved {p_alb} & {p_nrm} ({S}x{S}, hit={hit.sum()}/{valid.sum()} px) in {time.time() - t0:.2f}s")
    return rgb_f


# =============================================================================
# 4. MULTI-VIEW 3D GABOR ORIENTATION TRIANGULATION & RK2 STRAND TRACING
# =============================================================================
def build_coarse_flow(pos, nrm):
    """Coarse anatomical root->tip sign disambiguation field matching Clara's left-side part."""
    s = np.linspace(0.0, 1.0, 32, dtype=np.float32)
    p0 = np.array([0.022, 0.132, 0.080], dtype=np.float32)
    p1 = np.array([0.019, 0.164, 0.032], dtype=np.float32)
    p2 = np.array([0.012, 0.169, -0.020], dtype=np.float32)
    part = ((1 - s) ** 2)[:, None] * p0 + (2 * (1 - s) * s)[:, None] * p1 + (s ** 2)[:, None] * p2

    d_part = np.linalg.norm(pos[:, None, :] - part[None, :, :], axis=-1)
    near_p = part[np.argmin(d_part, axis=1)]
    sgn = np.where(pos[:, 0] >= near_p[:, 0], 1.0, -1.0).astype(np.float32)
    w_back = np.clip((0.025 - pos[:, 2]) / 0.070, 0.0, 1.0)
    f = np.stack([
        sgn * (0.72 - 0.55 * w_back),
        -0.35 - 0.62 * w_back,
        -0.75 + 0.55 * w_back,
    ], axis=-1).astype(np.float32)
    f -= np.sum(f * nrm, axis=-1, keepdims=True) * nrm
    return f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-6)


def triangulate_gabor_3d_tangents(s_verts, s_tris, s_norms, views):
    """
    Exact multi-view 3D orientation triangulation (Nam et al. CVPR 2019):
      For each visible view, form back-projected plane normal n_cam = cross([dx, dy, 0], ray_cam).
      Accumulate A = sum(w * n_w n_w^T); t_3d = smallest eigenvector of A!
    """
    t0 = time.time()
    N = len(s_verts)
    A = np.zeros((N, 3, 3), dtype=np.float32)
    w_tot = np.zeros(N, dtype=np.float32)

    for v in views:
        vdir = v["cam_pos"][None, :] - s_verts
        vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-6)
        cos_a = np.sum(s_norms * vdir, axis=-1)
        pc = s_verts @ v["R"].T + v["t"][None, :]
        z = pc[:, 2]
        u = v["fx"] * (pc[:, 0] / np.maximum(z, 1e-4)) + v["cx"]
        vv = v["fy"] * (pc[:, 1] / np.maximum(z, 1e-4)) + v["cy"]

        inb = (z > 0.05) & (u >= 2) & (u < v["W"] - 3) & (vv >= 2) & (vv < v["H"] - 3) & (cos_a > 0.18)
        if not inb.any():
            continue
        idx = np.where(inb)[0]
        ui = np.round(u[idx]).astype(np.int32)
        vi = np.round(vv[idx]).astype(np.int32)
        vis = (z[idx] <= v["zbuf_comb"][vi, ui] + 0.006) & v["hair"][vi, ui]
        idx = idx[vis]; ui = ui[vis]; vi = vi[vis]
        if len(idx) == 0:
            continue

        d2 = v["dir_2d"][vi, ui]       # (M, 2)
        conf = v["conf_2d"][vi, ui]    # (M,)
        w = (cos_a[idx] ** 2) * (0.15 + 0.85 * conf)

        # Back-projected line-plane normal in camera space
        t2_cam = np.stack([d2[:, 0], d2[:, 1], np.zeros(len(idx), np.float32)], axis=-1)
        ray_cam = np.stack([(u[idx] - v["cx"]) / v["fx"], (vv[idx] - v["cy"]) / v["fy"], np.ones(len(idx), np.float32)], axis=-1)
        n_cam = np.cross(t2_cam, ray_cam)
        n_cam /= np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-6)
        n_w = n_cam @ v["R"]  # R^T * n_cam

        outer = n_w[:, :, None] * n_w[:, None, :] * w[:, None, None]
        A[idx] += outer
        w_tot[idx] += w

    coarse = build_coarse_flow(s_verts, s_norms)
    tangs = coarse.copy()

    ok = w_tot > 0.25
    if ok.any():
        # Batched symmetric eigendecomposition -> smallest eigenvector is true 3D tangent!
        _, eigvecs = np.linalg.eigh(A[ok])
        t_est = eigvecs[:, :, 0]
        # Project onto shell tangent plane
        t_est -= np.sum(t_est * s_norms[ok], axis=-1, keepdims=True) * s_norms[ok]
        t_len = np.linalg.norm(t_est, axis=-1, keepdims=True)
        good = t_len[:, 0] > 0.25
        t_est = t_est / np.maximum(t_len, 1e-6)
        # Disambiguate sign against coarse root->tip flow!
        flip = np.sum(t_est * coarse[ok], axis=-1) < 0.0
        t_est[flip] = -t_est[flip]
        # Blend lightly toward coarse where view confidence is weak
        blend = np.clip((w_tot[ok] - 0.25) / 1.25, 0.0, 1.0)
        mixed = np.where(good[:, None], t_est * blend[:, None] + coarse[ok] * (1.0 - blend[:, None]), coarse[ok])
        mixed /= np.maximum(np.linalg.norm(mixed, axis=-1, keepdims=True), 1e-6)
        tangs[ok] = mixed

    # 4 iterations of tangent-plane Laplacian smoothing along mesh edges -> silky coherent field!
    i0, i1, i2 = s_tris[:, 0], s_tris[:, 1], s_tris[:, 2]
    ea = np.concatenate([i0, i1, i1, i2, i2, i0])
    eb = np.concatenate([i1, i0, i2, i1, i0, i2])
    deg = np.zeros(N, dtype=np.float32)
    np.add.at(deg, ea, 1.0)
    deg = np.maximum(deg, 1.0)
    for _ in range(4):
        acc = np.zeros_like(tangs)
        np.add.at(acc, ea, tangs[eb])
        t_avg = acc / deg[:, None]
        tangs = tangs * 0.40 + t_avg * 0.60
        tangs -= np.sum(tangs * s_norms, axis=-1, keepdims=True) * s_norms
        tangs /= np.maximum(np.linalg.norm(tangs, axis=-1, keepdims=True), 1e-6)

    print(f"  [gabor3d] Triangulated 3D hair tangents ({ok.mean()*100:.1f}% multi-view locked) in {time.time() - t0:.2f}s")
    return tangs.astype(np.float32)


def trace_rk2_strands(s_verts, s_tris, s_norms, s_tangs, s_uvs, s_alpha, tex_hair_rgb, skull_verts, skull_whead, rng):
    """
    Trace 40,000 fine 3D micro-strands along the real multi-view Gabor 3D orientation field:
      - 24,000 outer surface detail strands hugging the photo-baked Hair Shell
      - 12,000 feathered edge transition strands (forehead hairline, parting, behind-ear, nape)
      -  4,000 delicate silhouette flyaways catching studio rim light
    """
    t0 = time.time()
    shell_tree = cKDTree(s_verts)
    skull_tree = cKDTree(skull_verts)
    S_tex = tex_hair_rgb.shape[0]

    # Triangle sampling CDF weighted by area
    v0, v1, v2 = s_verts[s_tris[:, 0]], s_verts[s_tris[:, 1]], s_verts[s_tris[:, 2]]
    t_area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    t_alpha = (s_alpha[s_tris[:, 0]] + s_alpha[s_tris[:, 1]] + s_alpha[s_tris[:, 2]]) / 3.0

    # Sample surface weights
    p_surf = t_area * (0.4 + 0.6 * t_alpha)
    p_surf /= p_surf.sum()
    # Edge/transition weights (concentrated where shell feathers into hairline, ears, and nape!)
    is_edge = (t_alpha > 0.05) & (t_alpha < 0.88)
    p_edge = t_area * np.where(is_edge, 4.0, 0.08)
    p_edge /= p_edge.sum()

    def sample_mesh_pts(count, prob_w):
        chosen = rng.choice(len(s_tris), size=count, p=prob_w)
        r1 = np.sqrt(rng.random(count, dtype=np.float32))
        r2 = rng.random(count, dtype=np.float32)
        w0 = 1.0 - r1
        w1 = r1 * (1.0 - r2)
        w2 = r1 * r2
        i0, i1, i2 = s_tris[chosen, 0], s_tris[chosen, 1], s_tris[chosen, 2]
        p = s_verts[i0] * w0[:, None] + s_verts[i1] * w1[:, None] + s_verts[i2] * w2[:, None]
        n = s_norms[i0] * w0[:, None] + s_norms[i1] * w1[:, None] + s_norms[i2] * w2[:, None]
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        t = s_tangs[i0] * w0[:, None] + s_tangs[i1] * w1[:, None] + s_tangs[i2] * w2[:, None]
        t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-6)
        uv = s_uvs[i0] * w0[:, None] + s_uvs[i1] * w1[:, None] + s_uvs[i2] * w2[:, None]
        return p, n, t, uv

    def sample_field(pts):
        _, idx = shell_tree.query(pts)
        return s_verts[idx], s_norms[idx], s_tangs[idx]

    n_surf, n_edge, n_fly = 24000, 12000, 4000
    n_total = n_surf + n_edge + n_fly
    n_pts = 8

    out_pos = np.zeros((n_total, n_pts, 3), dtype=np.float32)
    out_tan = np.zeros((n_total, n_pts, 3), dtype=np.float32)
    out_rgb = np.zeros((n_total, 3), dtype=np.uint8)
    out_attr = np.zeros((n_total, 4), dtype=np.uint8)

    configs = [
        (0,              n_surf, p_surf, (0.025, 0.052), (0.0003, 0.0020), (0.26, 0.40), 1),
        (n_surf,         n_edge, p_edge, (0.014, 0.032), (0.0001, 0.0014), (0.24, 0.36), 0),
        (n_surf + n_edge, n_fly, p_surf, (0.028, 0.058), (0.0016, 0.0044), (0.18, 0.28), 2),
    ]

    for start, cnt, prob_w, len_r, off_r, w_r, kind in configs:
        p0, n0, t0_v, uv0 = sample_mesh_pts(cnt, prob_w)
        lens = rng.uniform(len_r[0], len_r[1], size=cnt).astype(np.float32)
        step = lens / float(n_pts - 1)
        rad_off = rng.uniform(off_r[0], off_r[1], size=cnt).astype(np.float32)
        wave_amp = rng.uniform(0.00015, 0.00065 if kind != 2 else 0.0018, size=cnt).astype(np.float32)
        wave_ph = rng.uniform(0.0, 6.28, size=cnt).astype(np.float32)

        cur_p = p0 + n0 * rad_off[:, None]
        cur_t = t0_v.copy()
        lat = np.cross(n0, cur_t)
        lat /= np.maximum(np.linalg.norm(lat, axis=-1, keepdims=True), 1e-6)

        pts_blk = np.zeros((cnt, n_pts, 3), dtype=np.float32)
        pts_blk[:, 0] = cur_p

        # Vectorized RK2 integration along real triangulated Gabor 3D tangent field!
        for j in range(1, n_pts):
            tt = j / float(n_pts - 1)
            # Midpoint k1
            _, _, k1 = sample_field(cur_p)
            # Keep direction coherent with previous tangent (no sudden flip)
            flip1 = np.sum(k1 * cur_t, axis=-1) < 0.0
            k1[flip1] = -k1[flip1]
            p_mid = cur_p + k1 * (0.5 * step)[:, None]
            sp_m, sn_m, k2 = sample_field(p_mid)
            flip2 = np.sum(k2 * k1, axis=-1) < 0.0
            k2[flip2] = -k2[flip2]

            nxt = cur_p + k2 * step[:, None]
            # Hug smoothly to desired offset outside Hair Shell (arch gently on flyaways)
            if kind == 2:
                desired_o = rad_off * (0.45 + 0.95 * np.sin(tt * np.pi))
            else:
                desired_o = rad_off * (0.65 + 0.35 * np.sin(tt * np.pi))
            sp_n, sn_n, _ = sample_field(nxt)
            sd_n = np.sum((nxt - sp_n) * sn_n, axis=-1)
            pull = 0.55 if kind != 2 else 0.35
            nxt += sn_n * ((desired_o - sd_n) * pull)[:, None]
            # Subtle organic strand wave
            nxt += lat * (np.sin(tt * 5.0 + wave_ph) * wave_amp * tt)[:, None]

            pts_blk[:, j] = nxt
            cur_p = nxt
            cur_t = k2

        # Compute exact unit tangents
        tans_blk = np.zeros_like(pts_blk)
        tans_blk[:, 0] = pts_blk[:, 1] - pts_blk[:, 0]
        tans_blk[:, -1] = pts_blk[:, -1] - pts_blk[:, -2]
        tans_blk[:, 1:-1] = pts_blk[:, 2:] - pts_blk[:, :-2]
        tans_blk /= np.maximum(np.linalg.norm(tans_blk, axis=-1, keepdims=True), 1e-6)

        # Sample exact photographic RGB from baked Hair Shell albedo!
        ux = np.clip(np.round(uv0[:, 0] * (S_tex - 1)).astype(np.int32), 0, S_tex - 1)
        vy = np.clip(np.round(uv0[:, 1] * (S_tex - 1)).astype(np.int32), 0, S_tex - 1)
        base_col = tex_hair_rgb[vy, ux]
        tint = rng.uniform(0.76, 1.28, size=(cnt, 1)).astype(np.float32)
        if kind == 2:
            tint *= 1.18  # Subtle sunlit warmth on wispy outer flyaways
        rgb_blk = np.clip(base_col * tint * 255.0, 12, 195).astype(np.uint8)

        # LBS weights from nearest skull vertex
        _, sk_i = skull_tree.query(p0)
        wh = np.clip(skull_whead[sk_i] * 255.0, 0, 255).astype(np.uint8)

        out_pos[start:start + cnt] = pts_blk
        out_tan[start:start + cnt] = tans_blk
        out_rgb[start:start + cnt] = rgb_blk
        out_attr[start:start + cnt, 0] = np.clip(rng.uniform(w_r[0], w_r[1], size=cnt) * 255.0, 0, 255).astype(np.uint8)
        out_attr[start:start + cnt, 1] = np.clip(rng.uniform(0.72, 1.00, size=cnt) * 255.0, 0, 255).astype(np.uint8)
        out_attr[start:start + cnt, 2] = wh
        out_attr[start:start + cnt, 3] = kind

    print(f"  [strands] Traced {n_total} RK2 Gabor 3D strands ({n_total * n_pts} pts) in {time.time() - t0:.2f}s")
    return out_pos, out_tan, out_rgb, out_attr


def save_gabor_diag(views, diag_dir):
    if not diag_dir:
        return
    os.makedirs(diag_dir, exist_ok=True)
    panels = []
    for vid in ("v03_left90", "v07_back180"):
        v = next((x for x in views if x["id"] == vid), None)
        if v is None:
            continue
        vis = v["bgr"].copy()
        step = 18
        for y in range(step, v["H"] - step, step):
            for x in range(step, v["W"] - step, step):
                if v["hair"][y, x] and v["conf_2d"][y, x] > 0.25:
                    dx, dy = v["dir_2d"][y, x] * 7.5
                    cv2.line(vis, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), (80, 240, 120), 1, cv2.LINE_AA)
        panels.append(cv2.resize(vis, (512, 512), interpolation=cv2.INTER_AREA))
    if panels:
        out_p = os.path.join(diag_dir, "gabor_check.png")
        cv2.imwrite(out_p, np.concatenate(panels, axis=1))
        print(f"  [diag] Saved {out_p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets_dir", default="public/assets")
    ap.add_argument("--mv_dir", default="assets/mv_4k")
    ap.add_argument("--voxel_res", type=int, default=160)
    ap.add_argument("--tex_res", type=int, default=2048)
    ap.add_argument("--diag_dir", default="")
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    t_all = time.time()
    rng = np.random.default_rng(args.seed)
    print("=== [09] MULTI-VIEW HAIR RECONSTRUCTION (GABOR 3D + PHOTO SHELL + 40K STRANDS) ===")

    meta, arrays = load_bundle(args.assets_dir)
    gnm_verts = arrays["baseVerts"].astype(np.float32)
    gnm_tris = arrays["triangles"].astype(np.int32)
    skin_tris = gnm_tris[arrays["triUdim"] == 0]
    skin_v_ids = np.unique(skin_tris)
    vnorms = compute_vertex_normals(gnm_verts, skin_tris)
    skull_verts = gnm_verts[skin_v_ids]
    skull_norms = vnorms[skin_v_ids]
    lbs_w = arrays["lbsWeights"][skin_v_ids, :2].astype(np.float32)
    skull_whead = np.clip(lbs_w[:, 1] / np.maximum(lbs_w.sum(axis=-1), 1e-6), 0.0, 1.0)

    ear_mask = (
        (np.abs(skull_verts[:, 0]) > 0.0705)
        & (skull_verts[:, 1] > 0.004) & (skull_verts[:, 1] < 0.068)
        & (skull_verts[:, 2] > -0.032) & (skull_verts[:, 2] < 0.012)
    )
    ear_verts = skull_verts[ear_mask]

    # Part A: Load 12 calibrated reference photos + 32-angle Gabor orientation maps
    views = load_mv_views(args.mv_dir, gnm_verts, skin_tris)
    save_gabor_diag(views, args.diag_dir)

    # Part B: Dense visual-hull carving -> smooth Taubin 3D hair outer shell
    s_verts, s_tris, s_norms = reconstruct_hair_shell(views, skull_verts, skull_norms, ear_verts, res=args.voxel_res)
    s_uvs, s_tris = assign_polar_uv(s_verts, s_tris)
    s_norms = compute_vertex_normals(s_verts, s_tris)

    # Bake 2K multi-view photographic albedo & micro-strand normal map
    tex_hair_rgb = bake_hair_shell_textures(
        s_verts, s_tris, s_norms, s_uvs, gnm_verts, skin_tris, views, args.assets_dir, S=args.tex_res
    )

    # Part C: Triangulate exact 3D Gabor orientation field on the Hair Shell
    s_tangs = triangulate_gabor_3d_tangents(s_verts, s_tris, s_norms, views)

    # Compute smooth vertex feather alpha + 2-joint LBS weights + nape tip factor
    skull_tree = cKDTree(skull_verts)
    ear_tree = cKDTree(ear_verts)
    _, idx_sk = skull_tree.query(s_verts)
    sd_sk = np.sum((s_verts - skull_verts[idx_sk]) * skull_norms[idx_sk], axis=-1)
    d_ear, _ = ear_tree.query(s_verts)
    w_head = skull_whead[idx_sk]

    def ss(e0, e1, x):
        t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # Smooth feathering at forehead hairline, near both ears, and at lowest nape edge
    fade_forehead = 1.0 - ss(0.010, 0.052, s_verts[:, 2]) * (1.0 - ss(0.004, 0.018, sd_sk))
    fade_ear = ss(0.0040, 0.0135, d_ear)
    y_min_nape = float(np.percentile(s_verts[:, 1], 1))
    fade_nape = ss(y_min_nape - 0.001, y_min_nape + 0.020, s_verts[:, 1])
    s_alpha = np.clip(fade_forehead * fade_ear * fade_nape, 0.0, 1.0).astype(np.float32)

    # Subtle tipFactor for gentle damped inertia at lower nape
    s_tip = np.clip((0.06 - s_verts[:, 1]) / 0.14, 0.0, 1.0).astype(np.float32)
    s_meta = np.stack([w_head, s_alpha, s_tip], axis=-1).astype(np.float32)  # (V, 3)

    # Trace 40,000 real RK2-integrated Gabor 3D micro-strands!
    st_pos, st_tan, st_rgb, st_attr = trace_rk2_strands(
        s_verts, s_tris, s_norms, s_tangs, s_uvs, s_alpha, tex_hair_rgb, skull_verts, skull_whead, rng
    )

    # Compute smooth 4-vertex scalp/head/neck anchors (excludes front face features & protruding ears)
    # so hair stays 100% locked to the deforming scalp during blink, brow_lift, brow_knit, smile_open, etc.!
    is_face_feat = (
        (skull_verts[:, 2] > 0.030)
        & (skull_verts[:, 1] < 0.095)
        & (np.abs(skull_verts[:, 0]) < 0.068)
    )
    is_ear_anchor = (
        (np.abs(skull_verts[:, 0]) > 0.070)
        & (skull_verts[:, 1] > 0.004) & (skull_verts[:, 1] < 0.068)
        & (skull_verts[:, 2] > -0.032) & (skull_verts[:, 2] < 0.012)
    )
    anchor_ids = skin_v_ids[(~is_face_feat) & (~is_ear_anchor)]
    anchor_tree = cKDTree(gnm_verts[anchor_ids])

    def build_anchors(query_pts, sigma=0.015):
        dists, nn = anchor_tree.query(query_pts, k=4)
        w_f = np.exp(-0.5 * (dists / sigma) ** 2)
        w_f /= np.maximum(w_f.sum(axis=-1, keepdims=True), 1e-8)
        # Quantize weights to uint8 summing strictly to 255
        w_u8 = np.floor(w_f * 255.0).astype(np.uint8)
        rem = 255 - w_u8.sum(axis=-1)
        best_col = np.argmax(w_f, axis=-1)
        w_u8[np.arange(len(query_pts)), best_col] += rem.astype(np.uint8)
        w_norm = w_u8.astype(np.float32) / 255.0
        g_idx = anchor_ids[nn].astype(np.uint16)
        c0 = (gnm_verts[g_idx] * w_norm[:, :, None]).sum(axis=1).astype(np.float32)
        return g_idx, w_u8, c0

    sh_anc_idx, sh_anc_w, sh_c0 = build_anchors(s_verts, sigma=0.015)
    sh_off = (s_verts - sh_c0).astype(np.float32)
    st_anc_idx, st_anc_w, st_c0 = build_anchors(st_pos[:, 0], sigma=0.015)
    print(f"  [anchors] Built 4-vertex scalp anchors from {len(anchor_ids)} skin verts "
          f"(shell={len(sh_anc_idx)}, strands={len(st_anc_idx)})")

    # Pack compact binary: public/assets/hair_groom.bin + hair_meta.json
    bmin = st_pos.reshape(-1, 3).min(axis=0).astype(np.float32) - 0.002
    bmax = st_pos.reshape(-1, 3).max(axis=0).astype(np.float32) + 0.002
    span = np.maximum(bmax - bmin, 1e-5)
    st_pos_i16 = np.clip(np.round(((st_pos - bmin) / span * 2.0 - 1.0) * 32767.0), -32767, 32767).astype(np.int16)
    st_tan_i8 = np.clip(np.round(st_tan * 127.0), -127, 127).astype(np.int8)

    chunks_map = [
        ("shellPos",        s_verts.astype(np.float32)),
        ("shellNorm",       s_norms.astype(np.float32)),
        ("shellTang",       s_tangs.astype(np.float32)),
        ("shellUv",         s_uvs.astype(np.float32)),
        ("shellMeta",       s_meta.astype(np.float32)),  # [wHead, alpha, tipFactor]
        ("shellIdx",        s_tris.astype(np.uint32)),
        ("shellOffset",     sh_off),
        ("shellAnchorIdx",  sh_anc_idx),
        ("shellAnchorW",    sh_anc_w),
        ("strandPos",       st_pos_i16),
        ("strandTan",       st_tan_i8),
        ("strandRgb",       st_rgb),
        ("strandAttr",      st_attr),
        ("strandAnchorIdx", st_anc_idx),
        ("strandAnchorW",   st_anc_w),
        ("strandAnchorC0",  st_c0),
    ]
    layout, out_chunks, offset = {}, [], 0
    for name, arr in chunks_map:
        ca = np.ascontiguousarray(arr)
        raw = ca.tobytes()
        layout[name] = {
            "offset": offset,
            "byteLength": len(raw),
            "dtype": str(ca.dtype),
            "shape": list(ca.shape),
        }
        out_chunks.append(raw)
        offset += len(raw)
        pad = (4 - (offset % 4)) % 4
        if pad:
            out_chunks.append(b"\x00" * pad)
            offset += pad

    hair_bin = os.path.join(args.assets_dir, "hair_groom.bin")
    hair_meta_p = os.path.join(args.assets_dir, "hair_meta.json")
    with open(hair_bin, "wb") as f:
        for ch in out_chunks:
            f.write(ch)

    hair_meta = {
        "version": 3,
        "kind": "mv_shell_gabor_strands",
        "hasScalpAnchors": True,
        "numShellVerts": int(len(s_verts)),
        "numShellTris": int(len(s_tris)),
        "numStrands": int(len(st_pos)),
        "strandPoints": int(st_pos.shape[1]),
        "strandBboxMin": bmin.tolist(),
        "strandBboxMax": bmax.tolist(),
        "headCenter": [0.0, 0.055, -0.012],
        "headRadius": 0.088,
        "textures": {
            "shellAlbedo": "/assets/tex_hair_shell.jpg",
            "shellNormal": "/assets/tex_hair_shell_norm.jpg",
        },
        "layout": layout,
    }
    with open(hair_meta_p, "w") as f:
        json.dump(hair_meta, f, indent=2)

    print(f"  [save] Wrote {hair_bin} ({offset / 1e6:.2f} MB) and {hair_meta_p}")
    print(f"=== [09] COMPLETE in {time.time() - t_all:.1f}s ===")


if __name__ == "__main__":
    main()
