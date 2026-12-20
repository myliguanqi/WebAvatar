#!/usr/bin/env python3
"""Step 02: OOM-free VGGT-1B 360-degree camera pose & masked 3D point cloud recovery."""
import argparse
import glob
import os
import sys
import cv2
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/content/work")
    parser.add_argument("--subject", default="portrait_neutral")
    parser.add_argument("--max_points", type=int, default=80000)
    args = parser.parse_args()

    sys.path.insert(0, os.path.join(args.work_dir, "HumanOrbit", "vggt"))
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map

    orbit_dir = os.path.join(args.work_dir, "outputs", args.subject, "orbit")
    img_paths = sorted(glob.glob(os.path.join(orbit_dir, "images_segmented", "*.jpg")))
    if not img_paths:
        img_paths = sorted(glob.glob(os.path.join(orbit_dir, "images_segmented", "*.png")))
    mask_paths = sorted(glob.glob(os.path.join(orbit_dir, "masks", "*.png")))
    assert len(img_paths) > 0 and len(img_paths) == len(mask_paths), (
        f"Expected matching images_segmented and masks in {orbit_dir}, got {len(img_paths)} vs {len(mask_paths)}"
    )

    N = len(img_paths)
    print(f"=== [02] VGGT-1B CAMERA RECOVERY: {args.subject} ({N} frames) ===")
    orig_imgs = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in img_paths]
    orig_masks = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in mask_paths]
    H, W = orig_imgs[0].shape[:2]
    S = max(H, W)
    pad_y = (S - H) // 2
    pad_x = (S - W) // 2
    RES = 518
    scale = S / float(RES)

    imgs_518, masks_518 = [], []
    for im, mk in zip(orig_imgs, orig_masks):
        sq = cv2.copyMakeBorder(
            im, pad_y, S - H - pad_y, pad_x, S - W - pad_x,
            cv2.BORDER_CONSTANT, value=(255, 255, 255),
        )
        mk_sq = cv2.copyMakeBorder(
            mk, pad_y, S - H - pad_y, pad_x, S - W - pad_x,
            cv2.BORDER_CONSTANT, value=0,
        )
        imgs_518.append(cv2.resize(sq, (RES, RES), interpolation=cv2.INTER_AREA))
        masks_518.append(cv2.resize(mk_sq, (RES, RES), interpolation=cv2.INTER_NEAREST))

    device = "cuda"
    imgs_t = torch.from_numpy(np.stack(imgs_518)).permute(0, 3, 1, 2).float().to(device) / 255.0

    torch.cuda.empty_cache()
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        batched = imgs_t[None]
        agg_tokens, ps_idx = model.aggregator(batched)
        pose_enc = model.camera_head(agg_tokens)[-1]
        extri_518, intri_518 = pose_encoding_to_extri_intri(pose_enc, (RES, RES))
        depth_map, depth_conf = model.depth_head(agg_tokens, batched, ps_idx)

    extri = extri_518.squeeze(0).float().cpu().numpy()
    intri = intri_518.squeeze(0).float().cpu().numpy()
    depth = depth_map.squeeze(0).squeeze(-1).float().cpu().numpy()
    dconf = depth_conf.squeeze(0).float().cpu().numpy()

    pts_unproj = unproject_depth_map_to_point_map(depth[..., None], extri, intri)

    # Rescale intrinsics cleanly back to original (W, H) pixels
    intri_orig = intri.copy()
    intri_orig[:, 0, 0] *= scale
    intri_orig[:, 1, 1] *= scale
    intri_orig[:, 0, 2] = intri_orig[:, 0, 2] * scale - pad_x
    intri_orig[:, 1, 2] = intri_orig[:, 1, 2] * scale - pad_y

    masks_518_arr = np.stack(masks_518) > 127
    conf_thresh = np.percentile(dconf[masks_518_arr], 35)
    valid = masks_518_arr & (dconf >= conf_thresh)
    pts_all = pts_unproj[valid]
    cols_all = np.stack(imgs_518)[valid]

    rng = np.random.default_rng(42)
    sel = rng.choice(len(pts_all), size=min(args.max_points, len(pts_all)), replace=False)
    pts_sub = pts_all[sel].astype(np.float32)
    cols_sub = cols_all[sel].astype(np.uint8)

    cam_centers = np.array([-extri[i, :, :3].T @ extri[i, :, 3] for i in range(N)])
    rel_cams = cam_centers - pts_sub.mean(axis=0)
    radii = np.linalg.norm(rel_cams, axis=1)
    azim = np.degrees(np.arctan2(rel_cams[:, 0], rel_cams[:, 2]))

    print(f"Cameras recovered: {N} | Native size: {W}x{H}")
    print(f"Camera radius min/mean/max: {radii.min():.3f} / {radii.mean():.3f} / {radii.max():.3f}")
    print(f"Loop closure dist (frame 0 vs {N-1}): {np.linalg.norm(cam_centers[0] - cam_centers[-1]):.4f}")
    print("Sample azimuths (deg):", np.round(azim[::max(1, N // 10)], 1))

    out_npz = os.path.join(args.work_dir, "outputs", args.subject, "vggt_cameras.npz")
    np.savez_compressed(
        out_npz,
        extrinsics=extri.astype(np.float32),
        intrinsics=intri_orig.astype(np.float32),
        intrinsics_518=intri.astype(np.float32),
        depths_518=depth.astype(np.float16),
        depth_conf_518=dconf.astype(np.float16),
        points_3d=pts_sub,
        colors_3d=cols_sub,
        H=H, W=W, pad_x=pad_x, pad_y=pad_y, scale_518=scale,
    )
    print(f"Saved: {out_npz} ({os.path.getsize(out_npz) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
