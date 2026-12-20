#!/usr/bin/env python3
"""Step 03: GLR 729-landmark detection + GMR init + Multi-View Joint GNM v4 Head Fitting."""
import argparse
import glob
import os
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def rot6d_to_mat(r6):
    a1 = F.normalize(r6[:3], dim=0)
    a2 = r6[3:] - (a1 * r6[3:]).sum() * a1
    a2 = F.normalize(a2, dim=0)
    a3 = torch.linalg.cross(a1, a2)
    return torch.stack([a1, a2, a3], dim=1)


def project_pts(pts_w, E, K):
    R = E[:, :, :3]
    t = E[:, :, 3:4]
    pts_c = torch.einsum("vij,pj->vpi", R, pts_w) + t.transpose(1, 2)
    z = pts_c[:, :, 2:3].clamp(min=1e-3)
    uv_h = torch.einsum("vij,vpj->vpi", K, pts_c / z)
    return uv_h[:, :, :2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/content/work")
    parser.add_argument("--subject", default="portrait_neutral")
    parser.add_argument("--neutral_img", default=None)
    parser.add_argument("--closed_img", default=None)
    parser.add_argument("--smile_img", default=None)
    args = parser.parse_args()

    t0 = time.time()
    sys.path.insert(0, os.path.join(args.work_dir, "HumanOrbit", "DiffSynth-Studio"))
    from image_utils import compute_initial_mask, preprocess_image
    from rembg import new_session
    from gnm.prediction import gnm_loader
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr, landmarks
    from gnm.prediction.predictors.core import camera as pred_camera
    from gnm.prediction.predictors.detectors import iterative_detector
    from gnm.shape import gnm_numpy, gnm_pytorch

    subj_dir = os.path.join(args.work_dir, "outputs", args.subject)
    neutral_src = args.neutral_img or os.path.join(args.work_dir, "input", f"{args.subject}.jpg")
    closed_src = args.closed_img or os.path.join(args.work_dir, "expr_refs", "portrait_eyes_closed.jpg")
    smile_src = args.smile_img or os.path.join(args.work_dir, "expr_refs", "portrait_smile_open.jpg")

    print("=== [03a] LOAD GNM v4 HEAD, GLR (vit_large) & GMR (vit_large) ===")
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD,
    )
    landmark_model = landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset.VIT_LARGE,
    )
    gmr_model = gmr.GMRModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset.VIT_LARGE,
        signature="inference_with_camera_to_image",
    )
    lm_idx = np.asarray(landmark_model.decoder.metadata.landmark_indices, dtype=np.int64)

    orbit_paths = sorted(glob.glob(os.path.join(subj_dir, "orbit", "images_segmented", "*.jpg")))
    if not orbit_paths:
        orbit_paths = sorted(glob.glob(os.path.join(subj_dir, "orbit", "images_segmented", "*.png")))
    N = len(orbit_paths)
    frame0_seg = cv2.imread(orbit_paths[0])
    H, W = frame0_seg.shape[:2]

    # Pixel-align neutral, eyes_closed, smile_open identically to Frame 0
    orig_neutral = cv2.imread(neutral_src)
    session = new_session("birefnet-general")
    neutral_mask = compute_initial_mask(orig_neutral, session)
    del session

    expr_out_dir = os.path.join(subj_dir, "expr_aligned")
    os.makedirs(expr_out_dir, exist_ok=True)
    aligned_paths = {}
    for ename, src in [("neutral", neutral_src), ("eyes_closed", closed_src), ("smile_open", smile_src)]:
        if not src or not os.path.exists(src):
            print(f"  [Info] Optional expression ref `{ename}` not found at {src}; skipping.")
            continue
        im_bgr = cv2.imread(src)
        prep_im, prep_mk = preprocess_image(im_bgr, neutral_mask, vertical_align="bottom", bottom_margin=0)
        prep_mk = np.asarray(prep_mk)
        if prep_mk.ndim == 3:
            prep_mk = prep_mk[..., 0]
        if prep_mk.max() <= 1:
            prep_mk = (prep_mk > 0).astype(np.uint8) * 255
        if prep_im.shape[:2] != (H, W):
            prep_im = cv2.resize(prep_im, (W, H), interpolation=cv2.INTER_LINEAR)
            prep_mk = cv2.resize(prep_mk, (W, H), interpolation=cv2.INTER_NEAREST)
        m = (prep_mk > 127)[..., None].astype(np.uint8)
        comp = prep_im * m + (1 - m) * 255
        p_im = os.path.join(expr_out_dir, f"{ename}.jpg")
        cv2.imwrite(p_im, comp)
        cv2.imwrite(os.path.join(expr_out_dir, f"{ename}_mask.png"), prep_mk)
        aligned_paths[ename] = p_im

    # Load VGGT intrinsics for camera-aware GMR initialization
    vggt_K = np.load(os.path.join(subj_dir, "vggt_cameras.npz"))["intrinsics"]

    # Run GLR (729 landmarks) + GMR across frontal & ±60° side views + expression refs
    detector = iterative_detector.IterativeDetector(model=landmark_model)

    def detect_frame(rgb_img):
        boxes = detector.predict_from_image(rgb_img)
        if not boxes:
            raise RuntimeError("No face box detected")
        box = max(boxes, key=lambda b: b.confidence)
        roi = landmark_model.roi_from_box(box)
        lm_out = landmark_model.predict_from_rois([rgb_img], [roi], refinement_steps=2)
        pts = np.asarray(lm_out.image_coordinates[0], dtype=np.float32).reshape(-1, 2)
        sig = np.asarray(
            lm_out.image_sigmas[0] if lm_out.image_sigmas is not None else np.ones(len(pts), dtype=np.float32),
            dtype=np.float32,
        ).reshape(-1, 1)
        return box, pts, sig

    def predict_gmr(rgb_img, pts, K_3x3):
        in_frame = (
            np.all(np.isfinite(pts), axis=-1)
            & (pts[:, 0] >= 0) & (pts[:, 0] < rgb_img.shape[1])
            & (pts[:, 1] >= 0) & (pts[:, 1] < rgb_img.shape[0])
        )
        gmr_roi = gmr_model.roi_from_points(pts, weights=np.ones(len(pts), dtype=np.float32), mask=in_frame)
        kwargs = {}
        if "camera_to_image" in gmr_model.required_arguments:
            kwargs["camera_to_image"] = pred_camera.PinholeIntrinsics(
                camera_to_image=K_3x3[None].astype(np.float32)
            ).crop([gmr_roi])
        return gmr_model.predict_from_rois([rgb_img], [gmr_roi], **kwargs)

    all_lms, all_sigs, all_gmr = {}, {}, {}

    # Detect across frontal & ±90° side views (all frames when multi-view photo set N<=36)
    if N <= 36:
        face_idxs = list(range(N))
    else:
        max_side = min(7, N // 5)
        face_idxs = list(range(0, max_side + 1)) + list(range(N - max_side, N))
    for idx in face_idxs:
        rgb = cv2.cvtColor(cv2.imread(orbit_paths[idx]), cv2.COLOR_BGR2RGB)
        try:
            _bx, pts, sig = detect_frame(rgb)
            all_lms[f"orbit_{idx:03d}"] = pts
            all_sigs[f"orbit_{idx:03d}"] = sig
            if idx in (0, 1, N - 1):
                g = predict_gmr(rgb, pts, vggt_K[idx])
                all_gmr[f"orbit_{idx:03d}_id"] = np.asarray(g.identity[0], dtype=np.float32)
                all_gmr[f"orbit_{idx:03d}_expr"] = np.asarray(g.expression[0], dtype=np.float32)
                all_gmr[f"orbit_{idx:03d}_rot"] = np.asarray(g.rotations[0], dtype=np.float32)
                all_gmr[f"orbit_{idx:03d}_trans"] = np.asarray(g.translation[0], dtype=np.float32)
            print(f"  orbit_{idx:03d}: median sigma={float(np.median(sig)):.2f} px")
        except Exception as e:
            print(f"  orbit_{idx:03d}: skipped ({e})")

    for ename, p_im in aligned_paths.items():
        rgb = cv2.cvtColor(cv2.imread(p_im), cv2.COLOR_BGR2RGB)
        _bx, pts, sig = detect_frame(rgb)
        g = predict_gmr(rgb, pts, vggt_K[0])
        all_lms[f"expr_{ename}"] = pts
        all_sigs[f"expr_{ename}"] = sig
        all_gmr[f"expr_{ename}_id"] = np.asarray(g.identity[0], dtype=np.float32)
        all_gmr[f"expr_{ename}_expr"] = np.asarray(g.expression[0], dtype=np.float32)
        all_gmr[f"expr_{ename}_rot"] = np.asarray(g.rotations[0], dtype=np.float32)
        all_gmr[f"expr_{ename}_trans"] = np.asarray(g.translation[0], dtype=np.float32)
        print(f"  expr_{ename}: median sigma={float(np.median(sig)):.2f} px")

    det_path = os.path.join(subj_dir, "gnm_detections.npz")
    save_dict = {"landmark_indices": lm_idx}
    for k, v in all_lms.items(): save_dict[f"lm_{k}"] = v
    for k, v in all_sigs.items(): save_dict[f"sig_{k}"] = v
    for k, v in all_gmr.items(): save_dict[f"gmr_{k}"] = v
    np.savez_compressed(det_path, **save_dict)
    print(f"Saved {det_path} ({time.time() - t0:.1f}s)")

    # === [03b] MULTI-VIEW PYTORCH JOINT GNM v4 FITTING ===
    print("=== [03b] MULTI-VIEW PYTORCH JOINT GNM v4 FITTING ===")
    device = "cuda"
    cam_data = np.load(os.path.join(subj_dir, "vggt_cameras.npz"))
    gnm_pt = gnm_pytorch.GNM.from_gnm(gnm_np).to(device)
    lm_idx_t = torch.from_numpy(lm_idx).long().to(device)

    def eval_gnm(identity, expression, rotations, translation):
        with torch.device(device):
            return gnm_pt(identity=identity, expression=expression, rotations=rotations, translation=translation)[0]

    extri_all = torch.from_numpy(cam_data["extrinsics"]).float().to(device)
    intri_all = torch.from_numpy(cam_data["intrinsics"]).float().to(device)
    pts_vggt = torch.from_numpy(cam_data["points_3d"]).float().to(device)
    pts_vggt_sub = pts_vggt[torch.randperm(len(pts_vggt), device=device)[:20000]]

    obs_extri, obs_intri, obs_lm, obs_w, obs_names = [], [], [], [], []
    for k in sorted(all_lms.keys()):
        if not k.startswith("orbit_"):
            continue
        idx = int(k.split("_")[1])
        obs_extri.append(extri_all[idx])
        obs_intri.append(intri_all[idx])
        obs_lm.append(torch.from_numpy(all_lms[k]).float().to(device))
        obs_w.append(torch.from_numpy(1.0 / (all_sigs[k].reshape(-1) ** 2 + 0.5)).float().to(device))
        obs_names.append(k)
    if "expr_neutral" in all_lms:
        obs_extri.append(extri_all[0])
        obs_intri.append(intri_all[0])
        obs_lm.append(torch.from_numpy(all_lms["expr_neutral"]).float().to(device))
        obs_w.append(torch.from_numpy(2.0 / (all_sigs["expr_neutral"].reshape(-1) ** 2 + 0.5)).float().to(device))
        obs_names.append("expr_neutral")

    obs_extri = torch.stack(obs_extri)
    obs_intri = torch.stack(obs_intri)
    obs_lm = torch.stack(obs_lm)
    obs_w = torch.stack(obs_w)

    id_cands = [all_gmr[k] for k in all_gmr if k.endswith("_id") and ("orbit_" in k or "neutral" in k)]
    id_init = np.mean(id_cands, axis=0).reshape(1, -1)
    ex_init = all_gmr.get("expr_neutral_expr", all_gmr["orbit_000_expr"]).reshape(1, -1) * 0.5

    identity = torch.nn.Parameter(torch.from_numpy(id_init).float().to(device))
    expr_neutral = torch.nn.Parameter(torch.from_numpy(ex_init).float().to(device))
    rot_neutral = torch.nn.Parameter(torch.zeros(1, gnm_np.num_joints, 3, device=device))
    z_tr = torch.zeros(1, 3, device=device)

    with torch.no_grad():
        v0 = eval_gnm(identity, expr_neutral, rot_neutral, z_tr)
        init_scale = ((pts_vggt_sub.max(0).values - pts_vggt_sub.min(0).values).norm().item() * 0.72) / max(
            (v0.max(0).values - v0.min(0).values).norm().item(), 1e-4
        )
        vggt_center = pts_vggt_sub.mean(0)
        v_lm0 = v0[lm_idx_t]
        v_mean = v0.mean(0)

    # 4-orientation global search to guarantee zero 180° flips
    cand_rots = [
        torch.tensor([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]], device=device),
        torch.tensor([[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]], device=device),
        torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], device=device),
        torch.tensor([[-1., 0., 0.], [0., 1., 0.], [0., 0., -1.]], device=device),
    ]
    best_loss, best_r6, best_ls, best_tw = 1e18, None, None, None
    for R_cand in cand_rots:
        r6_c = torch.nn.Parameter(torch.cat([R_cand[:, 0], R_cand[:, 1]]).clone())
        ls_c = torch.nn.Parameter(torch.tensor(np.log(init_scale), dtype=torch.float32, device=device))
        tw_c = torch.nn.Parameter((vggt_center - init_scale * (R_cand @ v_mean)).clone())
        opt_c = torch.optim.Adam([r6_c, ls_c, tw_c], lr=0.05)
        for _ in range(250):
            opt_c.zero_grad()
            Rw = rot6d_to_mat(r6_c)
            pts_w = torch.exp(ls_c) * (v_lm0 @ Rw.T) + tw_c
            diff = (project_pts(pts_w, obs_extri, obs_intri) - obs_lm).norm(dim=-1)
            loss = (obs_w * F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=5.0, reduction="none")).mean()
            loss.backward()
            opt_c.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_r6, best_ls, best_tw = r6_c.detach().clone(), ls_c.detach().clone(), tw_c.detach().clone()

    rot6d_w = torch.nn.Parameter(best_r6)
    log_scale_w = torch.nn.Parameter(best_ls)
    t_w = torch.nn.Parameter(best_tw)
    opt = torch.optim.Adam([
        {"params": [rot6d_w, log_scale_w, t_w], "lr": 1e-2},
        {"params": [identity], "lr": 2e-2},
        {"params": [expr_neutral], "lr": 1e-2},
        {"params": [rot_neutral], "lr": 5e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=700, eta_min=5e-4)

    for step in range(700):
        opt.zero_grad()
        v_gnm = eval_gnm(identity, expr_neutral, rot_neutral, z_tr)
        Rw = rot6d_to_mat(rot6d_w)
        sw = torch.exp(log_scale_w)
        v_world = sw * (v_gnm @ Rw.T) + t_w
        pts_lm_w = v_world[lm_idx_t]
        err_px = (project_pts(pts_lm_w, obs_extri, obs_intri) - obs_lm).norm(dim=-1)
        loss_lm = (obs_w * F.smooth_l1_loss(err_px, torch.zeros_like(err_px), beta=3.0, reduction="none")).mean()
        dists = torch.cdist(pts_lm_w, pts_vggt_sub).min(dim=1).values
        loss_3d = F.smooth_l1_loss(dists, torch.zeros_like(dists), beta=0.015) * 40.0
        loss_reg = 0.002 * (identity ** 2).mean() + 0.015 * (expr_neutral ** 2).mean() + 0.05 * (rot_neutral ** 2).mean()
        (loss_lm + loss_3d + loss_reg).backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        v_gnm_n = eval_gnm(identity, expr_neutral, rot_neutral, z_tr)
        Rw_final = rot6d_to_mat(rot6d_w)
        sw_final = torch.exp(log_scale_w)
        v_world_n = sw_final * (v_gnm_n @ Rw_final.T) + t_w
        err_final = (project_pts(v_world_n[lm_idx_t], obs_extri, obs_intri) - obs_lm).norm(dim=-1)
        print(f"Multi-view fit complete: mean={err_final.mean().item():.2f} px, median={err_final.median().item():.2f} px")

    # Fit eyes_closed & smile_open with frozen identity
    fitted_exprs, fitted_rots = {}, {}
    for ename in ["eyes_closed", "smile_open"]:
        if f"expr_{ename}" not in all_lms:
            fitted_exprs[ename] = expr_neutral.detach().cpu().numpy()
            fitted_rots[ename] = rot_neutral.detach().cpu().numpy()
            continue
        lm_e = torch.from_numpy(all_lms[f"expr_{ename}"]).float().to(device)
        sg_e = torch.from_numpy(all_sigs[f"expr_{ename}"].reshape(-1)).float().to(device)
        w_e = 1.0 / (sg_e ** 2 + 0.5)
        ex_p = torch.nn.Parameter(torch.from_numpy(all_gmr[f"expr_{ename}_expr"].reshape(1, -1)).float().to(device))
        rt_p = torch.nn.Parameter(rot_neutral.detach().clone())
        opt_e = torch.optim.Adam([{"params": [ex_p], "lr": 2e-2}, {"params": [rt_p], "lr": 5e-3}])
        for _ in range(450):
            opt_e.zero_grad()
            v_e = eval_gnm(identity.detach(), ex_p, rt_p, z_tr)
            vw_e = sw_final.detach() * (v_e @ Rw_final.detach().T) + t_w.detach()
            epx = (project_pts(vw_e[lm_idx_t], extri_all[0:1], intri_all[0:1])[0] - lm_e).norm(dim=-1)
            loss_e = (w_e * F.smooth_l1_loss(epx, torch.zeros_like(epx), beta=2.5, reduction="none")).mean()
            loss_e = loss_e + 0.004 * (ex_p ** 2).mean() + 0.2 * ((rt_p - rot_neutral.detach()) ** 2).mean()
            loss_e.backward()
            opt_e.step()
        print(f"  Expr `{ename}`: mean={epx.mean().item():.2f} px, median={epx.median().item():.2f} px")
        fitted_exprs[ename] = ex_p.detach().cpu().numpy()
        fitted_rots[ename] = rt_p.detach().cpu().numpy()

    out_fit = os.path.join(subj_dir, "gnm_fitted.npz")
    np.savez_compressed(
        out_fit,
        identity=identity.detach().cpu().numpy(),
        expr_neutral=expr_neutral.detach().cpu().numpy(),
        rot_neutral=rot_neutral.detach().cpu().numpy(),
        expr_eyes_closed=fitted_exprs["eyes_closed"],
        rot_eyes_closed=fitted_rots["eyes_closed"],
        expr_smile_open=fitted_exprs["smile_open"],
        rot_smile_open=fitted_rots["smile_open"],
        world_scale=np.array(sw_final.item(), dtype=np.float32),
        world_R=Rw_final.detach().cpu().numpy().astype(np.float32),
        world_t=t_w.detach().cpu().numpy().astype(np.float32),
        verts_gnm_neutral=v_gnm_n.detach().cpu().numpy().astype(np.float32),
        verts_world_neutral=v_world_n.detach().cpu().numpy().astype(np.float32),
        landmark_indices=lm_idx,
    )
    print(f"Saved: {out_fit}")


if __name__ == "__main__":
    main()
