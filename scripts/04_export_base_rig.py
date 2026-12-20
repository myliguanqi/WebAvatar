#!/usr/bin/env python3
"""Step 04: Export GNM v4 Base Rig + 4-Joint LBS Weights + 16 Full-Amplitude OpenXR Blendshapes."""
import argparse
import json
import os
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/content/work")
    parser.add_argument("--subject", default="portrait_neutral")
    parser.add_argument("--avatar_name", default="Clara")
    args = parser.parse_args()

    from gnm.prediction import gnm_loader
    from gnm.shape import gnm_numpy, gnm_udim
    from gnm.shape.conversion.openxr import openxr_conversion

    subj_dir = os.path.join(args.work_dir, "outputs", args.subject)
    fit = np.load(os.path.join(subj_dir, "gnm_fitted.npz"))

    print("=== [04] EXPORT GNM v4 BASE RIG + OPENXR BLENDSHAPES ===")
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD,
    )
    data_dict = gnm_np.to_numpy_data_dict()
    faces = gnm_np.triangles.astype(np.uint16)
    tri_tiles = gnm_udim.assign_tiles(gnm_np, gnm_np.triangles)

    id_vec = fit["identity"].astype(np.float32)
    ex_n = fit["expr_neutral"].astype(np.float32)
    rt_n = fit["rot_neutral"].astype(np.float32)
    z_tr = np.zeros((1, 3), dtype=np.float32)

    verts_neutral = np.asarray(gnm_np(identity=id_vec, expression=ex_n, rotations=rt_n, translation=z_tr)[0], dtype=np.float32)
    v_closed = np.asarray(gnm_np(identity=id_vec, expression=fit["expr_eyes_closed"], rotations=fit["rot_eyes_closed"], translation=z_tr)[0], dtype=np.float32)
    v_smile = np.asarray(gnm_np(identity=id_vec, expression=fit["expr_smile_open"], rotations=fit["rot_smile_open"], translation=z_tr)[0], dtype=np.float32)

    eye_l_tris = (tri_tiles == int(gnm_udim.UdimTile.LEFT_EYE_INTERIOR)) | (tri_tiles == int(gnm_udim.UdimTile.LEFT_EYE_EXTERIOR))
    eye_r_tris = (tri_tiles == int(gnm_udim.UdimTile.RIGHT_EYE_INTERIOR)) | (tri_tiles == int(gnm_udim.UdimTile.RIGHT_EYE_EXTERIOR))
    l_eye_verts = np.unique(faces[eye_l_tris])
    r_eye_verts = np.unique(faces[eye_r_tris])
    l_eye_center = verts_neutral[l_eye_verts].mean(axis=0)
    r_eye_center = verts_neutral[r_eye_verts].mean(axis=0)
    l_eye_radius = float(np.linalg.norm(verts_neutral[l_eye_verts] - l_eye_center, axis=-1).mean())
    r_eye_radius = float(np.linalg.norm(verts_neutral[r_eye_verts] - r_eye_center, axis=-1).mean())

    head_center = np.array([
        float((l_eye_center[0] + r_eye_center[0]) * 0.5),
        float((verts_neutral[:, 1].min() + verts_neutral[:, 1].max()) * 0.52),
        float((verts_neutral[:, 2].min() + verts_neutral[:, 2].max()) * 0.5),
    ], dtype=np.float32)
    V_c = (verts_neutral - head_center).astype(np.float32)

    j_pos = np.asarray(gnm_np.joint_positions_bind_pose(identity=id_vec)[0], dtype=np.float32)
    lbs_w = None
    for k in ["skinning_weights", "weights", "lbs_weights", "joint_weights"]:
        if k in data_dict:
            lbs_w = np.asarray(data_dict[k], dtype=np.float32)
            break
    if lbs_w is None:
        lbs_w = np.asarray(gnm_np.skinning_weights, dtype=np.float32)
    if lbs_w.shape == (4, len(V_c)):
        lbs_w = lbs_w.T.copy()
    joint_parent_indices = [int(x) for x in (data_dict["joint_parent_indices"] if "joint_parent_indices" in data_dict else gnm_np.joint_parent_indices)]
    joint_names = [str(x) for x in (data_dict["joint_names"] if "joint_names" in data_dict else gnm_np.joint_names)]

    # Generate 14 anatomical OpenXR blendshapes via native `openxr_to_pca` + 2 real fitted deltas
    oxr = openxr_conversion.OpenXRConversion.from_remote(version=gnm_numpy.GNMMajorVersion.V4)
    oxr_keys = list(oxr.output_expression_names)
    oxr_n = np.asarray(oxr.pca_to_openxr(ex_n), dtype=np.float32).reshape(1, -1)
    pca_base = np.asarray(oxr.openxr_to_pca(oxr_n), dtype=np.float32).reshape(1, -1)

    name_to_idx = {k.lower(): i for i, k in enumerate(oxr_keys)}
    def find_oxr(*patterns):
        return sorted({i for pat in patterns for k, i in name_to_idx.items() if pat in k})

    studio_specs = [
        ("smile",        ["lip_corner_puller"]),
        ("jaw_open",     ["jaw_drop"]),
        ("pucker",       ["lip_pucker"]),
        ("mouth_round",  ["lip_funneler"]),
        ("frown",        ["lip_corner_depressor"]),
        ("brow_lift",    ["inner_brow_raiser", "outer_brow_raiser"]),
        ("brow_knit",    ["brow_lowerer"]),
        ("squint",       ["lid_tightener", "cheek_raiser"]),
        ("nose_wrinkle", ["nose_wrinkler"]),
        ("grin",         ["lip_stretcher", "upper_lip_raiser"]),
        ("cheek_puff",   ["cheek_puff"]),
        ("lip_tight",    ["lip_pressor", "lip_tightener"]),
        ("jaw_left",     ["jaw_sideways_left"]),
        ("jaw_right",    ["jaw_sideways_right"]),
    ]
    openxr_deltas = {}
    for sname, pats in studio_specs:
        idxs = find_oxr(*pats)
        target = oxr_n.copy()
        target[0, idxs] = 1.0
        if sname == "jaw_open":
            for k_rm in find_oxr("lips_toward", "lip_pressor", "lip_tightener"):
                target[0, k_rm] = 0.0
        d_ex = np.asarray(oxr.openxr_to_pca(target), dtype=np.float32).reshape(1, -1) - pca_base
        v_s = np.asarray(gnm_np(identity=id_vec, expression=ex_n + d_ex, rotations=rt_n, translation=z_tr)[0], dtype=np.float32)
        dv = (v_s - verts_neutral).astype(np.float32)
        print(f"  Blendshape `{sname:12s}`: max_disp={np.linalg.norm(dv, axis=-1).max() * 1000:.1f} mm")
        openxr_deltas[sname] = dv

    openxr_deltas["blink"] = (v_closed - verts_neutral).astype(np.float32)
    openxr_deltas["smile_open"] = (v_smile - verts_neutral).astype(np.float32)

    blendshape_names = sorted(openxr_deltas.keys())
    bs_scales, bs_int16 = [], []
    for k in blendshape_names:
        dv = openxr_deltas[k]
        mx = float(max(np.abs(dv).max(), 1e-6))
        bs_scales.append(mx)
        bs_int16.append(np.round((dv / mx) * 32767.0).clip(-32767, 32767).astype(np.int16))
    bs_int16_arr = np.stack(bs_int16, axis=0)

    # Locate 13 anatomical on-face interactive handles
    skin_verts = np.unique(faces[tri_tiles == int(gnm_udim.UdimTile.SKIN)])
    lm_idx = fit["landmark_indices"].astype(np.int64)
    lm_c = V_c[lm_idx]
    le_c = l_eye_center - head_center
    re_c = r_eye_center - head_center
    eye_y, eye_z = float(0.5 * (le_c[1] + re_c[1])), float(0.5 * (le_c[2] + re_c[2]))
    eye_dx = float(abs(le_c[0] - re_c[0]) * 0.5)
    nose_tip = V_c[int(lm_idx[np.argmax(lm_c[:, 2])])]
    blink_d = np.linalg.norm(openxr_deltas["blink"], axis=-1)

    def nearest_skin(xyz):
        return int(skin_verts[np.argmin(np.linalg.norm(V_c[skin_verts] - np.array(xyz, dtype=np.float32), axis=-1))])

    handles = [
        {"id": "head_turn", "label": "Head Turn / Nod", "vert": nearest_skin([0.0, eye_y - 0.005, nose_tip[2] + 0.01]), "kind": "head_pose"},
        {"id": "head_tilt", "label": "Head Tilt",       "vert": nearest_skin([0.0, eye_y + 0.055, nose_tip[2] - 0.005]), "kind": "head_tilt"},
        {"id": "brow_l",    "label": "Brow Lift (L)",   "vert": nearest_skin([+eye_dx, eye_y + 0.022, eye_z + 0.012]), "control": "brow_lift", "side": "L", "axis": "y"},
        {"id": "brow_r",    "label": "Brow Lift (R)",   "vert": nearest_skin([-eye_dx, eye_y + 0.022, eye_z + 0.012]), "control": "brow_lift", "side": "R", "axis": "y"},
        {"id": "brow_knit", "label": "Brow Knit",       "vert": nearest_skin([0.0, eye_y + 0.020, eye_z + 0.016]), "control": "brow_knit", "side": "Both", "axis": "-y"},
        {"id": "lid_l",     "label": "Blink / Squint (L)", "vert": int(skin_verts[np.argmax(blink_d[skin_verts] * (V_c[skin_verts, 0] > 0))]) if blink_d.max() > 1e-4 else nearest_skin([+eye_dx, eye_y + 0.005, eye_z + 0.012]), "control": "blink", "side": "L", "axis": "-y"},
        {"id": "lid_r",     "label": "Blink / Squint (R)", "vert": int(skin_verts[np.argmax(blink_d[skin_verts] * (V_c[skin_verts, 0] < 0))]) if blink_d.max() > 1e-4 else nearest_skin([-eye_dx, eye_y + 0.005, eye_z + 0.012]), "control": "blink", "side": "R", "axis": "-y"},
        {"id": "cheek_l",   "label": "Squint / Nose (L)", "vert": nearest_skin([+eye_dx * 0.65, eye_y - 0.022, nose_tip[2] - 0.010]), "control": "nose_wrinkle", "side": "L", "axis": "y"},
        {"id": "cheek_r",   "label": "Squint / Nose (R)", "vert": nearest_skin([-eye_dx * 0.65, eye_y - 0.022, nose_tip[2] - 0.010]), "control": "nose_wrinkle", "side": "R", "axis": "y"},
        {"id": "mouth_l",   "label": "Smile (L)",       "vert": nearest_skin([+0.028, nose_tip[1] - 0.032, nose_tip[2] - 0.015]), "control": "smile", "side": "L", "axis": "xy"},
        {"id": "mouth_r",   "label": "Smile (R)",       "vert": nearest_skin([-0.028, nose_tip[1] - 0.032, nose_tip[2] - 0.015]), "control": "smile", "side": "R", "axis": "-xy"},
        {"id": "lip_top",   "label": "Pucker",          "vert": nearest_skin([0.0, nose_tip[1] - 0.024, nose_tip[2] - 0.005]), "control": "pucker", "side": "Both", "axis": "x"},
        {"id": "chin",      "label": "Jaw Open",        "vert": nearest_skin([0.0, nose_tip[1] - 0.056, nose_tip[2] - 0.012]), "control": "jaw_open", "side": "Both", "axis": "-y"},
    ]

    udim_map = {1001: 0, 1002: 1, 1003: 2, 1004: 3, 1005: 4, 1006: 5, 1007: 6}
    tri_udim_u8 = np.array([udim_map.get(int(t), 0) for t in tri_tiles], dtype=np.uint8)
    tri_region_u8 = np.zeros(len(faces), dtype=np.uint8)

    chunks = [
        ("baseVerts", V_c),
        ("triangles", faces),
        ("triUdim", tri_udim_u8),
        ("triRegion", tri_region_u8),
        ("lbsWeights", lbs_w),
        ("bsDeltasI16", bs_int16_arr),
    ]
    bin_path = os.path.join(args.work_dir, "avatar_bundle.bin")
    layout, offset = {}, 0
    with open(bin_path, "wb") as f:
        for cname, arr in chunks:
            arr = np.ascontiguousarray(arr)
            pad = (4 - (offset % 4)) % 4
            if pad:
                f.write(b"\x00" * pad)
                offset += pad
            raw = arr.tobytes()
            f.write(raw)
            layout[cname] = {"offset": offset, "byteLength": len(raw), "dtype": str(arr.dtype), "shape": list(arr.shape)}
            offset += len(raw)

    meta = {
        "name": args.avatar_name,
        "model": "GNM v4 · Base Rig",
        "numVertices": int(len(V_c)),
        "numTriangles": int(len(faces)),
        "numGaussians": 0,
        "headCenter": head_center.tolist(),
        "jointPositions": (j_pos - head_center).tolist(),
        "jointParentIndices": joint_parent_indices,
        "jointNames": joint_names,
        "leftEyeCenter": (l_eye_center - head_center).tolist(),
        "rightEyeCenter": (r_eye_center - head_center).tolist(),
        "leftEyeRadius": l_eye_radius,
        "rightEyeRadius": r_eye_radius,
        "blendshapeNames": blendshape_names,
        "blendshapeScales": bs_scales,
        "handles": handles,
        "layout": layout,
    }
    meta_path = os.path.join(args.work_dir, "avatar_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved base rig: {bin_path} ({os.path.getsize(bin_path)/1e6:.2f} MB) + {meta_path}")


if __name__ == "__main__":
    main()
