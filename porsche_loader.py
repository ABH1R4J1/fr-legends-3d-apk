"""Convert high-poly Porsche 911/930 OBJ into a silky-smooth cached NPZ asset using original vn normals."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


MAT_COLORS: Dict[str, Tuple[Tuple[float, float, float], bool, bool]] = {
    # mat_name_lower: ((r, g, b), is_paint, is_rim)
    "car":                    ((0.86, 0.14, 0.14), True,  False),
    "spoiler":                ((0.14, 0.15, 0.17), True,  False),
    "glass":                  ((0.16, 0.25, 0.36), False, False),
    "light":                  ((0.92, 0.94, 0.98), False, False),  # Front headlight lens/bulb
    "lights":                 ((0.96, 0.96, 0.99), False, False),  # Front headlight bulb
    "ligth_mirror":           ((0.86, 0.89, 0.93), False, False),
    "reflective":             ((0.96, 0.56, 0.12), False, False),  # Amber indicator
    "mirror":                 ((0.76, 0.80, 0.84), False, False),
    "metal":                  ((0.76, 0.78, 0.82), False, False),
    "exhaust":                ((0.55, 0.52, 0.50), False, False),
    "porsche-logo":           ((0.88, 0.72, 0.22), False, False),
    "plate":                  ((0.88, 0.88, 0.90), False, False),
    "plastic":                ((0.16, 0.17, 0.19), False, False),
    "930_plastics":           ((0.15, 0.16, 0.18), False, False),
    "porshe_plastic_back":    ((0.68, 0.10, 0.10), False, False),  # Rear tail lens red
    "porshe_plastic_back.001":((0.88, 0.42, 0.10), False, False),  # Rear indicator amber
    "black":                  ((0.10, 0.10, 0.12), False, False),
    "plastic_brown":          ((0.28, 0.20, 0.14), False, False),
    "material":               ((0.22, 0.23, 0.26), False, False),
    "tyre.001":               ((0.12, 0.12, 0.14), False, False),
    "tyre.002":               ((0.12, 0.12, 0.14), False, False),
    "rim":                    ((0.82, 0.84, 0.88), False, True),
    "metal_wheel":            ((0.78, 0.80, 0.84), False, True),
}


@dataclass
class PorscheAsset:
    body_verts: np.ndarray
    body_norms: np.ndarray
    body_colors: np.ndarray
    body_is_paint: np.ndarray
    wheel_verts: np.ndarray
    wheel_norms: np.ndarray
    wheel_colors: np.ndarray
    wheel_is_rim: np.ndarray
    wheel_positions: List[Tuple[float, float, float, bool, float]]
    y_ground_offset: float


def _cluster_with_octant_normals(
    pos: np.ndarray,
    tris: np.ndarray,
    tri_vert_norms: np.ndarray,
    cols: np.ndarray,
    flags: np.ndarray,
    voxel: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cluster by (quantized_pos, normal_octant) so outer & inner skins NEVER merge!"""
    # Expand per-face-corner vertices so each face-corner carries its exact OBJ vn normal
    v_flat = pos[tris.reshape(-1)]
    n_flat = tri_vert_norms.reshape(-1, 3)

    v0_o = pos[tris[:, 0]]
    v1_o = pos[tris[:, 1]]
    v2_o = pos[tris[:, 2]]
    orig_cross = np.cross(v1_o - v0_o, v2_o - v0_o)

    q = np.round(v_flat / voxel).astype(np.int64)
    q_off = q - q.min(axis=0)
    span = q_off.max(axis=0) + 1
    # 6-direction normal octant (0..7) prevents front-facing & back-facing shells from merging!
    octant = (
        ((n_flat[:, 0] >= 0).astype(np.int64) << 2)
        | ((n_flat[:, 1] >= 0).astype(np.int64) << 1)
        | (n_flat[:, 2] >= 0).astype(np.int64)
    )
    keys = (
        (q_off[:, 0] * (int(span[1]) * int(span[2]))
         + q_off[:, 1] * int(span[2])
         + q_off[:, 2]) * 8
        + octant
    )
    uniq_keys, inv = np.unique(keys, return_inverse=True)

    cluster_pos = np.zeros((len(uniq_keys), 3), dtype=np.float32)
    cluster_nrm = np.zeros((len(uniq_keys), 3), dtype=np.float32)
    counts = np.bincount(inv, minlength=len(uniq_keys)).astype(np.float32)[:, None]
    for axis in range(3):
        cluster_pos[:, axis] = np.bincount(inv, weights=v_flat[:, axis], minlength=len(uniq_keys))
        cluster_nrm[:, axis] = np.bincount(inv, weights=n_flat[:, axis], minlength=len(uniq_keys))
    cluster_pos /= np.maximum(1.0, counts)
    cn_len = np.linalg.norm(cluster_nrm, axis=1, keepdims=True)
    cluster_nrm = np.where(cn_len > 1e-6, cluster_nrm / np.maximum(1e-6, cn_len), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    c_tris = inv.reshape(-1, 3)
    valid = (c_tris[:, 0] != c_tris[:, 1]) & (c_tris[:, 1] != c_tris[:, 2]) & (c_tris[:, 0] != c_tris[:, 2])
    c_tris = c_tris[valid]
    orig_cross = orig_cross[valid]
    cols = cols[valid]
    flags = flags[valid]

    sorted_tris = np.sort(c_tris, axis=1)
    _, uniq_idx = np.unique(sorted_tris, axis=0, return_index=True)
    c_tris = c_tris[uniq_idx]
    orig_cross = orig_cross[uniq_idx]
    cols = cols[uniq_idx]
    flags = flags[uniq_idx]

    tv0 = cluster_pos[c_tris[:, 0]]
    tv1 = cluster_pos[c_tris[:, 1]]
    tv2 = cluster_pos[c_tris[:, 2]]
    new_cross = np.cross(tv1 - tv0, tv2 - tv0)
    lens = np.linalg.norm(new_cross, axis=1)
    non_deg = lens > 1e-6

    c_tris = c_tris[non_deg]
    tv0, tv1, tv2 = tv0[non_deg], tv1[non_deg], tv2[non_deg]
    new_cross = new_cross[non_deg]
    orig_cross = orig_cross[non_deg]
    cols = cols[non_deg]
    flags = flags[non_deg]

    dots = np.sum(new_cross * orig_cross, axis=1)
    flip = dots < 0.0
    if np.any(flip):
        c_tris[flip, 1], c_tris[flip, 2] = c_tris[flip, 2], c_tris[flip, 1]
        tmp = tv1[flip].copy()
        tv1[flip] = tv2[flip]
        tv2[flip] = tmp

    n_tris = len(tv0)
    out_v = np.empty((n_tris * 3, 3), dtype=np.float32)
    out_v[0::3] = tv0
    out_v[1::3] = tv1
    out_v[2::3] = tv2

    out_n = np.empty((n_tris * 3, 3), dtype=np.float32)
    out_n[0::3] = cluster_nrm[c_tris[:, 0]]
    out_n[1::3] = cluster_nrm[c_tris[:, 1]]
    out_n[2::3] = cluster_nrm[c_tris[:, 2]]

    out_c = np.repeat(cols, 3, axis=0).astype(np.float32)
    out_f = np.repeat(flags, 3, axis=0)
    return out_v, out_n, out_c, out_f


def load_porsche_asset(obj_path: str, cache_dir: str) -> PorscheAsset:
    """Load Porsche 911 from OBJ (or fast .npz cache) preserving original smooth normals."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "porsche_911_v4.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        wpos = [
            (float(r[0]), float(r[1]), float(r[2]), bool(r[3] > 0.5), float(r[4]))
            for r in z["wpos"]
        ]
        return PorscheAsset(
            body_verts=z["bv"],
            body_norms=z["bn"],
            body_colors=z["bc"],
            body_is_paint=z["bp"],
            wheel_verts=z["wv"],
            wheel_norms=z["wn"],
            wheel_colors=z["wc"],
            wheel_is_rim=z["wr"],
            wheel_positions=wpos,
            y_ground_offset=float(z["y_off"][0]),
        )

    raw_verts: List[Tuple[float, float, float]] = []
    raw_norms: List[Tuple[float, float, float]] = []

    b_tris: List[Tuple[int, int, int]] = []
    b_tnorms: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = []
    b_cols: List[Tuple[float, float, float]] = []
    b_paint: List[bool] = []

    w_fl_tris: List[Tuple[int, int, int]] = []
    w_fl_tnorms: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = []
    w_fl_cols: List[Tuple[float, float, float]] = []
    w_fl_rim: List[bool] = []

    skip_micro_objs = {"cylinder.031", "cylinder.033", "mycar-body.007", "plane.044", "plane.042", "cylinder.025"}
    cur_obj = "default"
    cur_mat = "car"
    scale = 0.78

    with open(obj_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                raw_verts.append((float(p[1]) * scale, float(p[2]) * scale, float(p[3]) * scale))
            elif line.startswith("vn "):
                p = line.split()
                raw_norms.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("o ") or line.startswith("g "):
                cur_obj = line[2:].strip().lower()
            elif line.startswith("usemtl "):
                cur_mat = line[7:].strip().lower()
            elif line.startswith("f "):
                if cur_obj in skip_micro_objs or cur_mat == "plastic_brown":
                    continue
                toks = line.split()[1:]
                if len(toks) < 3:
                    continue
                vis = []
                vns = []
                for t in toks:
                    parts = t.split("/")
                    vis.append(int(parts[0]) - 1)
                    if len(parts) >= 3 and parts[2]:
                        vns.append(raw_norms[int(parts[2]) - 1])
                    else:
                        vns.append((0.0, 1.0, 0.0))

                col, is_paint, is_rim = MAT_COLORS.get(cur_mat, ((0.22, 0.23, 0.26), False, False))
                is_wheel_obj = cur_obj.startswith("wheel") or cur_obj.startswith("tyre") or cur_obj.startswith("rim")
                if is_wheel_obj:
                    if cur_obj in ("tyre.002", "wheel.002", "rim.002"):
                        for k in range(1, len(vis) - 1):
                            w_fl_tris.append((vis[0], vis[k], vis[k + 1]))
                            w_fl_tnorms.append((vns[0], vns[k], vns[k + 1]))
                            w_fl_cols.append(col)
                            w_fl_rim.append(is_rim)
                else:
                    for k in range(1, len(vis) - 1):
                        b_tris.append((vis[0], vis[k], vis[k + 1]))
                        b_tnorms.append((vns[0], vns[k], vns[k + 1]))
                        b_cols.append(col)
                        b_paint.append(is_paint)

    pos_arr = np.array(raw_verts, dtype=np.float32)

    bv, bn, bc, bp = _cluster_with_octant_normals(
        pos_arr,
        np.array(b_tris, dtype=np.int32),
        np.array(b_tnorms, dtype=np.float32),
        np.array(b_cols, dtype=np.float32),
        np.array(b_paint, dtype=bool),
        voxel=0.032,
    )

    w_tris_arr = np.array(w_fl_tris, dtype=np.int32)
    w_verts_used = np.unique(w_tris_arr)
    w_center = (pos_arr[w_verts_used].min(axis=0) + pos_arr[w_verts_used].max(axis=0)) * 0.5
    pos_wheel = pos_arr - w_center

    wv, wn, wc, wr = _cluster_with_octant_normals(
        pos_wheel,
        w_tris_arr,
        np.array(w_fl_tnorms, dtype=np.float32),
        np.array(w_fl_cols, dtype=np.float32),
        np.array(w_fl_rim, dtype=bool),
        voxel=0.032,
    )

    wy = float(w_center[1])
    wheel_positions = [
        (0.86, wy, 1.21, True, 0.0),
        (-0.87, wy, 1.21, True, 180.0),
        (0.86, wy, -1.28, False, 0.0),
        (-0.87, wy, -1.28, False, 180.0),
    ]
    y_ground_offset = -0.38

    wpos_arr = np.array(
        [[x, y, z, 1.0 if is_f else 0.0, yaw] for (x, y, z, is_f, yaw) in wheel_positions],
        dtype=np.float32,
    )
    np.savez_compressed(
        cache_path,
        bv=bv, bn=bn, bc=bc, bp=bp,
        wv=wv, wn=wn, wc=wc, wr=wr,
        wpos=wpos_arr,
        y_off=np.array([y_ground_offset], dtype=np.float32),
    )

    return PorscheAsset(
        body_verts=bv, body_norms=bn, body_colors=bc, body_is_paint=bp,
        wheel_verts=wv, wheel_norms=wn, wheel_colors=wc, wheel_is_rim=wr,
        wheel_positions=wheel_positions,
        y_ground_offset=y_ground_offset,
    )
