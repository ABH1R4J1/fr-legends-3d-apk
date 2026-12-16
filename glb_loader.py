"""Pure-Python + NumPy GLB loader preserving exact original smooth geometry & normals."""

from __future__ import annotations

import io
import json
import math
import os
import struct
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pygame

COMPONENT_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}

# Only skip hidden interior / underbody parts so exterior bodywork & trim stay 100% intact
SKIP_MATERIALS = {
    "carpet", "headliner_dark", "headliner", "seat", "seat_insert",
    "screens", "screen_edge", "speaker", "belt", "belt_red", "pedal",
    "spring", "damper", "bolt", "chassis", "under", "gap",
}


@dataclass
class DecimatedMesh:
    verts: np.ndarray      # (N, 3) float32 triangle soup
    norms: np.ndarray      # (N, 3) float32 original smooth normals
    colors: np.ndarray     # (N, 3) float32 sRGB color per vertex
    is_paint: np.ndarray   # (N,) bool mask for paintable primary body panels


@dataclass
class GLBCarAsset:
    name: str
    body: DecimatedMesh
    wheel_front: DecimatedMesh
    wheel_rear: DecimatedMesh
    wheel_positions: List[Tuple[float, float, float, bool, float]]
    y_ground_offset: float


def _read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_type = acc["componentType"]
    dtype = COMPONENT_DTYPES[comp_type]
    n_comp = TYPE_COUNTS[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    elem_size = np.dtype(dtype).itemsize * n_comp

    if stride == 0 or stride == elem_size:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * n_comp, offset=offset)
        if n_comp > 1:
            arr = arr.reshape((count, n_comp))
        return arr.copy()

    out = np.empty((count, n_comp) if n_comp > 1 else (count,), dtype=dtype)
    for i in range(count):
        pos = offset + i * stride
        val = np.frombuffer(bin_data, dtype=dtype, count=n_comp, offset=pos)
        out[i] = val if n_comp > 1 else val[0]
    return out


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)


def _sample_material_color(gltf: dict, bin_data: bytes, mat_idx: int) -> Tuple[Tuple[float, float, float], str, bool]:
    if mat_idx < 0 or mat_idx >= len(gltf.get("materials", [])):
        return (0.7, 0.7, 0.75), "default", False

    mat = gltf["materials"][mat_idx]
    mname = (mat.get("name") or "").strip()
    mlow = mname.lower()
    pbr = mat.get("pbrMetallicRoughness", {})
    is_paint = mlow.startswith("paint")

    fac = pbr.get("baseColorFactor")
    if fac is not None:
        srgb = _linear_to_srgb(np.array(fac[:3], dtype=np.float32))
        if "glass" in mlow:
            return (0.16, 0.24, 0.34), mname, False
        if "lens_red" in mlow or "led_red" in mlow or "reflector" in mlow:
            return (0.90, 0.14, 0.14), mname, False
        if "lens" in mlow:
            return (0.28, 0.34, 0.42), mname, False
        if "projector" in mlow or "led" in mlow:
            return (0.88, 0.92, 0.98), mname, False
        return (float(srgb[0]), float(srgb[1]), float(srgb[2])), mname, is_paint

    if "baseColorTexture" in pbr:
        try:
            tex_idx = pbr["baseColorTexture"]["index"]
            img_idx = gltf["textures"][tex_idx]["source"]
            img = gltf["images"][img_idx]
            bv = gltf["bufferViews"][img["bufferView"]]
            raw = bin_data[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
            surf = pygame.image.load(io.BytesIO(raw))
            avg = pygame.transform.average_color(surf)
            return (avg[0] / 255.0, avg[1] / 255.0, avg[2] / 255.0), mname, is_paint
        except Exception:
            pass

    if any(k in mlow for k in ("tyre", "tread", "sidewall")):
        return (0.12, 0.12, 0.14), mname, False
    if "carbon" in mlow:
        return (0.16, 0.17, 0.20), mname, False
    if "led" in mlow:
        return (0.95, 0.96, 1.0), mname, False
    return (0.20, 0.21, 0.24), mname, False


def _build_exact_mesh(gltf: dict, bin_data: bytes, mesh_idx: int, skip_interior: bool) -> DecimatedMesh:
    """Extract exact original GLB triangles & smooth vertex normals (zero cracks or distortion)."""
    mesh = gltf["meshes"][mesh_idx]
    v_parts, n_parts, c_parts, p_parts = [], [], [], []

    for prim in mesh["primitives"]:
        mat_idx = prim.get("material", -1)
        col, mname, is_paint = _sample_material_color(gltf, bin_data, mat_idx)
        if skip_interior and mname.lower() in SKIP_MATERIALS:
            continue

        pos = _read_accessor(gltf, bin_data, prim["attributes"]["POSITION"]).astype(np.float32)
        if "indices" in prim:
            idx = _read_accessor(gltf, bin_data, prim["indices"]).astype(np.int32)
        else:
            idx = np.arange(len(pos), dtype=np.int32)

        verts = pos[idx]
        if "NORMAL" in prim["attributes"]:
            nrm = _read_accessor(gltf, bin_data, prim["attributes"]["NORMAL"]).astype(np.float32)
            norms = nrm[idx]
        else:
            tris = verts.reshape(-1, 3, 3)
            fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            fl = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.where(fl > 1e-6, fn / np.maximum(1e-6, fl), np.array([0.0, 1.0, 0.0], dtype=np.float32))
            norms = np.repeat(fn, 3, axis=0).astype(np.float32)

        v_parts.append(verts)
        n_parts.append(norms)
        c_parts.append(np.tile(np.array(col, dtype=np.float32), (len(verts), 1)))
        p_parts.append(np.full((len(verts),), is_paint, dtype=bool))

    if not v_parts:
        empty = np.zeros((0, 3), dtype=np.float32)
        return DecimatedMesh(empty, empty, empty, np.zeros((0,), dtype=bool))

    return DecimatedMesh(
        verts=np.concatenate(v_parts, axis=0),
        norms=np.concatenate(n_parts, axis=0),
        colors=np.concatenate(c_parts, axis=0),
        is_paint=np.concatenate(p_parts, axis=0),
    )


def load_glb_car(glb_path: str, cache_dir: str) -> GLBCarAsset:
    """Load exact smooth GLB car model with .npz cache for fast startup."""
    os.makedirs(cache_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(glb_path))[0]
    cache_path = os.path.join(cache_dir, f"{base}_v3.npz")

    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        body = DecimatedMesh(z["bv"], z["bn"], z["bc"], z["bp"])
        wf = DecimatedMesh(z["fv"], z["fn"], z["fc"], z["fp"])
        wr = DecimatedMesh(z["rv"], z["rn"], z["rc"], z["rp"])
        w_arr = z["wpos"]
        wheel_positions = [
            (float(row[0]), float(row[1]), float(row[2]), bool(row[3] > 0.5), float(row[4]))
            for row in w_arr
        ]
        return GLBCarAsset(
            name=base,
            body=body,
            wheel_front=wf,
            wheel_rear=wr,
            wheel_positions=wheel_positions,
            y_ground_offset=float(z["y_off"][0]),
        )

    with open(glb_path, "rb") as f:
        magic, _, _ = struct.unpack("<III", f.read(12))
        if magic != 0x46546C67:
            raise ValueError(f"Invalid GLB file: {glb_path}")
        jlen, _ = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(jlen).decode("utf-8"))
        blen, _ = struct.unpack("<II", f.read(8))
        bin_data = f.read(blen)

    body_mesh_idx = 0
    wf_idx = 1 if len(gltf["meshes"]) > 1 else 0
    wr_idx = 2 if len(gltf["meshes"]) > 2 else wf_idx
    wheel_positions: List[Tuple[float, float, float, bool, float]] = []

    for node in gltf.get("nodes", []):
        nname = (node.get("name") or "").lower()
        if "body" in nname and "mesh" in node:
            body_mesh_idx = node["mesh"]
        elif "wheel_" in nname and "mesh" in node:
            t = node.get("translation", [0.0, 0.34, 0.0])
            r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
            yaw_deg = math.degrees(2.0 * math.atan2(float(r[1]), float(r[3]))) if len(r) == 4 else 0.0
            is_front = "_f" in nname
            if is_front:
                wf_idx = node["mesh"]
            else:
                wr_idx = node["mesh"]
            wheel_positions.append((float(t[0]), float(t[1]), float(t[2]), is_front, yaw_deg))

    body = _build_exact_mesh(gltf, bin_data, body_mesh_idx, skip_interior=True)
    wf = _build_exact_mesh(gltf, bin_data, wf_idx, skip_interior=True)
    wr = _build_exact_mesh(gltf, bin_data, wr_idx, skip_interior=True)

    min_y = 0.0
    if len(wf.verts) > 0 and wheel_positions:
        min_y = float(np.min(wf.verts[:, 1])) + wheel_positions[0][1]
    elif len(body.verts) > 0:
        min_y = float(np.min(body.verts[:, 1]))
    y_ground_offset = -0.38 - min_y

    wpos_arr = np.array(
        [[x, y, z, 1.0 if is_f else 0.0, yaw] for (x, y, z, is_f, yaw) in wheel_positions],
        dtype=np.float32,
    )
    np.savez_compressed(
        cache_path,
        bv=body.verts, bn=body.norms, bc=body.colors, bp=body.is_paint,
        fv=wf.verts, fn=wf.norms, fc=wf.colors, fp=wf.is_paint,
        rv=wr.verts, rn=wr.norms, rc=wr.colors, rp=wr.is_paint,
        wpos=wpos_arr,
        y_off=np.array([y_ground_offset], dtype=np.float32),
    )

    return GLBCarAsset(
        name=base,
        body=body,
        wheel_front=wf,
        wheel_rear=wr,
        wheel_positions=wheel_positions,
        y_ground_offset=y_ground_offset,
    )
