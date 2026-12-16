"""FRLMods-inspired track catalog: Drift Park, EBM Circuit, NKC, Gunsai, IWD Speedway, Hiroshima."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class TrackPoint:
    pos: np.ndarray
    tangent: np.ndarray
    right: np.ndarray
    normal: np.ndarray
    dist: float
    t_norm: float


@dataclass
class SceneryProp:
    kind: str              # "pine", "lighttower", "cone", "bleacher"
    pos: np.ndarray
    scale: float
    yaw: float
    color_variant: int


@dataclass
class BoostPad:
    point_idx: int
    pos: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    radius: float = 4.6


@dataclass
class ClipZone:
    point_idx: int
    pos: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    side: float
    radius: float = 6.2


TRACK_CATALOG: List[dict] = [
    {
        "id": "drift_park",
        "name": "DRIFT PARK",
        "subtitle": "Open practice lot with cones & wide sweeping bends",
        "theme": "park",
        "road_half_width": 11.4,
        "barrier_offset": 15.0,
        "num_samples": 380,
        "control_pts": [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 58.0],
            [38.0, 0.8, 102.0],
            [92.0, 1.4, 106.0],
            [126.0, 1.0, 66.0],
            [108.0, 0.4, 24.0],
            [148.0, 0.2, -16.0],
            [156.0, 0.8, -68.0],
            [108.0, 1.2, -104.0],
            [48.0, 0.8, -106.0],
            [-22.0, 0.2, -74.0],
            [-20.0, 0.0, -34.0],
        ],
        "clips": [(0.18, -1.0), (0.35, -1.0), (0.55, 1.0), (0.78, -1.0)],
        "boosts": [0.10, 0.44, 0.70, 0.90],
        "pines": 95,
    },
    {
        "id": "ebm_circuit",
        "name": "EBM CIRCUIT",
        "subtitle": "Ebisu Minami: fast entry jump into sweeping wall-ride & hairpins",
        "theme": "ebisu",
        "road_half_width": 10.6,
        "barrier_offset": 14.0,
        "num_samples": 420,
        "control_pts": [
            [0.0, 2.0, 0.0],       # Pit straight
            [0.0, 3.2, 68.0],      # Uphill entry into jump crest
            [24.0, 1.0, 122.0],    # Downhill plunge into famous South sweeper
            [86.0, 0.0, 134.0],    # Outer wall-tap sweeper
            [140.0, 0.5, 96.0],    # Hairpin 1
            [118.0, 1.5, 44.0],    # Mid-track flick
            [172.0, 2.5, -10.0],   # Technical S-bend
            [184.0, 3.2, -74.0],   # Back hairpin
            [124.0, 2.6, -118.0],  # Return sweep
            [52.0, 1.8, -108.0],
            [-26.0, 1.4, -76.0],
            [-22.0, 1.8, -36.0],
        ],
        "clips": [(0.20, -1.0), (0.34, -1.0), (0.50, 1.0), (0.67, -1.0), (0.85, -1.0)],
        "boosts": [0.11, 0.39, 0.62, 0.89],
        "pines": 115,
    },
    {
        "id": "nkc",
        "name": "NKC (NIKKO)",
        "subtitle": "Compact technical Japanese D1 circuit with quick transitions",
        "theme": "ebisu",
        "road_half_width": 9.8,
        "barrier_offset": 13.2,
        "num_samples": 380,
        "control_pts": [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 56.0],
            [42.0, 0.5, 86.0],     # Turn 1-2 flick
            [88.0, 0.8, 62.0],     # Tight infield S-1
            [62.0, 0.4, 18.0],     # Tight infield S-2
            [112.0, 0.6, -12.0],   # Sweeping outer link
            [134.0, 1.0, -64.0],   # Nikko back hairpin
            [80.0, 0.8, -96.0],
            [24.0, 0.4, -72.0],    # Final S-curve
            [-24.0, 0.1, -64.0],
            [-20.0, 0.0, -30.0],
        ],
        "clips": [(0.19, -1.0), (0.36, 1.0), (0.56, -1.0), (0.78, -1.0)],
        "boosts": [0.09, 0.45, 0.88],
        "pines": 100,
    },
    {
        "id": "gunsai",
        "name": "GUNSAI TOUGE",
        "subtitle": "Narrow forested mountain pass with switchbacks & elevation",
        "theme": "touge",
        "road_half_width": 8.4,
        "barrier_offset": 10.8,
        "num_samples": 440,
        "control_pts": [
            [0.0, 0.0, 0.0],
            [4.0, 2.0, 62.0],
            [44.0, 5.0, 108.0],
            [98.0, 7.2, 92.0],
            [86.0, 8.6, 36.0],
            [144.0, 9.8, 12.0],
            [178.0, 8.2, -48.0],
            [126.0, 6.0, -96.0],
            [148.0, 4.4, -148.0],
            [74.0, 2.8, -162.0],
            [18.0, 1.2, -112.0],
            [-24.0, 0.4, -64.0],
        ],
        "clips": [(0.18, -1.0), (0.34, 1.0), (0.54, -1.0), (0.74, -1.0)],
        "boosts": [0.08, 0.46, 0.86],
        "pines": 165,
    },
    {
        "id": "iwd_speedway",
        "name": "IWD SPEEDWAY",
        "subtitle": "Irwindale House of Drift: ultra-wide high-speed wall oval",
        "theme": "speedway",
        "road_half_width": 13.5,
        "barrier_offset": 16.5,
        "num_samples": 340,
        "control_pts": [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 76.0],
            [36.0, 1.5, 134.0],
            [98.0, 2.4, 146.0],
            [154.0, 1.5, 108.0],
            [168.0, 0.4, 24.0],
            [156.0, 0.8, -66.0],
            [102.0, 2.0, -116.0],
            [32.0, 1.4, -104.0],
            [-8.0, 0.2, -56.0],
        ],
        "clips": [(0.24, -1.0), (0.42, -1.0), (0.72, -1.0), (0.86, -1.0)],
        "boosts": [0.10, 0.54, 0.92],
        "pines": 60,
    },
    {
        "id": "hiroshima",
        "name": "HIROSHIMA",
        "subtitle": "Steep hillside grassroots circuit with big elevation drops",
        "theme": "hills",
        "road_half_width": 9.8,
        "barrier_offset": 13.0,
        "num_samples": 400,
        "control_pts": [
            [0.0, 0.0, 0.0],
            [6.0, 3.8, 58.0],
            [52.0, 9.2, 98.0],     # Steep climb up the hill
            [114.0, 11.4, 82.0],   # Hilltop hairpin
            [128.0, 7.6, 26.0],    # Steep downhill plunge
            [86.0, 3.2, -12.0],    # Valley flick
            [138.0, 4.8, -68.0],   # Second ridge
            [96.0, 6.2, -118.0],
            [28.0, 2.6, -104.0],
            [-24.0, 0.6, -62.0],
        ],
        "clips": [(0.22, -1.0), (0.40, -1.0), (0.64, -1.0), (0.82, 1.0)],
        "boosts": [0.10, 0.48, 0.88],
        "pines": 130,
    },
]

TRACK_BY_ID: Dict[str, dict] = {t["id"]: t for t in TRACK_CATALOG}


def _catmull_rom(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, t: float) -> np.ndarray:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


class RaceTrack:
    """Closed-loop FR Legends track built from TRACK_CATALOG."""

    def __init__(self, track_id: str = "drift_park", seed: int = 86) -> None:
        spec = TRACK_BY_ID.get(track_id, TRACK_CATALOG[0])
        self.track_id = spec["id"]
        self.name = spec["name"]
        self.subtitle = spec["subtitle"]
        self.theme = spec["theme"]
        self.ROAD_HALF_WIDTH = float(spec["road_half_width"])
        self.CURB_WIDTH = 1.1
        self.BARRIER_OFFSET = float(spec["barrier_offset"])
        self.num_samples = int(spec["num_samples"])
        self.seed = seed

        control_pts = np.array(spec["control_pts"], dtype=np.float32)
        n_ctrl = len(control_pts)
        raw_pts: List[np.ndarray] = []
        for i in range(self.num_samples):
            u = (i / self.num_samples) * n_ctrl
            seg = int(math.floor(u)) % n_ctrl
            local_t = u - math.floor(u)
            raw_pts.append(_catmull_rom(
                control_pts[(seg - 1) % n_ctrl],
                control_pts[seg % n_ctrl],
                control_pts[(seg + 1) % n_ctrl],
                control_pts[(seg + 2) % n_ctrl],
                local_t,
            ))

        raw = np.array(raw_pts, dtype=np.float32)

        self.points: List[TrackPoint] = []
        cum_dist = 0.0
        for i in range(self.num_samples):
            prev_p = raw[(i - 1) % self.num_samples]
            curr_p = raw[i]
            next_p = raw[(i + 1) % self.num_samples]
            if i > 0:
                cum_dist += float(np.linalg.norm(curr_p - raw[i - 1]))

            tang = next_p - prev_p
            t_len = float(np.linalg.norm(tang))
            tang = tang / t_len if t_len > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

            right = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), tang)
            r_len = float(np.linalg.norm(right))
            right = right / r_len if r_len > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

            normal = np.cross(tang, right)
            normal /= max(1e-6, float(np.linalg.norm(normal)))

            self.points.append(TrackPoint(
                pos=curr_p.copy(),
                tangent=tang,
                right=right,
                normal=normal,
                dist=cum_dist,
                t_norm=i / self.num_samples,
            ))

        self.total_length = cum_dist + float(np.linalg.norm(raw[0] - raw[-1]))
        self.positions_array = np.array([p.pos for p in self.points], dtype=np.float32)

        self.checkpoint_indices = [
            int(self.num_samples * 0.25),
            int(self.num_samples * 0.50),
            int(self.num_samples * 0.75),
        ]

        self.boost_pads: List[BoostPad] = []
        for frac in spec["boosts"]:
            idx = int(frac * self.num_samples) % self.num_samples
            pt = self.points[idx]
            self.boost_pads.append(BoostPad(
                point_idx=idx,
                pos=pt.pos + pt.normal * 0.05,
                forward=pt.tangent.copy(),
                right=pt.right.copy(),
            ))

        self.clip_zones: List[ClipZone] = []
        for frac, side in spec["clips"]:
            idx = int(frac * self.num_samples) % self.num_samples
            pt = self.points[idx]
            offset = side * (self.ROAD_HALF_WIDTH - 2.6)
            self.clip_zones.append(ClipZone(
                point_idx=idx,
                pos=pt.pos + pt.right * offset + pt.normal * 0.06,
                forward=pt.tangent.copy(),
                right=pt.right.copy(),
                side=side,
            ))

        self.props: List[SceneryProp] = self._generate_scenery(seed, int(spec["pines"]))

    def _generate_scenery(self, seed: int, pine_count: int) -> List[SceneryProp]:
        rng = random.Random(seed)
        props: List[SceneryProp] = []

        # Cones for drift park / circuit edges (fewer on Touge)
        if self.theme != "touge":
            for i in range(0, self.num_samples, 14):
                pt = self.points[i]
                for side in (-1.0, 1.0):
                    if (i // 14 + int(side > 0)) % 2 == 0:
                        cpos = pt.pos + pt.right * (side * (self.ROAD_HALF_WIDTH + 1.8))
                        props.append(SceneryProp(kind="cone", pos=cpos, scale=1.0, yaw=0.0, color_variant=0))

        # Stadium light towers for Drift Park, Ebisu, Nikko, Speedway
        if self.theme in ("park", "ebisu", "speedway"):
            for frac in (0.06, 0.26, 0.52, 0.78):
                pt = self.points[int(frac * self.num_samples) % self.num_samples]
                t_yaw = math.degrees(math.atan2(float(pt.tangent[0]), float(pt.tangent[2])))
                props.append(SceneryProp(
                    kind="lighttower",
                    pos=pt.pos - pt.right * (self.BARRIER_OFFSET + 5.0),
                    scale=1.0,
                    yaw=t_yaw,
                    color_variant=0,
                ))

        # Grandstand bleachers on EBM, Nikko, and Speedway
        if self.theme in ("ebisu", "speedway"):
            pt = self.points[14]
            t_yaw = math.degrees(math.atan2(float(pt.tangent[0]), float(pt.tangent[2])))
            props.append(SceneryProp(
                kind="bleacher",
                pos=pt.pos + pt.right * (self.BARRIER_OFFSET + 8.0),
                scale=1.0,
                yaw=t_yaw + 180.0,
                color_variant=0,
            ))

        # Pines around the track perimeter (tighter clearance on Touge!)
        min_clearance = self.BARRIER_OFFSET + (2.5 if self.theme == "touge" else 7.5)
        attempts = 0
        pines_added = 0
        while pines_added < pine_count and attempts < 2200:
            attempts += 1
            x = rng.uniform(-140.0, 270.0)
            z = rng.uniform(-220.0, 210.0)
            dx = self.positions_array[:, 0] - x
            dz = self.positions_array[:, 2] - z
            dists_sq = dx * dx + dz * dz
            nearest_idx = int(np.argmin(dists_sq))
            min_dist = math.sqrt(float(dists_sq[nearest_idx]))
            if min_dist < min_clearance:
                continue

            nearest_y = float(self.points[nearest_idx].pos[1])
            ridge_boost = min(6.0, max(0.0, (min_dist - min_clearance) * 0.22))
            props.append(SceneryProp(
                kind="pine",
                pos=np.array([x, nearest_y + ridge_boost - 0.3, z], dtype=np.float32),
                scale=rng.uniform(1.2, 2.2),
                yaw=rng.uniform(0.0, 360.0),
                color_variant=rng.randint(0, 2),
            ))
            pines_added += 1

        return props

    def query_nearest(self, pos: np.ndarray, hint_idx: int | None = None) -> Tuple[int, TrackPoint, float, float]:
        px, _, pz = float(pos[0]), float(pos[1]), float(pos[2])
        n = self.num_samples

        if hint_idx is not None:
            window = 28
            best_idx = hint_idx
            best_d2 = float("inf")
            for offset in range(-window, window + 1):
                idx = (hint_idx + offset) % n
                pt = self.points[idx].pos
                d2 = (pt[0] - px) ** 2 + (pt[2] - pz) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_idx = idx
            if best_d2 < 35.0 ** 2:
                idx = best_idx
            else:
                dx = self.positions_array[:, 0] - px
                dz = self.positions_array[:, 2] - pz
                idx = int(np.argmin(dx * dx + dz * dz))
        else:
            dx = self.positions_array[:, 0] - px
            dz = self.positions_array[:, 2] - pz
            idx = int(np.argmin(dx * dx + dz * dz))

        pt = self.points[idx]
        next_pt = self.points[(idx + 1) % n]
        seg = next_pt.pos - pt.pos
        seg_xz_len2 = float(seg[0] * seg[0] + seg[2] * seg[2])
        if seg_xz_len2 > 1e-5:
            rel_x = px - float(pt.pos[0])
            rel_z = pz - float(pt.pos[2])
            alpha = max(0.0, min(1.0, (rel_x * float(seg[0]) + rel_z * float(seg[2])) / seg_xz_len2))
        else:
            alpha = 0.0

        interp_pos = pt.pos + seg * alpha
        diff = np.array([px - float(interp_pos[0]), 0.0, pz - float(interp_pos[2])], dtype=np.float32)
        lateral = float(np.dot(diff, pt.right))
        ground_y = float(interp_pos[1])
        return idx, pt, lateral, ground_y
