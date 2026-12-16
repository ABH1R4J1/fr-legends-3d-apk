"""FR Legends style JDM drift car physics, clipping zones, AI tandem racers, and smoke FX."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from track import RaceTrack


@dataclass
class Particle:
    pos: np.ndarray
    vel: np.ndarray
    color: Tuple[float, float, float]
    size: float
    life: float
    max_life: float
    kind: str  # "smoke", "spark", "flame"


@dataclass
class SkidMark:
    p1: np.ndarray
    p2: np.ndarray
    life: float
    max_life: float = 5.0


class DriftCar:
    """FR Legends-inspired JDM rear-wheel-drive drift car."""

    def __init__(
        self,
        track: RaceTrack,
        start_idx: int = 0,
        lateral_offset: float = 0.0,
        body_color: Tuple[float, float, float] = (0.98, 0.92, 0.34),
        accent_color: Tuple[float, float, float] = (0.12, 0.13, 0.16),
        stripe_color: Tuple[float, float, float] = (0.96, 0.24, 0.30),
        rim_color: Tuple[float, float, float] = (0.48, 0.92, 0.78),
        wing_style: str = "GT",
        car_model: str = "S15",
        use_stock_paint: bool = True,
        underglow_color: Tuple[float, float, float] | None = (0.10, 0.92, 1.0),
        smoke_color: Tuple[float, float, float] = (0.96, 0.97, 0.99),
        name: str = "PLAYER",
        is_ai: bool = False,
    ) -> None:
        self.track = track
        self.name = name
        self.is_ai = is_ai
        self.body_color = body_color
        self.accent_color = accent_color
        self.stripe_color = stripe_color
        self.rim_color = rim_color
        self.wing_style = wing_style
        self.car_model = car_model
        self.use_stock_paint = use_stock_paint
        self.underglow_color = underglow_color
        self.smoke_color = smoke_color

        self.start_idx = start_idx % track.num_samples
        self.start_lateral = lateral_offset

        self.particles: List[Particle] = []
        self.skid_marks: List[SkidMark] = []
        self._last_rear_l: np.ndarray | None = None
        self._last_rear_r: np.ndarray | None = None

        self.reset()

    def reset(self) -> None:
        pt = self.track.points[self.start_idx]
        self.pos = pt.pos + pt.right * self.start_lateral + np.array([0.0, 0.40, 0.0], dtype=np.float32)
        self.vel = np.zeros(3, dtype=np.float32)

        self.yaw = math.atan2(float(pt.tangent[0]), float(pt.tangent[2]))
        self.angular_vel = 0.0
        self.steer_angle = 0.0
        self.wheel_spin = 0.0

        self.body_roll = 0.0
        self.body_pitch = 0.0
        self.ground_pitch = 0.0

        # Drift & Boost state
        self.is_drifting = False
        self.drift_dir = 0.0
        self.drift_time = 0.0
        self.drift_angle_deg = 0.0
        self.nitro = 55.0
        self.boost_timer = 0.0
        self.pad_cooldown = 0.0
        self.clip_cooldowns: dict[int, float] = {}

        # Scoring & Callouts
        self.total_drift_score = 0
        self.drift_cash = 0
        self.active_drift_points = 0.0
        self.drift_multiplier = 1
        self.drift_combo_timer = 0.0
        self.last_drift_banner = ""
        self.last_drift_banner_timer = 0.0
        self.clip_banner = ""
        self.clip_banner_timer = 0.0
        self._was_throttle = False

        # Lap & progression
        self.track_idx = self.start_idx
        self.lateral_offset = self.start_lateral
        self.lap = 1
        self.checkpoints_hit = set()
        self.lap_time = 0.0
        self.best_lap: float | None = None
        self.lap_times: List[float] = []
        self.finished = False
        self.total_race_time = 0.0
        self.braking = False
        self.boosting = False
        self.off_road = False

        # Gearbox telemetry & tire health
        self.gear = "1"
        self.rpm_ratio = 0.18
        self.tire_health = 100.0
        self.backfire_timer = 0.0
        self.wall_tap_cooldown = 0.0
        self.tandem_active = False

        # AI parameters
        self.ai_target_offset = self.start_lateral
        self.ai_speed_factor = random.uniform(0.86, 0.93)
        self.ai_lane_timer = random.uniform(1.5, 4.0)

        self.particles.clear()
        self.skid_marks.clear()
        self._last_rear_l = None
        self._last_rear_r = None

    @property
    def forward_vec(self) -> np.ndarray:
        return np.array([math.sin(self.yaw), 0.0, math.cos(self.yaw)], dtype=np.float32)

    @property
    def right_vec(self) -> np.ndarray:
        return np.array([math.cos(self.yaw), 0.0, -math.sin(self.yaw)], dtype=np.float32)

    @property
    def speed_mps(self) -> float:
        return float(math.hypot(self.vel[0], self.vel[2]))

    @property
    def speed_kmh(self) -> int:
        return int(round(self.speed_mps * 3.6))

    @property
    def drift_rank(self) -> str:
        s = self.total_drift_score + int(self.active_drift_points)
        if s >= 12000:
            return "DRIFT KING"
        if s >= 7500:
            return "SS"
        if s >= 4500:
            return "S"
        if s >= 2500:
            return "A"
        if s >= 1200:
            return "B"
        if s >= 400:
            return "C"
        return "D"

    @property
    def total_progress(self) -> float:
        n = self.track.num_samples
        lap_base = float(self.lap - 1)
        rel = (self.track_idx - self.start_idx) % n
        if rel > n * 0.90 and len(self.checkpoints_hit) == 0:
            rel -= n
        return lap_base + (rel / n)

    def _compute_ai_controls(self, dt: float) -> Tuple[float, float, bool, bool]:
        self.ai_lane_timer -= dt
        if self.ai_lane_timer <= 0.0:
            self.ai_lane_timer = random.uniform(2.0, 4.2)
            self.ai_target_offset = random.uniform(-4.5, 4.5)

        lookahead = 11
        target_idx = (self.track_idx + lookahead) % self.track.num_samples
        far_idx = (self.track_idx + 22) % self.track.num_samples

        t_pt = self.track.points[target_idx]
        f_pt = self.track.points[far_idx]
        target_pos = t_pt.pos + t_pt.right * self.ai_target_offset

        to_target = target_pos - self.pos
        to_target[1] = 0.0
        target_yaw = math.atan2(float(to_target[0]), float(to_target[2]))
        angle_diff = (target_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi

        steer = max(-1.0, min(1.0, angle_diff * 2.1))
        dot_curve = float(np.dot(t_pt.tangent, f_pt.tangent))
        sharpness = max(0.0, 1.0 - dot_curve)

        desired_speed = max(21.0, 45.0 * self.ai_speed_factor - sharpness * 32.0)
        throttle = 1.0 if self.speed_mps < desired_speed else 0.25
        handbrake = abs(angle_diff) > 0.45 and self.speed_mps > 20.0
        use_boost = sharpness < 0.04 and self.nitro > 60.0 and abs(angle_diff) < 0.15
        return throttle, steer, handbrake, use_boost

    def update(
        self,
        dt: float,
        throttle: float = 0.0,
        steer: float = 0.0,
        handbrake: bool = False,
        use_boost: bool = False,
        race_active: bool = True,
    ) -> dict:
        events = {"checkpoint": False, "lap": False, "boost_pad": False, "clip_zone": False, "turbo_flutter": False, "drift_intensity": 0.0}
        if dt <= 0.0:
            return events

        if self.is_ai and race_active and not self.finished:
            throttle, steer, handbrake, use_boost = self._compute_ai_controls(dt)
        elif not race_active or self.finished:
            throttle = 0.0
            steer = 0.0
            handbrake = self.finished
            use_boost = False

        if race_active and not self.finished:
            self.lap_time += dt
            self.total_race_time += dt

        self.pad_cooldown = max(0.0, self.pad_cooldown - dt)
        self.boost_timer = max(0.0, self.boost_timer - dt)
        self.last_drift_banner_timer = max(0.0, self.last_drift_banner_timer - dt)
        self.clip_banner_timer = max(0.0, self.clip_banner_timer - dt)
        self.wall_tap_cooldown = max(0.0, self.wall_tap_cooldown - dt)
        for k in list(self.clip_cooldowns.keys()):
            self.clip_cooldowns[k] -= dt
            if self.clip_cooldowns[k] <= 0.0:
                del self.clip_cooldowns[k]

        nitro_active = False
        if use_boost and self.nitro > 4.0 and throttle >= 0.0 and race_active and not self.finished:
            nitro_active = True
            self.nitro = max(0.0, self.nitro - 26.0 * dt)
        elif self.boost_timer > 0.0:
            nitro_active = True
        self.boosting = nitro_active

        # Steering & Drift Slip Angle (before yaw integration)
        target_steer = steer * 0.65
        self.steer_angle += (target_steer - self.steer_angle) * min(1.0, 15.0 * dt)

        fwd = self.forward_vec
        rgt = self.right_vec
        v_fwd_pre = float(np.dot(self.vel, fwd))
        v_lat_pre = float(np.dot(self.vel, rgt))
        speed = math.hypot(v_fwd_pre, v_lat_pre)

        prev_idx = self.track_idx
        self.track_idx, track_pt, self.lateral_offset, ground_y = self.track.query_nearest(self.pos, self.track_idx)
        self.off_road = abs(self.lateral_offset) > (self.track.ROAD_HALF_WIDTH + 0.9)

        # Boost pads
        if self.pad_cooldown <= 0.0 and race_active and not self.finished:
            for pad in self.track.boost_pads:
                if math.hypot(float(self.pos[0] - pad.pos[0]), float(self.pos[2] - pad.pos[2])) < pad.radius:
                    self.boost_timer = 1.35
                    self.nitro = min(100.0, self.nitro + 18.0)
                    self.pad_cooldown = 1.2
                    events["boost_pad"] = True
                    break

        slip_rad = math.atan2(abs(v_lat_pre), max(2.0, abs(v_fwd_pre)))
        self.drift_angle_deg = math.degrees(slip_rad)

        wants_drift = (
            (handbrake and speed > 8.5 and (abs(steer) > 0.08 or self.drift_angle_deg > 8.0))
            or (throttle > 0.7 and abs(steer) > 0.85 and speed > 22.0)
            or (self.is_drifting and speed > 8.5 and (handbrake or self.drift_angle_deg > 9.0))
        )
        if wants_drift:
            if not self.is_drifting:
                self.is_drifting = True
                self.drift_dir = 1.0 if steer >= 0 else -1.0
                self.drift_time = 0.0
            self.drift_time += dt
        else:
            if self.is_drifting:
                self._finish_drift()
            self.is_drifting = False
            self.drift_time = 0.0

        # Yaw rotation first, THEN project world velocity onto rotated basis (true drift inertia!)
        speed_factor = min(1.0, speed / 9.0)
        reverse_sign = 1.0 if v_fwd_pre >= -0.5 else -1.0

        if self.is_drifting:
            # FR Legends self-stabilizing drift assist: prevents 180 spinouts on keyboard
            vel_yaw = math.atan2(float(self.vel[0]), float(self.vel[2])) if speed > 3.0 else self.yaw
            slip_signed = (vel_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
            # Gently limit extreme > 68 deg slip so transitions feel controllable
            angle_restore = 0.0
            if abs(slip_signed) > 1.05:
                angle_restore = (abs(slip_signed) - 1.05) * 3.2 * (1.0 if slip_signed > 0 else -1.0)
            elif abs(steer) < 0.12 and not handbrake:
                angle_restore = slip_signed * 1.15
            turn_rate = steer * 2.15 * speed_factor + angle_restore
            lat_grip = 1.60
        else:
            turn_rate = steer * 1.85 * speed_factor * reverse_sign
            lat_grip = 9.5

        self.angular_vel += (turn_rate - self.angular_vel) * min(1.0, 14.0 * dt)
        self.yaw += self.angular_vel * dt

        new_fwd = self.forward_vec
        new_rgt = self.right_vec
        # Project existing world velocity onto new car axes so turning builds real slip angle!
        v_fwd = float(np.dot(self.vel, new_fwd))
        v_lat = float(np.dot(self.vel, new_rgt))

        # Update reported drift angle right after projection
        self.drift_angle_deg = math.degrees(math.atan2(abs(v_lat), max(2.0, abs(v_fwd))))

        # Engine & braking along new forward axis
        max_speed = 65.0 if nitro_active else 50.0
        if self.off_road:
            max_speed *= 0.68

        accel = 58.0 if nitro_active else 38.0
        self.braking = False
        if throttle > 0.0:
            if v_fwd < -1.5:
                v_fwd += 50.0 * dt
                self.braking = True
            else:
                headroom = max(0.0, 1.0 - (v_fwd / max_speed) ** 2)
                v_fwd += throttle * accel * (0.40 + 0.60 * headroom) * dt
        elif throttle < 0.0:
            if v_fwd > 1.5:
                v_fwd -= 48.0 * dt
                self.braking = True
            else:
                v_fwd = max(-18.0, v_fwd + throttle * 23.0 * dt)
        else:
            v_fwd *= math.exp(-0.95 * dt)

        if handbrake and speed > 4.0:
            v_fwd *= math.exp(-0.45 * dt)
            self.braking = True

        drag = 1.5 if self.off_road else 0.28
        v_fwd *= math.exp(-drag * dt)

        # Lateral tire friction (low during drift = holds wide FR Legends slides!)
        v_lat *= math.exp(-lat_grip * dt)
        self.vel = new_fwd * v_fwd + new_rgt * v_lat

        self.pos[0] += self.vel[0] * dt
        self.pos[2] += self.vel[2] * dt

        # Soft tire-wall / Armco bounce + FR Legends Wall-Tap Bonus!
        max_lat = self.track.BARRIER_OFFSET - 1.2
        if abs(self.lateral_offset) > max_lat:
            sign = 1.0 if self.lateral_offset > 0 else -1.0
            excess = abs(self.lateral_offset) - max_lat
            self.pos -= track_pt.right * (sign * excess)
            outward_v = float(np.dot(self.vel, track_pt.right)) * sign
            if outward_v > 0.0:
                if self.is_drifting and self.drift_angle_deg > 18.0 and outward_v < 12.0 and not self.is_ai and self.wall_tap_cooldown <= 0.0:
                    self.wall_tap_cooldown = 2.5
                    self.active_drift_points += 200.0 * self.drift_multiplier
                    self.clip_banner = f"WALL TAP! +{200 * self.drift_multiplier}"
                    self.clip_banner_timer = 1.3
                    events["clip_zone"] = True
                    # Sparks on wall scrape
                    rear_pos = self.pos - self.forward_vec * 1.6
                    for _ in range(6):
                        self.particles.append(Particle(
                            pos=rear_pos.copy(),
                            vel=np.array([random.uniform(-3, 3), random.uniform(1.5, 4.5), random.uniform(-3, 3)], dtype=np.float32),
                            color=(1.0, 0.72, 0.15),
                            size=0.22,
                            life=0.28,
                            max_life=0.28,
                            kind="spark",
                        ))
                self.vel -= track_pt.right * (sign * outward_v * 1.15)
                self.vel *= 0.92

        target_y = ground_y + 0.40
        self.pos[1] += (target_y - float(self.pos[1])) * min(1.0, 18.0 * dt)

        slope_pitch = -math.asin(max(-0.5, min(0.5, float(track_pt.tangent[1]))))
        self.ground_pitch += (slope_pitch - self.ground_pitch) * min(1.0, 10.0 * dt)

        target_roll = max(-0.22, min(0.22, -v_lat * 0.013 + steer * speed_factor * 0.09))
        target_pitch = max(-0.12, min(0.12, -throttle * 0.048 + (0.065 if self.braking else 0.0)))
        self.body_roll += (target_roll - self.body_roll) * min(1.0, 11.0 * dt)
        self.body_pitch += (target_pitch - self.body_pitch) * min(1.0, 11.0 * dt)
        self.wheel_spin += v_fwd * dt * 2.5

        # Gearbox & RPM readout
        prev_gear = self.gear
        if v_fwd < -1.0:
            self.gear = "R"
            self.rpm_ratio = min(1.0, abs(v_fwd) / 18.0)
        elif speed < 1.2 and throttle <= 0.0:
            self.gear = "N"
            self.rpm_ratio = 0.12
        else:
            kmh = self.speed_kmh
            thresholds = [(0, 42, "1"), (38, 82, "2"), (76, 125, "3"), (118, 170, "4"), (162, 245, "5")]
            self.gear = "5"
            self.rpm_ratio = 0.85
            for lo, hi, g_lbl in thresholds:
                if kmh <= hi:
                    self.gear = g_lbl
                    self.rpm_ratio = max(0.22, min(1.0, (kmh - lo) / max(1, hi - lo)))
                    break
            if self.is_drifting:
                self.rpm_ratio = min(1.0, max(self.rpm_ratio, 0.78))

        if self.gear != prev_gear and self.gear in ("2", "3", "4", "5"):
            self.backfire_timer = 0.16
            if not self.is_ai:
                events["turbo_flutter"] = True
        elif self._was_throttle and throttle <= 0.0 and speed > 22.0 and not self.is_ai:
            self.backfire_timer = 0.14
            events["turbo_flutter"] = True
        self._was_throttle = throttle > 0.3
        self.backfire_timer = max(0.0, self.backfire_timer - dt)

        # Drift scoring, Clip Zones & Smoke
        if self.drift_combo_timer > 0.0:
            self.drift_combo_timer -= dt
            if self.drift_combo_timer <= 0.0:
                self.drift_multiplier = 1

        if self.is_drifting and self.drift_angle_deg > 9.5 and speed > 11.0:
            intensity = min(1.0, (self.drift_angle_deg - 9.5) / 38.0)
            self._emit_drift_fx(intensity)
            if not self.is_ai:
                self.tire_health = max(15.0, self.tire_health - (0.6 + 0.8 * intensity) * dt)
                events["drift_intensity"] = intensity
                pts_rate = 175.0 * (0.55 + intensity) * self.drift_multiplier * (1.5 if self.tandem_active else 1.0)
                self.active_drift_points += pts_rate * dt
                self.nitro = min(100.0, self.nitro + (12.0 + 10.0 * intensity) * dt)
                self.drift_combo_timer = 2.8

                if self.drift_time > 2.2:
                    self.drift_multiplier = max(self.drift_multiplier, 3)
                elif self.drift_time > 0.9:
                    self.drift_multiplier = max(self.drift_multiplier, 2)

                # Clipping Zone Check!
                for cz_i, cz in enumerate(self.track.clip_zones):
                    if cz_i not in self.clip_cooldowns:
                        if math.hypot(float(self.pos[0] - cz.pos[0]), float(self.pos[2] - cz.pos[2])) < cz.radius:
                            self.clip_cooldowns[cz_i] = 4.0
                            bonus = 350 * self.drift_multiplier
                            self.active_drift_points += float(bonus)
                            self.drift_cash += bonus
                            self.nitro = min(100.0, self.nitro + 18.0)
                            self.clip_banner = f"CLIP ZONE! +${bonus}"
                            self.clip_banner_timer = 1.4
                            events["clip_zone"] = True
                            break
        else:
            self._last_rear_l = None
            self._last_rear_r = None

        if nitro_active and not self.is_ai:
            self._emit_nitro_fx()

        self._update_fx(dt)

        if race_active and not self.finished:
            self._update_checkpoints(prev_idx, events)

        return events

    def _finish_drift(self) -> None:
        if self.active_drift_points >= 40.0:
            banked = int(round(self.active_drift_points))
            self.total_drift_score += banked
            self.drift_cash += banked
            if banked >= 2000:
                grade = "DRIFT GOD!"
            elif banked >= 900:
                grade = "AWESOME!"
            elif banked >= 300:
                grade = "GREAT!"
            else:
                grade = "GOOD!"
            self.last_drift_banner = f"{grade} +${banked} (x{self.drift_multiplier})"
            self.last_drift_banner_timer = 1.9
            self.drift_multiplier = min(5, self.drift_multiplier + 1)
            self.drift_combo_timer = 3.2
            if self.drift_time >= 1.1:
                self.boost_timer = max(self.boost_timer, 0.85)
        self.active_drift_points = 0.0

    def _update_checkpoints(self, prev_idx: int, events: dict) -> None:
        n = self.track.num_samples
        for cp_i, cp_idx in enumerate(self.track.checkpoint_indices):
            if (self.track_idx - cp_idx) % n < 14 and cp_i not in self.checkpoints_hit:
                self.checkpoints_hit.add(cp_i)
                events["checkpoint"] = True

        if prev_idx > int(n * 0.82) and self.track_idx < int(n * 0.18):
            if len(self.checkpoints_hit) >= len(self.track.checkpoint_indices):
                self.lap_times.append(self.lap_time)
                if self.best_lap is None or self.lap_time < self.best_lap:
                    self.best_lap = self.lap_time
                self.lap_time = 0.0
                self.checkpoints_hit.clear()
                events["lap"] = True
                if self.lap >= 3:
                    self.finished = True
                    if self.active_drift_points > 0:
                        self._finish_drift()
                else:
                    self.lap += 1

    def _emit_drift_fx(self, intensity: float) -> None:
        fwd = self.forward_vec
        rgt = self.right_vec
        rear_center = self.pos - fwd * 1.40 + np.array([0.0, -0.34, 0.0], dtype=np.float32)
        rear_l = rear_center - rgt * 0.86
        rear_r = rear_center + rgt * 0.86

        if self._last_rear_l is not None and self._last_rear_r is not None:
            if float(np.linalg.norm(rear_l - self._last_rear_l)) > 0.50:
                self.skid_marks.append(SkidMark(self._last_rear_l.copy(), rear_l.copy(), 5.0))
                self.skid_marks.append(SkidMark(self._last_rear_r.copy(), rear_r.copy(), 5.0))
                if len(self.skid_marks) > 150:
                    self.skid_marks = self.skid_marks[-150:]
                self._last_rear_l = rear_l.copy()
                self._last_rear_r = rear_r.copy()
        else:
            self._last_rear_l = rear_l.copy()
            self._last_rear_r = rear_r.copy()

        # Bold FR Legends billowing cartoon tire smoke (customizable color!)
        if random.random() < 0.72:
            sc = self.smoke_color
            for tire in (rear_l, rear_r):
                vel = np.array([
                    random.uniform(-1.0, 1.0),
                    random.uniform(0.9, 2.2),
                    random.uniform(-1.0, 1.0),
                ], dtype=np.float32)
                shade = random.uniform(0.92, 1.0)
                self.particles.append(Particle(
                    pos=tire + np.array([0.0, 0.25, 0.0], dtype=np.float32),
                    vel=vel,
                    color=(min(1.0, sc[0] * shade), min(1.0, sc[1] * shade), min(1.0, sc[2] * shade)),
                    size=random.uniform(0.68, 1.05),
                    life=0.68,
                    max_life=0.68,
                    kind="smoke",
                ))
        # High-angle drift sparks!
        if self.drift_angle_deg > 30.0 and random.random() < 0.45 * intensity:
            spark_col = random.choice([(1.0, 0.72, 0.18), (0.20, 0.90, 1.0)])
            tire = random.choice((rear_l, rear_r))
            self.particles.append(Particle(
                pos=tire.copy(),
                vel=-fwd * random.uniform(3.5, 6.5) + np.array([random.uniform(-1.5, 1.5), random.uniform(1.2, 3.2), random.uniform(-1.5, 1.5)], dtype=np.float32),
                color=spark_col,
                size=0.18,
                life=0.25,
                max_life=0.25,
                kind="spark",
            ))

    def _emit_nitro_fx(self) -> None:
        fwd = self.forward_vec
        exhaust = self.pos - fwd * 1.92 + np.array([0.0, 0.02, 0.0], dtype=np.float32)
        vel = -fwd * random.uniform(6.0, 10.0) + np.array([
            random.uniform(-0.6, 0.6),
            random.uniform(-0.2, 0.6),
            random.uniform(-0.6, 0.6),
        ], dtype=np.float32)
        col = random.choice([(0.15, 0.88, 1.0), (1.0, 0.55, 0.10)])
        self.particles.append(Particle(
            pos=exhaust.copy(),
            vel=vel,
            color=col,
            size=0.34,
            life=0.20,
            max_life=0.20,
            kind="flame",
        ))

    def _update_fx(self, dt: float) -> None:
        alive_p: List[Particle] = []
        for p in self.particles:
            p.life -= dt
            if p.life > 0.0:
                p.pos += p.vel * dt
                if p.kind == "smoke":
                    p.size += 1.35 * dt
                alive_p.append(p)
        if len(alive_p) > 70:
            alive_p = alive_p[-70:]
        self.particles = alive_p

        alive_s: List[SkidMark] = []
        for s in self.skid_marks:
            s.life -= dt
            if s.life > 0.0:
                alive_s.append(s)
        self.skid_marks = alive_s


def resolve_car_collisions(cars: List[DriftCar]) -> None:
    min_dist = 2.65
    for i in range(len(cars)):
        for j in range(i + 1, len(cars)):
            a, b = cars[i], cars[j]
            dx = float(b.pos[0] - a.pos[0])
            dz = float(b.pos[2] - a.pos[2])
            dist = math.hypot(dx, dz)
            if 1e-4 < dist < min_dist:
                nx = dx / dist
                nz = dz / dist
                overlap = (min_dist - dist) * 0.5
                a.pos[0] -= nx * overlap
                a.pos[2] -= nz * overlap
                b.pos[0] += nx * overlap
                b.pos[2] += nz * overlap

                rel_vx = float(b.vel[0] - a.vel[0])
                rel_vz = float(b.vel[2] - a.vel[2])
                sep_vel = rel_vx * nx + rel_vz * nz
                if sep_vel < 0.0:
                    impulse = -sep_vel * 0.65
                    a.vel[0] -= nx * impulse
                    a.vel[2] -= nz * impulse
                    b.vel[0] += nx * impulse
                    b.vel[2] += nz * impulse
