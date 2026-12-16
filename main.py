"""Entry point and main game loop for ABHI Studio — FR Legends 3D Drift Park."""

from __future__ import annotations

import math
import os
import sys
import traceback
from typing import Dict, List

import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, FULLSCREEN, OPENGL, RESIZABLE

from gles2_backend import is_android_env
from audio import SoundManager
from car import DriftCar, resolve_car_collisions
from network import MultiplayerSession, get_local_ip
from renderer import GameRenderer
from track import RaceTrack, TRACK_CATALOG

CAR_MODELS = [
    ("PORSCHE 930 TURBO",  "P911:930",                       0),
    ("PORSCHE RWB WIDE",   "P911:RWB",                       0),
    ("PORSCHE GT3 RS",     "P911:GT3",                       0),
    ("PORSCHE GULF",       "P911:GULF",                      0),
    ("PORSCHE SAFARI",     "P911:SAFARI",                    0),
    ("PORSCHE DRIFT SPEC", "P911:DRIFT",                     0),
    ("GT RACE SUPERCAR",   "GLB:gt-race-supercar",           0),
    ("ELECTRIC SUPER GT",  "GLB:electric-super-gt",          0),
    ("V12 GRAND TOURER",   "GLB:v12-grand-tourer",           0),
    ("FRONT-ENG SUPERCAR", "GLB:front-engine-track-supercar",0),
    ("WEDGE SUPERCAR",     "GLB:wedge-supercar",             0),
    ("SILVIA S15",         "S15",                            1),
    ("SUPRA MK4",          "SUPRA",                          7),
    ("HURACAN GT",         "HURACAN",                        2),
    ("RWB 911 JDM",        "RWB911",                         8),
    ("E30 WAGON",          "E30WAGON",                       9),
    ("S13 COUPE",          "S13",                            6),
]

PAINT_OPTIONS = [
    ("STOCK LIVERY", (0.98, 0.90, 0.30), (0.14, 0.15, 0.18), (0.96, 0.82, 0.22)),
    ("YELLOW S15",   (0.98, 0.90, 0.30), (0.14, 0.15, 0.18), (0.96, 0.82, 0.22)),
    ("WHITE CARBON", (0.96, 0.96, 0.96), (0.12, 0.13, 0.16), (0.14, 0.15, 0.18)),
    ("MIDNIGHT",     (0.14, 0.26, 0.92), (0.10, 0.11, 0.14), (0.96, 0.84, 0.18)),
    ("GUNMETAL",     (0.32, 0.34, 0.36), (0.16, 0.17, 0.19), (0.20, 0.22, 0.24)),
    ("MINT SILVIA",  (0.18, 0.82, 0.78), (0.94, 0.94, 0.96), (0.96, 0.30, 0.56)),
    ("COCA-COLA RED",(0.86, 0.14, 0.16), (0.96, 0.96, 0.98), (0.96, 0.96, 0.98)),
    ("F&F ORANGE",   (0.98, 0.44, 0.08), (0.98, 0.44, 0.08), (0.18, 0.76, 0.28)),
    ("RWB CYAN",     (0.14, 0.66, 0.86), (0.14, 0.66, 0.86), (0.12, 0.14, 0.18)),
    ("HOT PINK E30", (0.94, 0.24, 0.64), (0.94, 0.24, 0.64), (0.96, 0.96, 0.98)),
]

RIM_OPTIONS = [
    ("MINT",   (0.46, 0.92, 0.76)),
    ("GOLD",   (0.94, 0.76, 0.22)),
    ("WHITE",  (0.96, 0.96, 0.98)),
    ("YELLOW", (0.98, 0.88, 0.18)),
    ("RED",    (0.92, 0.22, 0.26)),
]

WING_OPTIONS = ["GT", "DUCKTAIL", "NONE"]

NEON_OPTIONS = [
    ("CYBER CYAN", (0.10, 0.92, 1.0)),
    ("NEON PINK",  (1.00, 0.18, 0.65)),
    ("GOLD GLOW",  (1.00, 0.78, 0.14)),
    ("EMERALD",    (0.14, 0.96, 0.48)),
    ("BLOOD RED",  (1.00, 0.14, 0.18)),
    ("OFF",        None),
]

SMOKE_OPTIONS = [
    ("WHITE",      (0.96, 0.97, 0.99)),
    ("HOT PINK",   (1.00, 0.48, 0.80)),
    ("CYBER CYAN", (0.45, 0.94, 1.00)),
    ("GOLD",       (1.00, 0.86, 0.35)),
    ("NEON GREEN", (0.48, 1.00, 0.56)),
]


def main() -> int:
    on_android = is_android_env()
    if on_android:
        os.environ.setdefault("SDL_TOUCH_MOUSE_EVENTS", "0")
    pygame.init()
    if on_android:
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_ES)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 2)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 0)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 16)
        try:
            screen = pygame.display.set_mode((0, 0), DOUBLEBUF | OPENGL | FULLSCREEN)
        except Exception:
            pygame.display.gl_reset_attributes()
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_ES)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 2)
            screen = pygame.display.set_mode((0, 0), DOUBLEBUF | OPENGL)
        width, height = screen.get_size()
        width = max(320, int(width))
        height = max(240, int(height))
    else:
        width, height = 1024, 576
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.set_mode((width, height), DOUBLEBUF | OPENGL | RESIZABLE)
    pygame.display.set_caption("ABHI Studio — FR Legends 3D")

    track_idx = 0
    track = RaceTrack(track_id=TRACK_CATALOG[track_idx]["id"], seed=86)
    renderer = GameRenderer(track, width, height)
    sound = SoundManager()
    net = MultiplayerSession()

    model_idx = 0
    paint_idx = 0
    rim_idx = 0
    wing_idx = 0
    neon_idx = 0
    smoke_idx = 0

    n = track.num_samples
    player = DriftCar(
        track=track,
        start_idx=(n - 7) % n,
        lateral_offset=-2.8,
        body_color=PAINT_OPTIONS[paint_idx][1],
        accent_color=PAINT_OPTIONS[paint_idx][2],
        stripe_color=PAINT_OPTIONS[paint_idx][3],
        rim_color=RIM_OPTIONS[rim_idx][1],
        wing_style=WING_OPTIONS[wing_idx],
        car_model=CAR_MODELS[model_idx][1],
        use_stock_paint=(paint_idx == 0),
        underglow_color=NEON_OPTIONS[neon_idx][1],
        smoke_color=SMOKE_OPTIONS[smoke_idx][1],
        name="YOU",
        is_ai=False,
    )
    ai_1 = DriftCar(
        track=track,
        start_idx=(n - 5) % n,
        lateral_offset=2.8,
        car_model="P911:RWB",
        use_stock_paint=True,
        underglow_color=(1.0, 0.18, 0.65),
        smoke_color=(0.45, 0.94, 1.00),
        name="Lord drift",
        is_ai=True,
    )
    ai_2 = DriftCar(
        track=track,
        start_idx=(n - 9) % n,
        lateral_offset=2.8,
        car_model="P911:GULF",
        use_stock_paint=True,
        underglow_color=(1.0, 0.78, 0.14),
        smoke_color=(1.0, 0.86, 0.35),
        name="KEEP IT STREET",
        is_ai=True,
    )
    cars: List[DriftCar] = [player, ai_1, ai_2]
    remote_cars: Dict[str, DriftCar] = {}

    state = "SPLASH"   # SPLASH -> MENU, MULTIPLAYER, TRACKS, GARAGE, CONTROLS, COUNTDOWN, RACING, PAUSED, FINISHED
    play_mode = "TANDEM"  # "SOLO", "TANDEM", "MULTI"
    menu_sel = 0
    countdown_timer = 0.0
    last_beep_int = 3
    elapsed = 0.0
    splash_timer = 0.0
    splash_preloaded = False
    touch_enabled = True
    active_fingers: Dict[int, tuple[float, float]] = {}
    join_ip_input = "127.0.0.1"
    local_ip_str = get_local_ip()
    clock = pygame.time.Clock()

    def active_cars() -> List[DriftCar]:
        if play_mode == "SOLO":
            return [player]
        if play_mode == "MULTI":
            return [player] + list(remote_cars.values())
        return cars

    def apply_garage() -> None:
        player.car_model = CAR_MODELS[model_idx][1]
        player.use_stock_paint = (paint_idx == 0)
        player.body_color = PAINT_OPTIONS[paint_idx][1]
        player.accent_color = PAINT_OPTIONS[paint_idx][2]
        player.stripe_color = PAINT_OPTIONS[paint_idx][3]
        player.rim_color = RIM_OPTIONS[rim_idx][1]
        player.wing_style = WING_OPTIONS[wing_idx]
        player.underglow_color = NEON_OPTIONS[neon_idx][1]
        player.smoke_color = SMOKE_OPTIONS[smoke_idx][1]

    def start_race() -> None:
        nonlocal state, countdown_timer, last_beep_int
        for c in cars:
            c.reset()
        renderer.reset_camera(player)
        state = "COUNTDOWN"
        countdown_timer = 2.2
        last_beep_int = 3
        sound.stop_loops()

    def switch_track_by_id(tid: str) -> None:
        for i, spec in enumerate(TRACK_CATALOG):
            if spec["id"] == tid:
                switch_track(i)
                return

    def switch_track(new_idx: int) -> None:
        nonlocal track_idx, track
        track_idx = new_idx % len(TRACK_CATALOG)
        track = RaceTrack(track_id=TRACK_CATALOG[track_idx]["id"], seed=86)
        tn = track.num_samples
        offsets = ((tn - 7) % tn, (tn - 5) % tn, (tn - 9) % tn)
        for c, s_idx in zip(cars, offsets):
            c.track = track
            c.start_idx = s_idx
            c.reset()
        renderer.set_track(track)

    def activate_menu(idx: int) -> None:
        nonlocal state, menu_sel, play_mode
        sound.play("checkpoint")
        if idx == 0:
            play_mode = "SOLO"
            start_race()
        elif idx == 1:
            play_mode = "TANDEM"
            start_race()
        elif idx == 2:
            play_mode = "MULTI"
            state = "MULTIPLAYER"
            menu_sel = 0
        elif idx == 3:
            state = "TRACKS"
            menu_sel = track_idx
        elif idx == 4:
            state = "GARAGE"
            menu_sel = 0
        elif idx == 5:
            state = "CONTROLS"

    def activate_mp(idx: int) -> None:
        nonlocal state, menu_sel, play_mode
        sound.play("checkpoint")
        if idx == 0:
            net.start_host()
        elif idx == 1:
            net.start_client(join_ip_input)
        elif idx == 2:
            if net.role == "NONE":
                net.start_host()
            play_mode = "MULTI"
            start_race()
        elif idx == 3:
            net.stop()
            state = "MENU"
            menu_sel = 0

    def activate_track_menu(idx: int) -> None:
        sound.play("checkpoint")
        if idx < len(TRACK_CATALOG):
            switch_track(idx)
        else:
            start_race()

    def activate_garage(idx: int) -> None:
        nonlocal model_idx, paint_idx, rim_idx, wing_idx, neon_idx, smoke_idx, state, menu_sel
        sound.play("checkpoint")
        if idx == 0:
            model_idx = (model_idx + 1) % len(CAR_MODELS)
            paint_idx = CAR_MODELS[model_idx][2]
            apply_garage()
        elif idx == 1:
            paint_idx = (paint_idx + 1) % len(PAINT_OPTIONS)
            apply_garage()
        elif idx == 2:
            rim_idx = (rim_idx + 1) % len(RIM_OPTIONS)
            apply_garage()
        elif idx == 3:
            wing_idx = (wing_idx + 1) % len(WING_OPTIONS)
            apply_garage()
        elif idx == 4:
            neon_idx = (neon_idx + 1) % len(NEON_OPTIONS)
            apply_garage()
        elif idx == 5:
            smoke_idx = (smoke_idx + 1) % len(SMOKE_OPTIONS)
            apply_garage()
        elif idx == 6:
            state = "MENU"
            menu_sel = 0

    def _hud_coords(px: float, py: float) -> tuple[float, float]:
        return (px * renderer.HUD_W / max(1, renderer.width), py * renderer.HUD_H / max(1, renderer.height))

    def _handle_tap(hx: float, hy: float) -> None:
        nonlocal state, menu_sel
        if state == "SPLASH":
            return
        if state == "MENU":
            for i, (_, rect) in enumerate(renderer.menu_buttons):
                if rect.collidepoint(hx, hy):
                    activate_menu(i)
                    return
        elif state == "MULTIPLAYER":
            for i, (_, rect) in enumerate(renderer.mp_buttons):
                if rect.collidepoint(hx, hy):
                    activate_mp(i)
                    return
        elif state == "TRACKS":
            for i, (_, rect) in enumerate(renderer.track_buttons):
                if rect.collidepoint(hx, hy):
                    activate_track_menu(i)
                    return
        elif state == "GARAGE":
            for i, (_, rect) in enumerate(renderer.garage_buttons):
                if rect.collidepoint(hx, hy):
                    activate_garage(i)
                    return
        elif state == "RACING" and touch_enabled:
            if renderer.touch_rects["CAM"].collidepoint(hx, hy):
                renderer.cycle_camera()
            elif renderer.touch_rects["SKY"].collidepoint(hx, hy):
                renderer.cycle_env()
            elif renderer.touch_rects["PAUSE"].collidepoint(hx, hy):
                state = "PAUSED"
                sound.stop_loops()
        elif state == "CONTROLS":
            state = "MENU"
        elif state == "PAUSED":
            state = "RACING"
        elif state == "FINISHED":
            start_race()

    running = True
    while running:
        dt = min(0.05, clock.tick(60) / 1000.0)
        elapsed += dt

        # Splash screen progression + preload Porsche 911 asset
        splash_info = None
        if state == "SPLASH":
            splash_timer += dt
            if splash_timer > 0.35 and not splash_preloaded:
                splash_preloaded = True
                renderer._get_porsche_car(player)
            prog = min(1.0, splash_timer / 2.2)
            alpha = min(1.0, splash_timer / 0.45)
            msg = "LOADING PORSCHE 911 & DRIFT PARK..." if prog < 0.85 else "READY TO DRIFT!"
            splash_info = {"progress": prog, "alpha": alpha, "msg": msg}
            if splash_timer >= 2.2:
                state = "MENU"

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                renderer.resize(event.w, event.h)
            elif event.type == pygame.FINGERDOWN:
                fx, fy = event.x * renderer.width, event.y * renderer.height
                active_fingers[event.finger_id] = (fx, fy)
                hx, hy = _hud_coords(fx, fy)
                _handle_tap(hx, hy)
            elif event.type == pygame.FINGERMOTION:
                active_fingers[event.finger_id] = (event.x * renderer.width, event.y * renderer.height)
            elif event.type == pygame.FINGERUP:
                active_fingers.pop(event.finger_id, None)
            elif event.type == pygame.MOUSEMOTION:
                hx, hy = _hud_coords(event.pos[0], event.pos[1])
                if state == "MENU":
                    for i, (_, rect) in enumerate(renderer.menu_buttons):
                        if rect.collidepoint(hx, hy):
                            menu_sel = i
                elif state == "MULTIPLAYER":
                    for i, (_, rect) in enumerate(renderer.mp_buttons):
                        if rect.collidepoint(hx, hy):
                            menu_sel = i
                elif state == "TRACKS":
                    for i, (_, rect) in enumerate(renderer.track_buttons):
                        if rect.collidepoint(hx, hy):
                            menu_sel = i
                            if i < len(TRACK_CATALOG) and i != track_idx:
                                switch_track(i)
                elif state == "GARAGE":
                    for i, (_, rect) in enumerate(renderer.garage_buttons):
                        if rect.collidepoint(hx, hy):
                            menu_sel = i
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                hx, hy = _hud_coords(event.pos[0], event.pos[1])
                _handle_tap(hx, hy)
            elif event.type == pygame.KEYDOWN:
                if state == "SPLASH":
                    if event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_ESCAPE):
                        if not splash_preloaded:
                            splash_preloaded = True
                            renderer._get_porsche_car(player)
                        state = "MENU"
                elif event.key == pygame.K_t and state != "MULTIPLAYER":
                    touch_enabled = not touch_enabled
                elif event.key == pygame.K_v and state != "MULTIPLAYER":
                    renderer.cycle_env()
                elif event.key == pygame.K_c and state in ("RACING", "COUNTDOWN"):
                    renderer.cycle_camera()
                elif event.key == pygame.K_m and state not in ("PAUSED", "MULTIPLAYER"):
                    sound.toggle_mute()
                elif event.key == pygame.K_r and state not in ("MENU", "MULTIPLAYER", "TRACKS", "GARAGE", "CONTROLS"):
                    start_race()
                elif state == "MENU":
                    if event.key in (pygame.K_UP, pygame.K_w):
                        menu_sel = (menu_sel - 1) % 6
                    elif event.key in (pygame.K_DOWN, pygame.K_s):
                        menu_sel = (menu_sel + 1) % 6
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        activate_menu(menu_sel)
                    elif event.key == pygame.K_ESCAPE:
                        running = False
                elif state == "MULTIPLAYER":
                    if event.key == pygame.K_UP:
                        menu_sel = (menu_sel - 1) % 4
                    elif event.key == pygame.K_DOWN:
                        menu_sel = (menu_sel + 1) % 4
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        activate_mp(menu_sel)
                    elif event.key == pygame.K_BACKSPACE:
                        join_ip_input = join_ip_input[:-1]
                    elif event.unicode in "0123456789." and len(join_ip_input) < 15:
                        join_ip_input += event.unicode
                    elif event.key == pygame.K_ESCAPE:
                        net.stop()
                        state = "MENU"
                        menu_sel = 0
                elif state == "TRACKS":
                    total_opts = len(TRACK_CATALOG) + 1
                    if event.key in (pygame.K_UP, pygame.K_w):
                        menu_sel = (menu_sel - 1) % total_opts
                        if menu_sel < len(TRACK_CATALOG):
                            switch_track(menu_sel)
                    elif event.key in (pygame.K_DOWN, pygame.K_s):
                        menu_sel = (menu_sel + 1) % total_opts
                        if menu_sel < len(TRACK_CATALOG):
                            switch_track(menu_sel)
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        activate_track_menu(menu_sel)
                    elif event.key == pygame.K_ESCAPE:
                        state = "MENU"
                        menu_sel = 0
                elif state == "GARAGE":
                    if event.key in (pygame.K_UP, pygame.K_w):
                        menu_sel = (menu_sel - 1) % 7
                    elif event.key in (pygame.K_DOWN, pygame.K_s):
                        menu_sel = (menu_sel + 1) % 7
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_RIGHT, pygame.K_d):
                        activate_garage(menu_sel)
                    elif event.key == pygame.K_ESCAPE:
                        state = "MENU"
                        menu_sel = 0
                elif state == "CONTROLS":
                    if event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_SPACE):
                        state = "MENU"
                elif state in ("RACING", "COUNTDOWN"):
                    if event.key == pygame.K_ESCAPE:
                        state = "PAUSED"
                        sound.stop_loops()
                elif state == "PAUSED":
                    if event.key in (pygame.K_ESCAPE, pygame.K_RETURN):
                        state = "RACING"
                    elif event.key == pygame.K_m:
                        net.stop()
                        state = "MENU"
                        menu_sel = 0
                        player.reset()
                    elif event.key == pygame.K_q:
                        running = False
                elif state == "FINISHED":
                    if event.key in (pygame.K_RETURN, pygame.K_r):
                        start_race()
                    elif event.key == pygame.K_ESCAPE:
                        net.stop()
                        state = "MENU"
                        menu_sel = 0

        if state == "COUNTDOWN":
            countdown_timer -= dt
            ceil_sec = int(math.ceil(countdown_timer - 0.6))
            if 1 <= ceil_sec <= 3 and ceil_sec < last_beep_int:
                last_beep_int = ceil_sec
                sound.play("beep")
            if countdown_timer <= 0.6 and last_beep_int > 0:
                last_beep_int = 0
                sound.play("go")
                state = "RACING"

        # Aggregate Keyboard + Mobile Multi-Touch / Mouse Controls
        touch_active: Dict[str, bool] = {}
        if state == "RACING" and touch_enabled:
            pointers = list(active_fingers.values())
            if pygame.mouse.get_pressed()[0]:
                pointers.append(pygame.mouse.get_pos())
            for px, py in pointers:
                hx, hy = _hud_coords(px, py)
                for btn_k, rect in renderer.touch_rects.items():
                    if rect.collidepoint(hx, hy):
                        touch_active[btn_k] = True

        keys = pygame.key.get_pressed()
        throttle = (1.0 if (keys[pygame.K_w] or keys[pygame.K_UP] or touch_active.get("GAS")) else 0.0) - (
            1.0 if (keys[pygame.K_s] or keys[pygame.K_DOWN] or touch_active.get("BRAKE")) else 0.0
        )
        steer = (1.0 if (keys[pygame.K_a] or keys[pygame.K_LEFT] or touch_active.get("LEFT")) else 0.0) - (
            1.0 if (keys[pygame.K_d] or keys[pygame.K_RIGHT] or touch_active.get("RIGHT")) else 0.0
        )
        handbrake = bool(keys[pygame.K_SPACE] or touch_active.get("DRIFT"))
        use_boost = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] or touch_active.get("NITRO"))

        # Multiplayer Sync (works both in Lobby & Racing!)
        if net.role != "NONE":
            net.send_local_state(player, player.name, track.track_id)
            if net.role == "CLIENT" and net.host_track_id and net.host_track_id != track.track_id:
                switch_track_by_id(net.host_track_id)

            r_states = net.get_remote_states()
            for pid in list(remote_cars.keys()):
                if pid not in r_states:
                    del remote_cars[pid]
            for pid, rst in r_states.items():
                if pid not in remote_cars:
                    rc = DriftCar(
                        track=track,
                        start_idx=0,
                        car_model=rst.car_model,
                        use_stock_paint=rst.use_stock_paint,
                        body_color=rst.body_color,
                        name=rst.name,
                        is_ai=True,
                    )
                    remote_cars[pid] = rc
                rc = remote_cars[pid]
                rc.name = rst.name
                rc.car_model = rst.car_model
                rc.use_stock_paint = rst.use_stock_paint
                rc.body_color = rst.body_color
                rc.pos = np.array(rst.pos, dtype=np.float32)
                rc.vel = np.array(rst.vel, dtype=np.float32)
                rc.yaw = rst.yaw
                rc.steer_angle = rst.steer_angle
                rc.wheel_spin = rst.wheel_spin
                rc.is_drifting = rst.is_drifting
                rc.braking = rst.braking
                rc.boosting = rst.boosting
                if rc.is_drifting:
                    rc._emit_drift_fx(0.7)
                rc._update_fx(dt)

        run_cars = active_cars()
        if state in ("RACING", "FINISHED"):
            race_active = state == "RACING"
            if play_mode == "TANDEM":
                min_d = min(float(np.linalg.norm(ai.pos - player.pos)) for ai in (ai_1, ai_2))
                player.tandem_active = min_d < 16.5 and player.is_drifting
            elif play_mode == "MULTI" and remote_cars:
                min_d = min(float(np.linalg.norm(rc.pos - player.pos)) for rc in remote_cars.values())
                player.tandem_active = min_d < 16.5 and player.is_drifting
            else:
                player.tandem_active = False

            p_events = player.update(dt, throttle, steer, handbrake, use_boost, race_active=race_active)
            if play_mode == "TANDEM":
                for ai in (ai_1, ai_2):
                    ai.update(dt, race_active=race_active)
                resolve_car_collisions(run_cars)
            elif play_mode == "MULTI":
                resolve_car_collisions(run_cars)

            if p_events["boost_pad"]:
                sound.play("boost")
            if p_events["turbo_flutter"]:
                sound.play("flutter")
            if p_events["clip_zone"]:
                sound.play("clip")
            if p_events["checkpoint"]:
                sound.play("checkpoint")
            if p_events["lap"]:
                sound.play("lap")

            if player.finished and state != "FINISHED":
                state = "FINISHED"
                sound.play("lap")

            sound.update_continuous(
                speed_ratio=player.speed_mps / 55.0,
                drift_intensity=p_events["drift_intensity"],
                active=(state == "RACING"),
            )
        else:
            sound.stop_loops()

        standings = sorted(
            run_cars,
            key=lambda c: (c.finished, -c.total_race_time if c.finished else c.total_progress),
            reverse=True,
        )
        rank = standings.index(player) + 1

        garage_info = {
            "model": CAR_MODELS[model_idx][0],
            "paint": PAINT_OPTIONS[paint_idx][0],
            "rim": RIM_OPTIONS[rim_idx][0],
            "wing": WING_OPTIONS[wing_idx],
            "neon": NEON_OPTIONS[neon_idx][0],
            "smoke": SMOKE_OPTIONS[smoke_idx][0],
        }
        mp_info = {
            "join_ip": join_ip_input,
            "local_ip": local_ip_str,
            "status": net.status_msg or "Choose HOST ROOM or type friend IP and click JOIN",
            "peers": net.peer_count(),
            "peer_names": [rc.name for rc in remote_cars.values()],
        }
        renderer.render(
            cars=run_cars,
            player=player,
            dt=dt,
            elapsed=elapsed,
            state=state,
            countdown_val=countdown_timer,
            rank=rank,
            menu_sel=menu_sel,
            garage_info=garage_info,
            touch_enabled=touch_enabled,
            touch_active=touch_active,
            splash_info=splash_info,
            mp_info=mp_info,
        )
        pygame.display.flip()

    net.stop()
    sound.stop_loops()
    pygame.quit()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        try:
            err_path = os.path.join(os.getcwd(), "crash_log.txt")
            with open(err_path, "w", encoding="utf-8") as ef:
                traceback.print_exc(file=ef)
        except Exception:
            pass
        sys.exit(1)
