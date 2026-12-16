"""FR Legends style 3D OpenGL renderer: sloped JDM coupes, Drift Park, Garage, and HUD."""

from __future__ import annotations

import math
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pygame

from gles2_backend import (
    GLES2Backend,
    IS_ANDROID,
    MeshRecorder,
    VBOMesh,
    detect_gl_version,
    gl as _gl_core,
    mat4_look_at,
    mat4_perspective,
    mat4_rotate,
    project_point,
)

glBindTexture = _gl_core.glBindTexture
glBlendFunc = _gl_core.glBlendFunc
glClear = _gl_core.glClear
glClearColor = _gl_core.glClearColor
glCullFace = _gl_core.glCullFace
glDepthMask = _gl_core.glDepthMask
glDisable = _gl_core.glDisable
glEnable = _gl_core.glEnable
glGenTextures = _gl_core.glGenTextures
glTexImage2D = _gl_core.glTexImage2D
glTexParameteri = _gl_core.glTexParameteri
glTexSubImage2D = _gl_core.glTexSubImage2D
glViewport = _gl_core.glViewport

GL_BACK = _gl_core.GL_BACK
GL_BLEND = _gl_core.GL_BLEND
GL_CLAMP_TO_EDGE = _gl_core.GL_CLAMP_TO_EDGE
GL_COLOR_BUFFER_BIT = _gl_core.GL_COLOR_BUFFER_BIT
GL_CULL_FACE = _gl_core.GL_CULL_FACE
GL_DEPTH_BUFFER_BIT = _gl_core.GL_DEPTH_BUFFER_BIT
GL_DEPTH_TEST = _gl_core.GL_DEPTH_TEST
GL_FRONT = _gl_core.GL_FRONT
GL_LINES = _gl_core.GL_LINES
GL_NEAREST = _gl_core.GL_NEAREST
GL_ONE_MINUS_SRC_ALPHA = _gl_core.GL_ONE_MINUS_SRC_ALPHA
GL_RGBA = _gl_core.GL_RGBA
GL_SRC_ALPHA = _gl_core.GL_SRC_ALPHA
GL_TEXTURE_2D = _gl_core.GL_TEXTURE_2D
GL_TEXTURE_MAG_FILTER = _gl_core.GL_TEXTURE_MAG_FILTER
GL_TEXTURE_MIN_FILTER = _gl_core.GL_TEXTURE_MIN_FILTER
GL_TEXTURE_WRAP_S = _gl_core.GL_TEXTURE_WRAP_S
GL_TEXTURE_WRAP_T = _gl_core.GL_TEXTURE_WRAP_T
GL_TRIANGLES = _gl_core.GL_TRIANGLES
GL_UNSIGNED_BYTE = _gl_core.GL_UNSIGNED_BYTE

_HAS_GL1 = False
if not IS_ANDROID:
    try:
        from OpenGL.GL import (
            GL_AMBIENT,
            GL_AMBIENT_AND_DIFFUSE,
            GL_COLOR_ARRAY,
            GL_COLOR_MATERIAL,
            GL_COMPILE,
            GL_DIFFUSE,
            GL_FLAT,
            GL_FLOAT,
            GL_FOG,
            GL_FOG_COLOR,
            GL_FOG_END,
            GL_FOG_MODE,
            GL_FOG_START,
            GL_FRONT_AND_BACK,
            GL_LIGHT0,
            GL_LIGHTING,
            GL_LIGHT_MODEL_AMBIENT,
            GL_LINEAR,
            GL_MODELVIEW,
            GL_MODELVIEW_MATRIX,
            GL_NORMAL_ARRAY,
            GL_NORMALIZE,
            GL_POSITION,
            GL_PROJECTION,
            GL_PROJECTION_MATRIX,
            GL_QUADS,
            GL_SMOOTH,
            GL_VERTEX_ARRAY,
            GL_VIEWPORT,
            glBegin,
            glCallList,
            glColor3f,
            glColor4f,
            glColorMaterial,
            glColorPointer,
            glDeleteLists,
            glDisableClientState,
            glDrawArrays,
            glEnableClientState,
            glEnd,
            glEndList,
            glFogf,
            glFogfv,
            glFogi,
            glGenLists,
            glGetDoublev,
            glGetIntegerv,
            glLightfv,
            glLightModelfv,
            glLineWidth,
            glLoadIdentity,
            glMatrixMode,
            glNewList,
            glNormal3f,
            glNormalPointer,
            glOrtho,
            glPopMatrix,
            glPushMatrix,
            glRotatef,
            glScalef,
            glShadeModel,
            glTexCoord2f,
            glTranslatef,
            glVertex3f,
            glVertexPointer,
        )
        from OpenGL.GLU import gluLookAt, gluPerspective, gluProject
        _HAS_GL1 = True
    except Exception:
        _HAS_GL1 = False

from car import DriftCar
from glb_loader import DecimatedMesh, GLBCarAsset, load_glb_car
from porsche_loader import PorscheAsset, load_porsche_asset
from track import RaceTrack, TRACK_CATALOG


class _DrawSink:
    """Routes procedural geometry emission to either GLES2 MeshRecorder or legacy GL 1.1."""

    def __init__(self, rec: MeshRecorder | None = None) -> None:
        self.rec = rec

    def begin_tris(self) -> None:
        if self.rec is not None:
            self.rec.begin("TRIANGLES")
        else:
            glBegin(GL_TRIANGLES)

    def begin_quads(self) -> None:
        if self.rec is not None:
            self.rec.begin("QUADS")
        else:
            glBegin(GL_QUADS)

    def begin_lines(self) -> None:
        if self.rec is not None:
            self.rec.begin("LINES")
        else:
            glBegin(GL_LINES)

    def end(self) -> None:
        if self.rec is not None:
            self.rec.end()
        else:
            glEnd()

    def color(self, r: float, g: float, b: float, a: float = 1.0) -> None:
        if self.rec is not None:
            self.rec.color(r, g, b, a)
        elif a >= 0.999:
            glColor3f(r, g, b)
        else:
            glColor4f(r, g, b, a)

    def normal(self, nx: float, ny: float, nz: float) -> None:
        if self.rec is not None:
            self.rec.normal(nx, ny, nz)
        else:
            glNormal3f(nx, ny, nz)

    def vertex(self, x: float, y: float, z: float) -> None:
        if self.rec is not None:
            self.rec.vertex(x, y, z)
        else:
            glVertex3f(x, y, z)

    def push(self) -> None:
        if self.rec is not None:
            self.rec.push()
        else:
            glPushMatrix()

    def pop(self) -> None:
        if self.rec is not None:
            self.rec.pop()
        else:
            glPopMatrix()

    def translate(self, x: float, y: float, z: float) -> None:
        if self.rec is not None:
            self.rec.translate(x, y, z)
        else:
            glTranslatef(x, y, z)

    def rotate(self, deg: float, ax: float, ay: float, az: float) -> None:
        if self.rec is not None:
            self.rec.rotate(deg, ax, ay, az)
        else:
            glRotatef(deg, ax, ay, az)

    def scale(self, sx: float, sy: float, sz: float) -> None:
        if self.rec is not None:
            self.rec.scale(sx, sy, sz)
        else:
            glScalef(sx, sy, sz)

    def lighting(self, on: bool) -> None:
        if self.rec is not None:
            self.rec.set_lighting(on)
        elif on:
            glEnable(GL_LIGHTING)
        else:
            glDisable(GL_LIGHTING)

    def cull(self, mode: int | None) -> None:
        if self.rec is not None:
            self.rec.set_cull(mode)
        elif mode is None:
            glDisable(GL_CULL_FACE)
        else:
            glEnable(GL_CULL_FACE)
            glCullFace(mode)

    def emit_arrays(self, verts: np.ndarray, norms: np.ndarray, cols: np.ndarray) -> None:
        if self.rec is not None:
            self.rec.emit_triangle_arrays(verts, norms, cols)
        elif len(verts) > 0:
            glEnableClientState(GL_VERTEX_ARRAY)
            glEnableClientState(GL_NORMAL_ARRAY)
            glEnableClientState(GL_COLOR_ARRAY)
            glVertexPointer(3, GL_FLOAT, 0, verts)
            glNormalPointer(GL_FLOAT, 0, norms)
            glColorPointer(3, GL_FLOAT, 0, cols)
            glDrawArrays(GL_TRIANGLES, 0, len(verts))
            glDisableClientState(GL_COLOR_ARRAY)
            glDisableClientState(GL_NORMAL_ARRAY)
            glDisableClientState(GL_VERTEX_ARRAY)


_GL1_SINK = _DrawSink(None)


def _tri_normal(a: Tuple[float, float, float], b: Tuple[float, float, float], c: Tuple[float, float, float]) -> Tuple[float, float, float]:
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-6:
        return (0.0, 1.0, 0.0)
    return (nx / length, ny / length, nz / length)


def _draw_quad_ccw(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
    p3: Tuple[float, float, float],
    sink: _DrawSink = _GL1_SINK,
) -> None:
    sink.normal(*_tri_normal(p0, p1, p2))
    sink.vertex(*p0); sink.vertex(*p1); sink.vertex(*p2); sink.vertex(*p3)


def _draw_tapered_prism(
    xb0: float, xb1: float, yb: float, zb0: float, zb1: float,
    xt0: float, xt1: float, yt: float, zt0: float, zt1: float,
    inflate: float = 0.0,
    sink: _DrawSink = _GL1_SINK,
) -> None:
    """Draw a 6-sided tapered/sloped hexahedron with guaranteed outward CCW normals.
    x0 < x1 (left..right), zb0 < zb1 (back..front), yb < yt (bottom..top).
    """
    xlb, xrb = xb0 - inflate, xb1 + inflate
    xlt, xrt = xt0 - inflate, xt1 + inflate
    yl, yh = yb - inflate, yt + inflate
    zbb, zbf = zb0 - inflate, zb1 + inflate
    ztb, ztf = zt0 - inflate, zt1 + inflate

    b0 = (xlb, yl, zbb)
    b1 = (xrb, yl, zbb)
    b2 = (xrb, yl, zbf)
    b3 = (xlb, yl, zbf)

    t0 = (xlt, yh, ztb)
    t1 = (xrt, yh, ztb)
    t2 = (xrt, yh, ztf)
    t3 = (xlt, yh, ztf)

    sink.begin_quads()
    _draw_quad_ccw(b3, b2, t2, t3, sink)
    _draw_quad_ccw(b1, b0, t0, t1, sink)
    _draw_quad_ccw(b2, b1, t1, t2, sink)
    _draw_quad_ccw(b0, b3, t3, t0, sink)
    _draw_quad_ccw(t3, t2, t1, t0, sink)
    _draw_quad_ccw(b0, b1, b2, b3, sink)
    sink.end()


def _draw_box(w: float, h: float, d: float, sink: _DrawSink = _GL1_SINK) -> None:
    hw, hh, hd = w * 0.5, h * 0.5, d * 0.5
    sink.begin_quads()
    sink.normal(0, 0, 1);  sink.vertex(-hw, -hh, hd);  sink.vertex(hw, -hh, hd);  sink.vertex(hw, hh, hd);   sink.vertex(-hw, hh, hd)
    sink.normal(0, 0, -1); sink.vertex(hw, -hh, -hd);  sink.vertex(-hw, -hh, -hd); sink.vertex(-hw, hh, -hd); sink.vertex(hw, hh, -hd)
    sink.normal(1, 0, 0);  sink.vertex(hw, -hh, hd);   sink.vertex(hw, -hh, -hd); sink.vertex(hw, hh, -hd);  sink.vertex(hw, hh, hd)
    sink.normal(-1, 0, 0); sink.vertex(-hw, -hh, -hd); sink.vertex(-hw, -hh, hd); sink.vertex(-hw, hh, hd);  sink.vertex(-hw, hh, -hd)
    sink.normal(0, 1, 0);  sink.vertex(-hw, hh, hd);   sink.vertex(hw, hh, hd);   sink.vertex(hw, hh, -hd);  sink.vertex(-hw, hh, -hd)
    sink.normal(0, -1, 0); sink.vertex(-hw, -hh, -hd); sink.vertex(hw, -hh, -hd); sink.vertex(hw, -hh, hd);  sink.vertex(-hw, -hh, hd)
    sink.end()


def _draw_cone(radius: float, height: float, sides: int = 6, sink: _DrawSink = _GL1_SINK) -> None:
    apex = (0.0, height, 0.0)
    ring = [
        (radius * math.cos(2.0 * math.pi * i / sides), 0.0, radius * math.sin(2.0 * math.pi * i / sides))
        for i in range(sides)
    ]
    sink.begin_tris()
    for i in range(sides):
        p1 = ring[i]
        p2 = ring[(i + 1) % sides]
        sink.normal(*_tri_normal(p2, p1, apex))
        sink.vertex(*p2); sink.vertex(*p1); sink.vertex(*apex)
        sink.normal(0.0, -1.0, 0.0)
        sink.vertex(0.0, 0.0, 0.0); sink.vertex(*p1); sink.vertex(*p2)
    sink.end()


def _draw_cylinder_x(radius: float, width: float, sides: int = 12, sink: _DrawSink = _GL1_SINK) -> None:
    hw = width * 0.5
    sink.begin_quads()
    for i in range(sides):
        a0 = 2.0 * math.pi * i / sides
        a1 = 2.0 * math.pi * ((i + 1) % sides) / sides
        y0, z0 = radius * math.cos(a0), radius * math.sin(a0)
        y1, z1 = radius * math.cos(a1), radius * math.sin(a1)
        sink.normal(0.0, math.cos((a0 + a1) * 0.5), math.sin((a0 + a1) * 0.5))
        sink.vertex(-hw, y0, z0); sink.vertex(hw, y0, z0); sink.vertex(hw, y1, z1); sink.vertex(-hw, y1, z1)
    sink.end()
    sink.begin_tris()
    for i in range(sides):
        a0 = 2.0 * math.pi * i / sides
        a1 = 2.0 * math.pi * ((i + 1) % sides) / sides
        y0, z0 = radius * math.cos(a0), radius * math.sin(a0)
        y1, z1 = radius * math.cos(a1), radius * math.sin(a1)
        sink.normal(1.0, 0.0, 0.0);  sink.vertex(hw, 0.0, 0.0);  sink.vertex(hw, y1, z1);  sink.vertex(hw, y0, z0)
        sink.normal(-1.0, 0.0, 0.0); sink.vertex(-hw, 0.0, 0.0); sink.vertex(-hw, y0, z0); sink.vertex(-hw, y1, z1)
    sink.end()


def _draw_smoke_puff(sink: _DrawSink = _GL1_SINK) -> None:
    """Draw a chunky 8-sided low-poly puff cloud for FR Legends cartoon smoke."""
    r = 0.55
    top = (0.0, r * 0.85, 0.0)
    bot = (0.0, -r * 0.70, 0.0)
    sides = 7
    ring = [(r * math.cos(2.0 * math.pi * i / sides), 0.0, r * math.sin(2.0 * math.pi * i / sides)) for i in range(sides)]
    sink.begin_tris()
    for i in range(sides):
        p1 = ring[i]
        p2 = ring[(i + 1) % sides]
        sink.normal(*_tri_normal(p2, p1, top))
        sink.vertex(*p2); sink.vertex(*p1); sink.vertex(*top)
        sink.normal(*_tri_normal(p1, p2, bot))
        sink.vertex(*p1); sink.vertex(*p2); sink.vertex(*bot)
    sink.end()


def _draw_ellipsoid(rx: float, ry: float, rz: float, stacks: int = 6, slices: int = 12, sink: _DrawSink = _GL1_SINK) -> None:
    """Draw a smooth faceted ellipsoid centered at origin with outward normals."""
    for i in range(stacks):
        phi0 = -math.pi * 0.5 + math.pi * i / stacks
        phi1 = -math.pi * 0.5 + math.pi * (i + 1) / stacks
        y0, r0 = ry * math.sin(phi0), math.cos(phi0)
        y1, r1 = ry * math.sin(phi1), math.cos(phi1)
        sink.begin_quads()
        for j in range(slices):
            th0 = 2.0 * math.pi * j / slices
            th1 = 2.0 * math.pi * ((j + 1) % slices) / slices
            p00 = (rx * r0 * math.cos(th0), y0, rz * r0 * math.sin(th0))
            p10 = (rx * r0 * math.cos(th1), y0, rz * r0 * math.sin(th1))
            p11 = (rx * r1 * math.cos(th1), y1, rz * r1 * math.sin(th1))
            p01 = (rx * r1 * math.cos(th0), y1, rz * r1 * math.sin(th0))
            _draw_quad_ccw(p10, p00, p01, p11, sink)
        sink.end()


class GameRenderer:
    """FR Legends cel-shaded 3D renderer with Night/Sunset/Day modes, neon underglow & Garage."""

    CAMERA_MODES = ("DRIFT CAM", "CHASE", "HOOD", "CINEMATIC")
    ENV_MODES = ("NIGHT", "SUNSET", "DAY")
    HUD_W = 1024
    HUD_H = 512

    def __init__(self, track: RaceTrack, width: int = 1024, height: int = 576) -> None:
        self.track = track
        self.width = width
        self.height = height
        self.camera_mode_idx = 0
        self.env_mode_idx = 0  # Starts in epic NIGHT DRIFT mode!

        self.cam_pos = np.array([0.0, 5.0, -12.0], dtype=np.float32)
        self.cam_look = np.array([0.0, 1.2, 10.0], dtype=np.float32)
        self.cam_fov = 62.0
        self.cam_roll_deg = 0.0

        rng_stars = random.Random(99)
        self._stars = [
            (rng_stars.uniform(-220.0, 220.0), rng_stars.uniform(35.0, 140.0), rng_stars.uniform(-220.0, 220.0))
            for _ in range(70)
        ]

        self.world_list: object = None
        self.puff_list: object = None
        self.driver_list: object = None
        self._unit_box_mesh: VBOMesh | None = None
        self._unit_cone_mesh: VBOMesh | None = None
        self._unit_sphere_mesh: VBOMesh | None = None
        self.car_lists: Dict[Tuple, object] = {}
        self.wheel_lists: Dict[Tuple[float, float, float], object] = {}
        self.glb_assets: Dict[str, GLBCarAsset] = {}
        self.glb_lists: Dict[Tuple, Tuple[object, object, object]] = {}
        self.porsche_asset: PorscheAsset | None = None
        self.porsche_lists: Dict[Tuple, Tuple[object, object]] = {}
        self.use_gles2: bool = False
        self.gles2: GLES2Backend | None = None
        self._last_mv: np.ndarray | None = None
        self._last_pj: np.ndarray | None = None
        self._cars_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "cars")
        if not os.path.exists(self._cars_dir):
            self._cars_dir = os.path.join(os.getcwd(), "assets", "cars")
        self._cache_dir = os.path.join(self._cars_dir, "cache")

        self.hud_tex: int | None = None
        self.hud_surface = pygame.Surface((self.HUD_W, self.HUD_H), pygame.SRCALPHA)
        self._frame_counter = 0
        self._last_hud_state = ""
        self._cached_labels: List[Tuple[str, int, int]] = []

        # Clickable UI rects in HUD space (1024x512)
        self.menu_buttons: List[Tuple[str, pygame.Rect]] = []
        self.garage_buttons: List[Tuple[str, pygame.Rect]] = []
        self.track_buttons: List[Tuple[str, pygame.Rect]] = []
        self.mp_buttons: List[Tuple[str, pygame.Rect]] = []
        self.touch_rects: Dict[str, pygame.Rect] = {
            "LEFT":  pygame.Rect(18, self.HUD_H - 148, 76, 62),
            "RIGHT": pygame.Rect(104, self.HUD_H - 148, 76, 62),
            "DRIFT": pygame.Rect(self.HUD_W - 256, self.HUD_H - 120, 74, 62),
            "NITRO": pygame.Rect(self.HUD_W - 174, self.HUD_H - 188, 74, 56),
            "BRAKE": pygame.Rect(self.HUD_W - 174, self.HUD_H - 120, 74, 62),
            "GAS":   pygame.Rect(self.HUD_W - 92, self.HUD_H - 154, 76, 96),
            "CAM":   pygame.Rect(244, 14, 72, 28),
            "SKY":   pygame.Rect(324, 14, 72, 28),
            "PAUSE": pygame.Rect(self.HUD_W - 224, 14, 72, 28),
        }

        pygame.font.init()

        def make_font(name: str, size: int, bold: bool = False) -> pygame.font.Font:
            if not IS_ANDROID:
                try:
                    return pygame.font.SysFont(name, size, bold=bold)
                except Exception:
                    pass
            try:
                return pygame.font.Font(None, int(size * 1.15))
            except Exception:
                return pygame.font.SysFont(None, size)

        self.font_title = make_font("impact", 64)
        self.font_huge = make_font("segoeui", 44, bold=True)
        self.font_large = make_font("segoeui", 26, bold=True)
        self.font_med = make_font("segoeui", 18, bold=True)
        self.font_small = make_font("segoeui", 13, bold=True)
        self.font_mono = make_font("consolas", 17, bold=True)

        self._update_map_bounds()

        self._init_gl()
        self._compile_world()
        self._compile_shared_meshes()

    def _update_map_bounds(self) -> None:
        pts = self.track.positions_array
        self.map_min_x = float(np.min(pts[:, 0])) - 18.0
        self.map_max_x = float(np.max(pts[:, 0])) + 18.0
        self.map_min_z = float(np.min(pts[:, 2])) - 18.0
        self.map_max_z = float(np.max(pts[:, 2])) + 18.0

    def set_track(self, track: RaceTrack) -> None:
        self.track = track
        self._update_map_bounds()
        self._compile_world()

    def _init_gl(self) -> None:
        glViewport(0, 0, self.width, self.height)
        glClearColor(0.50, 0.77, 0.96, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)

        major, minor, is_es = detect_gl_version()
        force_gl1 = os.environ.get("FR_FORCE_GL1") == "1"
        want_gles2 = IS_ANDROID or ((not force_gl1) and major >= 2)
        if want_gles2:
            try:
                self.gles2 = GLES2Backend(is_es=IS_ANDROID or is_es)
                self.use_gles2 = True
            except Exception:
                self.gles2 = None
                self.use_gles2 = False

        if not self.use_gles2:
            if not _HAS_GL1:
                raise RuntimeError("No usable OpenGL ES 2.0 or OpenGL 1.1 backend available")
            glEnable(GL_NORMALIZE)
            glShadeModel(GL_FLAT)
            glEnable(GL_LIGHTING)
            glEnable(GL_LIGHT0)
            glEnable(GL_COLOR_MATERIAL)
            glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
            glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (0.58, 0.60, 0.64, 1.0))
            glLightfv(GL_LIGHT0, GL_AMBIENT, (0.30, 0.30, 0.30, 1.0))
            glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.98, 0.96, 0.92, 1.0))

            glEnable(GL_FOG)
            glFogi(GL_FOG_MODE, GL_LINEAR)
            glFogfv(GL_FOG_COLOR, (0.68, 0.84, 0.96, 1.0))
            glFogf(GL_FOG_START, 160.0)
            glFogf(GL_FOG_END, 390.0)

        tex = glGenTextures(1)
        self.hud_tex = int(tex[0]) if hasattr(tex, "__len__") else int(tex)
        glBindTexture(GL_TEXTURE_2D, self.hud_tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        if self.use_gles2:
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        empty = pygame.image.tobytes(self.hud_surface, "RGBA", False)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, self.HUD_W, self.HUD_H, 0, GL_RGBA, GL_UNSIGNED_BYTE, empty)

    def resize(self, width: int, height: int) -> None:
        self.width = max(320, width)
        self.height = max(240, height)
        glViewport(0, 0, self.width, self.height)

    def cycle_camera(self) -> str:
        self.camera_mode_idx = (self.camera_mode_idx + 1) % len(self.CAMERA_MODES)
        return self.CAMERA_MODES[self.camera_mode_idx]

    def cycle_env(self) -> str:
        self.env_mode_idx = (self.env_mode_idx + 1) % len(self.ENV_MODES)
        return self.ENV_MODES[self.env_mode_idx]

    def reset_camera(self, car: DriftCar) -> None:
        fwd = car.forward_vec
        self.cam_pos = car.pos - fwd * 8.4 + np.array([0.0, 3.5, 0.0], dtype=np.float32)
        self.cam_look = car.pos + fwd * 7.0 + np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def _begin_mesh_build(self) -> Tuple[_DrawSink, int]:
        if self.use_gles2:
            return _DrawSink(MeshRecorder()), 0
        lst = glGenLists(1)
        glNewList(lst, GL_COMPILE)
        return _GL1_SINK, lst

    def _end_mesh_build(self, sink: _DrawSink, lst: int) -> object:
        if sink.rec is not None:
            return sink.rec.finish()
        glEndList()
        return lst

    def _compile_shared_meshes(self) -> None:
        sink, lst = self._begin_mesh_build()
        _draw_smoke_puff(sink)
        self.puff_list = self._end_mesh_build(sink, lst)

        if self.use_gles2:
            for attr, fn in (
                ("_unit_box_mesh", lambda s: (s.lighting(False), s.color(1.0, 1.0, 1.0), _draw_box(1.0, 1.0, 1.0, s))),
                ("_unit_cone_mesh", lambda s: (s.lighting(False), s.color(1.0, 1.0, 1.0), _draw_cone(1.0, 1.0, sides=5, sink=s))),
                ("_unit_sphere_mesh", lambda s: (s.lighting(False), s.color(1.0, 1.0, 1.0), _draw_ellipsoid(1.0, 1.0, 1.0, stacks=5, slices=10, sink=s))),
            ):
                s2, _ = self._begin_mesh_build()
                fn(s2)
                setattr(self, attr, self._end_mesh_build(s2, 0))

        # Rounded White-Helmeted FR Legends Driver standing figure for Main Menu!
        sink, lst = self._begin_mesh_build()
        for is_outline in (True, False):
            if is_outline:
                sink.lighting(False)
                sink.cull(GL_FRONT)
                sink.color(0.06, 0.06, 0.08)
                inf = 0.035
            else:
                sink.cull(GL_BACK)
                sink.lighting(True)
                sink.color(0.96, 0.96, 0.98)
                inf = 0.0
            _draw_tapered_prism(-0.17, -0.03, 0.0, -0.09, 0.09, -0.15, -0.03, 0.74, -0.08, 0.08, inf, sink)
            _draw_tapered_prism(0.03, 0.17, 0.0, -0.09, 0.09, 0.03, 0.15, 0.74, -0.08, 0.08, inf, sink)
            _draw_tapered_prism(-0.18, 0.18, 0.74, -0.11, 0.11, -0.22, 0.22, 1.34, -0.12, 0.12, inf, sink)
            sink.push()
            sink.translate(0.0, 1.62, 0.02)
            _draw_ellipsoid(0.24 + inf, 0.25 + inf, 0.27 + inf, stacks=6, slices=12, sink=sink)
            sink.pop()
        sink.lighting(False)
        sink.color(0.08, 0.09, 0.12)
        sink.push()
        sink.translate(0.0, 1.62, 0.14)
        _draw_ellipsoid(0.21, 0.10, 0.18, stacks=4, slices=10, sink=sink)
        sink.pop()
        sink.lighting(True)
        self.driver_list = self._end_mesh_build(sink, lst)

    def _get_wheel_list(self, rim_color: Tuple[float, float, float]) -> object:
        key = tuple(round(c, 2) for c in rim_color)
        if key in self.wheel_lists:
            return self.wheel_lists[key]
        sink, lst = self._begin_mesh_build()
        sink.color(0.11, 0.11, 0.13)
        _draw_cylinder_x(0.37, 0.34, sides=14, sink=sink)
        sink.color(0.88, 0.92, 0.96)
        _draw_cylinder_x(0.30, 0.35, sides=14, sink=sink)
        sink.color(0.14, 0.15, 0.18)
        _draw_cylinder_x(0.25, 0.36, sides=14, sink=sink)

        sink.color(*rim_color)
        for i in range(5):
            sink.push()
            sink.rotate(i * 72.0, 1, 0, 0)
            sink.translate(0.0, 0.105, 0.0)
            _draw_box(0.34, 0.19, 0.055, sink=sink)
            sink.pop()
        _draw_cylinder_x(0.075, 0.365, sides=8, sink=sink)
        sink.color(0.16, 0.16, 0.18)
        _draw_cylinder_x(0.035, 0.37, sides=6, sink=sink)
        res = self._end_mesh_build(sink, lst)
        self.wheel_lists[key] = res
        return res

    def _get_car_list(self, car: DriftCar) -> object:
        key = (
            car.car_model,
            tuple(round(c, 2) for c in car.body_color),
            tuple(round(c, 2) for c in car.accent_color),
            tuple(round(c, 2) for c in car.stripe_color),
            car.wing_style,
        )
        if key in self.car_lists:
            return self.car_lists[key]

        sink, lst = self._begin_mesh_build()
        m = car.car_model

        def emit_body(is_outline: bool) -> None:
            inf = 0.045 if is_outline else 0.0
            body_col = (0.06, 0.06, 0.08) if is_outline else car.body_color
            glass_col = (0.06, 0.06, 0.08) if is_outline else (0.18, 0.26, 0.34)
            sink.color(*body_col)

            if m == "HURACAN":
                _draw_tapered_prism(-0.96, 0.96, 0.02, 1.40, 2.15, -0.88, 0.88, 0.34, 1.40, 2.02, inf, sink)
                _draw_tapered_prism(-1.00, 1.00, 0.03, -1.96, 1.44, -0.94, 0.94, 0.44, -1.92, 1.44, inf, sink)
                sink.color(*glass_col)
                _draw_tapered_prism(-0.84, 0.84, 0.42, -0.96, 1.06, -0.66, 0.66, 0.84, -0.58, 0.36, inf, sink)
                sink.color(*body_col)
                _draw_tapered_prism(-0.68, 0.68, 0.82, -0.60, 0.38, -0.63, 0.63, 0.87, -0.56, 0.34, inf, sink)
                for sx0, sx1 in ((-1.05, -0.94), (0.94, 1.05)):
                    _draw_tapered_prism(sx0, sx1, 0.14, -1.35, -0.35, sx0 + 0.02, sx1 - 0.02, 0.44, -1.30, -0.35, inf, sink)
            elif m == "RWB911":
                _draw_tapered_prism(-0.96, 0.96, 0.03, -1.90, 1.98, -0.90, 0.90, 0.44, -1.86, 1.82, inf, sink)
                _draw_tapered_prism(-0.84, 0.84, 0.32, 0.80, 1.94, -0.80, 0.80, 0.50, 0.80, 1.56, inf, sink)
                for sx0, sx1 in ((-1.10, -0.92), (0.92, 1.10)):
                    _draw_tapered_prism(sx0, sx1, 0.06, -1.72, -0.58, sx0 + 0.04, sx1 - 0.04, 0.52, -1.66, -0.66, inf, sink)
                    _draw_tapered_prism(sx0 + 0.04, sx1 - 0.04, 0.08, 0.66, 1.62, sx0 + 0.06, sx1 - 0.06, 0.48, 0.72, 1.54, inf, sink)
                sink.color(*glass_col)
                _draw_tapered_prism(-0.80, 0.80, 0.48, -1.58, 0.80, -0.62, 0.62, 0.96, -0.78, 0.22, inf, sink)
                sink.color(*body_col)
                _draw_tapered_prism(-0.64, 0.64, 0.94, -0.80, 0.24, -0.58, 0.58, 1.00, -0.72, 0.16, inf, sink)
            elif m == "E30WAGON":
                _draw_tapered_prism(-0.94, 0.94, 0.03, -1.96, 1.98, -0.90, 0.90, 0.52, -1.94, 1.92, inf, sink)
                sink.color(*glass_col)
                _draw_tapered_prism(-0.84, 0.84, 0.50, -1.86, 0.76, -0.72, 0.72, 1.02, -1.76, 0.28, inf, sink)
                sink.color(*body_col)
                _draw_tapered_prism(-0.74, 0.74, 0.99, -1.78, 0.30, -0.70, 0.70, 1.06, -1.74, 0.26, inf, sink)
            else:
                _draw_tapered_prism(-0.92, 0.92, 0.01, 1.88, 2.12, -0.90, 0.90, 0.09, 1.86, 2.08, inf, sink)
                _draw_tapered_prism(-0.94, 0.94, 0.06, 1.50, 2.06, -0.88, 0.88, 0.40, 1.50, 1.98, inf, sink)
                _draw_tapered_prism(-0.98, 0.98, 0.03, -1.65, 1.54, -0.90, 0.90, 0.50, -1.62, 1.54, inf, sink)
                _draw_tapered_prism(-0.94, 0.94, 0.08, -2.02, -1.62, -0.88, 0.88, 0.52, -1.96, -1.62, inf, sink)
                _draw_tapered_prism(-0.86, 0.86, 0.36, 1.24, 1.96, -0.84, 0.84, 0.47, 1.24, 1.84, inf, sink)
                _draw_tapered_prism(-0.88, 0.88, 0.44, 0.66, 1.26, -0.84, 0.84, 0.55, 0.66, 1.24, inf, sink)
                for sx0, sx1 in ((-1.04, -0.92), (0.92, 1.04)):
                    _draw_tapered_prism(sx0, sx1, 0.25, 0.72, 1.62, sx0 + 0.03, sx1 - 0.03, 0.48, 0.78, 1.54, inf, sink)
                    _draw_tapered_prism(sx0, sx1, 0.25, -1.62, -0.72, sx0 + 0.03, sx1 - 0.03, 0.50, -1.56, -0.78, inf, sink)
                sink.color(*glass_col)
                if m == "S13":
                    _draw_tapered_prism(-0.82, 0.82, 0.50, -1.24, 0.72, -0.68, 0.68, 0.98, -0.90, 0.20, inf, sink)
                    sink.color(*body_col)
                    _draw_tapered_prism(-0.70, 0.70, 0.96, -0.92, 0.22, -0.66, 0.66, 1.02, -0.88, 0.18, inf, sink)
                else:
                    _draw_tapered_prism(-0.82, 0.82, 0.50, -1.48, 0.74, -0.66, 0.66, 0.96, -0.82, 0.16, inf, sink)
                    sink.color(*body_col)
                    _draw_tapered_prism(-0.68, 0.68, 0.94, -0.84, 0.18, -0.63, 0.63, 1.01, -0.78, 0.12, inf, sink)

            for mx0, mx1 in ((-0.98, -0.84), (0.84, 0.98)):
                _draw_tapered_prism(mx0, mx1, 0.52, 0.44, 0.58, mx0, mx1, 0.60, 0.46, 0.56, inf * 0.5, sink)

            if m == "SUPRA" and car.wing_style != "NONE":
                sink.color(*body_col)
                _draw_tapered_prism(-0.92, 0.92, 0.80, -1.94, -1.64, -0.88, 0.88, 0.88, -1.96, -1.66, inf, sink)
                for sx0, sx1 in ((-0.92, -0.80), (0.80, 0.92)):
                    _draw_tapered_prism(sx0, sx1, 0.50, -1.90, -1.62, sx0, sx1, 0.84, -1.92, -1.66, inf, sink)
            elif m == "RWB911" and car.wing_style != "NONE":
                sink.color(*body_col)
                _draw_tapered_prism(-0.86, 0.86, 0.50, -1.94, -1.48, -0.82, 0.82, 0.68, -2.00, -1.62, inf, sink)
                sink.color(*((0.06, 0.06, 0.08) if is_outline else car.accent_color))
                _draw_tapered_prism(-0.98, 0.98, 0.86, -1.96, -1.64, -1.00, 1.00, 0.92, -1.98, -1.66, inf, sink)
                for sx in (-0.58, 0.58):
                    _draw_tapered_prism(sx - 0.05, sx + 0.05, 0.64, -1.86, -1.70, sx - 0.04, sx + 0.04, 0.88, -1.88, -1.72, inf, sink)
            elif car.wing_style == "GT":
                sink.color(*((0.06, 0.06, 0.08) if is_outline else car.accent_color))
                _draw_tapered_prism(-1.02, 1.02, 0.86, -1.96, -1.58, -1.04, 1.04, 0.93, -1.98, -1.60, inf, sink)
                for sx in (-0.64, 0.64):
                    _draw_tapered_prism(sx - 0.05, sx + 0.05, 0.48, -1.84, -1.66, sx - 0.04, sx + 0.04, 0.88, -1.86, -1.68, inf, sink)
            elif car.wing_style == "DUCKTAIL":
                sink.color(*body_col)
                _draw_tapered_prism(-0.88, 0.88, 0.48, -1.94, -1.55, -0.84, 0.84, 0.74, -2.02, -1.78, inf, sink)

            if not is_outline:
                if m == "HURACAN":
                    sink.color(*car.accent_color)
                    _draw_tapered_prism(-0.56, 0.56, 0.34, 1.06, 1.88, -0.52, 0.52, 0.42, 1.06, 1.80, 0.0, sink)
                    _draw_tapered_prism(-0.54, 0.54, 0.45, -1.80, -0.96, -0.50, 0.50, 0.49, -1.76, -0.98, 0.0, sink)
                else:
                    sink.color(0.08, 0.09, 0.11)
                    _draw_tapered_prism(-0.56, 0.56, 0.09, 2.00, 2.07, -0.52, 0.52, 0.30, 1.96, 2.03, 0.0, sink)
                    sink.color(0.46, 0.50, 0.56)
                    _draw_tapered_prism(-0.46, 0.46, 0.11, 2.03, 2.07, -0.44, 0.44, 0.28, 1.99, 2.03, 0.0, sink)
                    sink.color(0.16, 0.18, 0.22)
                    _draw_tapered_prism(-0.46, 0.46, 0.18, 2.04, 2.08, -0.45, 0.45, 0.21, 2.01, 2.05, 0.0, sink)

                sink.color(0.95, 0.96, 0.98)
                _draw_tapered_prism(-0.62, 0.62, 0.76 if m == "HURACAN" else 0.83, 0.27, 0.35, -0.60, 0.60, 0.83 if m == "HURACAN" else 0.92, 0.18, 0.24, 0.0, sink)

                sink.color(*car.stripe_color)
                if m == "S13":
                    _draw_tapered_prism(-0.34, 0.34, 0.46, 0.68, 1.86, -0.34, 0.34, 0.57, 0.68, 1.80, 0.0, sink)
                    _draw_tapered_prism(-0.99, 0.99, 0.16, -1.40, 1.10, -0.98, 0.98, 0.26, -1.36, 1.06, 0.0, sink)
                else:
                    _draw_tapered_prism(-0.99, 0.99, 0.15, -1.45, 1.15, -0.98, 0.98, 0.24, -1.40, 1.10, 0.0, sink)

                if car.accent_color != car.body_color and m not in ("HURACAN", "S13"):
                    sink.color(*car.accent_color)
                    _draw_tapered_prism(-0.54, 0.54, 0.46, 0.72, 1.66, -0.50, 0.50, 0.56, 0.72, 1.58, 0.0, sink)

                sink.color(0.95, 0.95, 0.98)
                sink.push()
                sink.translate(0.24, 0.66 if m == "HURACAN" else 0.74, -0.15 if m == "HURACAN" else -0.20)
                _draw_ellipsoid(0.14, 0.15, 0.16, stacks=4, slices=8, sink=sink)
                sink.pop()

        sink.lighting(False)
        sink.cull(GL_FRONT)
        emit_body(is_outline=True)
        sink.cull(GL_BACK)
        sink.lighting(True)

        emit_body(is_outline=False)

        sink.lighting(False)
        if m == "E30WAGON":
            for sx0, sx1 in ((-0.82, -0.64), (-0.58, -0.40), (0.40, 0.58), (0.64, 0.82)):
                sink.color(0.92, 0.95, 1.0)
                _draw_tapered_prism(sx0, sx1, 0.34, 1.93, 2.00, sx0, sx1, 0.46, 1.91, 1.98, 0.0, sink)
        elif m == "RWB911":
            for sx in (-0.64, 0.64):
                sink.color(0.92, 0.95, 1.0)
                sink.push()
                sink.translate(sx, 0.42, 1.78)
                _draw_ellipsoid(0.13, 0.11, 0.11, stacks=4, slices=8, sink=sink)
                sink.pop()
        else:
            hy = 0.25 if m == "HURACAN" else 0.34
            hz = 1.90 if m == "HURACAN" else 1.80
            for sx0, sx1 in ((-0.86, -0.46), (0.46, 0.86)):
                sink.color(0.88, 0.93, 0.98)
                _draw_tapered_prism(sx0, sx1, hy, hz, hz + 0.17, sx0, sx1, hy + 0.10, hz - 0.08, hz + 0.10, 0.0, sink)
        sink.lighting(True)

        res = self._end_mesh_build(sink, lst)
        self.car_lists[key] = res
        return res

    def _compile_world(self) -> None:
        if isinstance(self.world_list, VBOMesh):
            self.world_list.delete()
        elif isinstance(self.world_list, int):
            glDeleteLists(self.world_list, 1)

        sink, lst = self._begin_mesh_build()
        self._build_drift_park_ground(sink)
        self._build_track_tarmac(sink)
        self._build_barriers_clips_and_pads(sink)
        self._build_scenery_props(sink)
        self.world_list = self._end_mesh_build(sink, lst)

    def _build_drift_park_ground(self, sink: _DrawSink = _GL1_SINK) -> None:
        gx_min, gx_max = -200.0, 310.0
        gz_min, gz_max = -230.0, 220.0
        step = 24.0
        xs = np.arange(gx_min, gx_max + step, step)
        zs = np.arange(gz_min, gz_max + step, step)

        def terrain_info(x: float, z: float) -> Tuple[float, Tuple[float, float, float]]:
            dx = self.track.positions_array[:, 0] - x
            dz = self.track.positions_array[:, 2] - z
            d2 = dx * dx + dz * dz
            nearest = int(np.argmin(d2))
            dist = math.sqrt(float(d2[nearest]))
            track_y = float(self.track.points[nearest].pos[1])
            if self.track.theme in ("touge", "hills"):
                if dist < 18.0:
                    return track_y - 0.90, (0.30, 0.44, 0.24)
                rise = max(0.0, (dist - 18.0) * 0.16)
                return track_y - 0.8 + rise, (0.28, 0.48, 0.22)
            if dist < 24.0:
                return track_y - 0.85, (0.44, 0.46, 0.50)
            if dist < 44.0:
                rise = (dist - 24.0) * 0.24
                return track_y - 0.6 + rise, (0.72, 0.54, 0.32)
            return track_y + 4.2 + (dist - 44.0) * 0.06, (0.42, 0.66, 0.32)

        sink.begin_tris()
        for ix in range(len(xs) - 1):
            for iz in range(len(zs) - 1):
                x0, x1 = float(xs[ix]), float(xs[ix + 1])
                z0, z1 = float(zs[iz]), float(zs[iz + 1])
                y00, c00 = terrain_info(x0, z0)
                y10, _ = terrain_info(x1, z0)
                y01, _ = terrain_info(x0, z1)
                y11, c11 = terrain_info(x1, z1)
                p00, p10, p01, p11 = (x0, y00, z0), (x1, y10, z0), (x0, y01, z1), (x1, y11, z1)

                col = ((c00[0] + c11[0]) * 0.5, (c00[1] + c11[1]) * 0.5, (c00[2] + c11[2]) * 0.5)
                sink.color(*col)
                sink.normal(*_tri_normal(p00, p01, p11))
                sink.vertex(*p00); sink.vertex(*p01); sink.vertex(*p11)
                sink.color(col[0] * 0.96, col[1] * 0.96, col[2] * 0.96)
                sink.normal(*_tri_normal(p00, p11, p10))
                sink.vertex(*p00); sink.vertex(*p11); sink.vertex(*p10)
        sink.end()

        cx, cz = 65.0, -5.0
        for i in range(14):
            ang = 2.0 * math.pi * i / 14
            dist = 290.0 + (i % 3) * 28.0
            mx = cx + math.cos(ang) * dist
            mz = cz + math.sin(ang) * dist
            mh = 46.0 + (i * 17 % 26)
            mr = 40.0 + (i * 11 % 16)
            sink.push()
            sink.translate(mx, -2.0, mz)
            sink.rotate(i * 31.0, 0, 1, 0)
            sink.color(0.42, 0.56, 0.68) if i % 2 == 0 else sink.color(0.38, 0.52, 0.64)
            _draw_cone(mr, mh, sides=4, sink=sink)
            sink.pop()

    def _build_track_tarmac(self, sink: _DrawSink = _GL1_SINK) -> None:
        pts = self.track.points
        n = len(pts)
        rw = self.track.ROAD_HALF_WIDTH

        sink.begin_quads()
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            lift = np.array([0.0, 0.04, 0.0], dtype=np.float32)
            c0 = p0.pos + lift
            c1 = p1.pos + lift

            sink.color(0.45, 0.47, 0.51)
            sink.normal(float(p0.normal[0]), float(p0.normal[1]), float(p0.normal[2]))
            l0, r0 = c0 - p0.right * rw, c0 + p0.right * rw
            l1, r1 = c1 - p1.right * rw, c1 + p1.right * rw
            sink.vertex(*l0); sink.vertex(*l1); sink.vertex(*r1); sink.vertex(*r0)

            sink.color(0.36, 0.38, 0.42)
            for track_u in (-4.8, -4.1, 4.2, 4.9):
                sink.vertex(*(c0 + p0.right * (track_u - 0.16) + lift * 0.3))
                sink.vertex(*(c1 + p1.right * (track_u - 0.16) + lift * 0.3))
                sink.vertex(*(c1 + p1.right * (track_u + 0.16) + lift * 0.3))
                sink.vertex(*(c0 + p0.right * (track_u + 0.16) + lift * 0.3))

            sink.color(0.92, 0.93, 0.95)
            for edge_u in (-rw + 0.35, rw - 0.35):
                sink.vertex(*(c0 + p0.right * (edge_u - 0.15) + lift * 0.5))
                sink.vertex(*(c1 + p1.right * (edge_u - 0.15) + lift * 0.5))
                sink.vertex(*(c1 + p1.right * (edge_u + 0.15) + lift * 0.5))
                sink.vertex(*(c0 + p0.right * (edge_u + 0.15) + lift * 0.5))

            if (i % 4) < 2:
                sink.vertex(*(c0 - p0.right * 0.15 + lift * 0.5))
                sink.vertex(*(c1 - p1.right * 0.15 + lift * 0.5))
                sink.vertex(*(c1 + p1.right * 0.15 + lift * 0.5))
                sink.vertex(*(c0 + p0.right * 0.15 + lift * 0.5))

            if i == 0 or i == n - 1:
                tiles = 10
                for t_i in range(tiles):
                    u0 = -rw + (2.0 * rw * t_i) / tiles
                    u1 = -rw + (2.0 * rw * (t_i + 1)) / tiles
                    sink.color(0.96, 0.96, 0.96) if (t_i + i) % 2 == 0 else sink.color(0.12, 0.12, 0.14)
                    sink.vertex(*(c0 + p0.right * u0 + lift * 0.9))
                    sink.vertex(*(c1 + p1.right * u0 + lift * 0.9))
                    sink.vertex(*(c1 + p1.right * u1 + lift * 0.9))
                    sink.vertex(*(c0 + p0.right * u1 + lift * 0.9))
        sink.end()

    def _build_barriers_clips_and_pads(self, sink: _DrawSink = _GL1_SINK) -> None:
        pts = self.track.points
        n = len(pts)
        bo = self.track.BARRIER_OFFSET

        sponsor_cols = [(0.92, 0.80, 0.14), (0.14, 0.16, 0.20), (0.14, 0.52, 0.88), (0.88, 0.20, 0.24)]
        for i in range(0, n, 5):
            p0 = pts[i]
            p1 = pts[(i + 5) % n]
            yaw_deg = math.degrees(math.atan2(float(p0.tangent[0]), float(p0.tangent[2])))
            for side in (-1.0, 1.0):
                b0 = p0.pos + p0.right * (side * bo)
                b1 = p1.pos + p1.right * (side * bo)
                mid = (b0 + b1) * 0.5
                seg_len = float(np.linalg.norm(b1 - b0))

                sink.push()
                sink.translate(float(mid[0]), float(mid[1]) + 0.55, float(mid[2]))
                sink.rotate(yaw_deg, 0, 1, 0)
                if side < 0 and (i // 5) % 2 == 0:
                    sink.color(*sponsor_cols[(i // 10) % len(sponsor_cols)])
                    _draw_box(0.42, 1.35, seg_len + 0.25, sink=sink)
                else:
                    sink.color(0.78, 0.80, 0.84)
                    _draw_box(0.45, 1.05, seg_len + 0.20, sink=sink)
                sink.pop()

        for cz in self.track.clip_zones:
            cz_yaw = math.degrees(math.atan2(float(cz.forward[0]), float(cz.forward[2])))
            sink.push()
            sink.translate(float(cz.pos[0]), float(cz.pos[1]) + 0.05, float(cz.pos[2]))
            sink.rotate(cz_yaw, 0, 1, 0)
            sink.color(1.0, 0.84, 0.12)
            _draw_box(3.6, 0.04, 8.6, sink=sink)
            sink.color(0.32, 0.34, 0.38)
            sink.translate(0.0, 0.02, 0.0)
            _draw_box(2.5, 0.03, 7.5, sink=sink)
            sink.pop()

        for pad in self.track.boost_pads:
            pad_yaw = math.degrees(math.atan2(float(pad.forward[0]), float(pad.forward[2])))
            sink.push()
            sink.translate(float(pad.pos[0]), float(pad.pos[1]) + 0.06, float(pad.pos[2]))
            sink.rotate(pad_yaw, 0, 1, 0)
            sink.color(0.08, 0.84, 0.98)
            _draw_box(3.4, 0.05, 5.0, sink=sink)
            sink.translate(0.0, 0.03, 0.0)
            sink.color(1.0, 0.90, 0.22)
            _draw_box(1.9, 0.04, 3.4, sink=sink)
            sink.pop()

    def _build_scenery_props(self, sink: _DrawSink = _GL1_SINK) -> None:
        pine_cols = [(0.26, 0.42, 0.18), (0.22, 0.38, 0.16), (0.30, 0.46, 0.20)]

        sink.lighting(False)
        sink.color(0.62, 0.65, 0.68)
        if not self.use_gles2 and _HAS_GL1:
            glLineWidth(2.0)
        pts = self.track.points
        n = len(pts)
        bo_fence = self.track.BARRIER_OFFSET + 3.5
        sink.begin_lines()
        for i in range(0, n, 8):
            p0 = pts[i]
            p1 = pts[(i + 8) % n]
            f0 = p0.pos - p0.right * bo_fence
            f1 = p1.pos - p1.right * bo_fence
            sink.vertex(float(f0[0]), float(f0[1]), float(f0[2]))
            sink.vertex(float(f0[0]), float(f0[1]) + 2.4, float(f0[2]))
            sink.vertex(float(f0[0]), float(f0[1]) + 2.3, float(f0[2]))
            sink.vertex(float(f1[0]), float(f1[1]) + 2.3, float(f1[2]))
            sink.vertex(float(f0[0]), float(f0[1]) + 1.2, float(f0[2]))
            sink.vertex(float(f1[0]), float(f1[1]) + 1.2, float(f1[2]))
            sink.vertex(float(f0[0]), float(f0[1]) + 0.2, float(f0[2]))
            sink.vertex(float(f1[0]), float(f1[1]) + 2.2, float(f1[2]))
        sink.end()
        sink.lighting(True)

        for prop in self.track.props:
            sink.push()
            sink.translate(float(prop.pos[0]), float(prop.pos[1]), float(prop.pos[2]))
            sink.rotate(prop.yaw, 0, 1, 0)
            sink.scale(prop.scale, prop.scale, prop.scale)

            if prop.kind == "cone":
                sink.color(0.92, 0.22, 0.14)
                _draw_cone(0.40, 1.05, sides=6, sink=sink)
                sink.translate(0.0, 0.35, 0.0)
                sink.color(0.96, 0.96, 0.98)
                _draw_cone(0.28, 0.35, sides=6, sink=sink)

            elif prop.kind == "pine":
                sink.color(0.42, 0.28, 0.18)
                sink.push()
                sink.translate(0.0, 1.2, 0.0)
                _draw_box(0.50, 2.4, 0.50, sink=sink)
                sink.pop()
                sink.color(*pine_cols[prop.color_variant])
                for ly, rad, h in ((1.6, 2.5, 2.5), (2.9, 2.1, 2.4), (4.2, 1.6, 2.3), (5.4, 1.1, 2.0)):
                    sink.push()
                    sink.translate(0.0, ly, 0.0)
                    _draw_cone(rad, h, sides=7, sink=sink)
                    sink.pop()

            elif prop.kind == "bleacher":
                sink.color(0.28, 0.30, 0.36)
                for step_i in range(4):
                    sink.push()
                    sink.translate(step_i * 1.4, 0.7 + step_i * 0.9, 0.0)
                    _draw_box(1.5, 0.9, 22.0, sink=sink)
                    sink.pop()
                sink.color(0.94, 0.24, 0.28)
                sink.push()
                sink.translate(5.0, 5.2, 0.0)
                _draw_box(0.4, 1.2, 22.0, sink=sink)
                sink.pop()

            elif prop.kind == "lighttower":
                sink.color(0.68, 0.72, 0.76)
                sink.push()
                sink.translate(0.0, 8.5, 0.0)
                _draw_box(0.42, 17.0, 0.42, sink=sink)
                sink.translate(0.0, 8.5, 0.0)
                sink.color(0.96, 0.96, 0.98)
                _draw_box(2.8, 1.4, 0.6, sink=sink)
                sink.pop()

            sink.pop()

        if self.track.theme in ("touge", "hills", "ebisu"):
            sink.push()
            sink.translate(58.0, 8.0, 15.0)
            for tier in range(5):
                ty = tier * 3.4
                tw = 5.4 - tier * 0.7
                sink.push()
                sink.translate(0.0, ty + 1.4, 0.0)
                sink.color(0.76, 0.22, 0.18)
                _draw_box(tw * 0.65, 2.2, tw * 0.65, sink=sink)
                sink.translate(0.0, 1.4, 0.0)
                sink.color(0.18, 0.19, 0.22)
                _draw_cone(tw * 0.78, 1.5, sides=4, sink=sink)
                sink.pop()
            sink.pop()

    def _compile_decimated_mesh(
        self,
        mesh: DecimatedMesh,
        paint_override: Tuple[float, float, float] | None,
        cull_mode: int | None = GL_BACK,
    ) -> object:
        cols = mesh.colors.copy()
        if paint_override is not None and np.any(mesh.is_paint):
            cols[mesh.is_paint] = np.array(paint_override, dtype=np.float32)

        sink, lst = self._begin_mesh_build()
        sink.lighting(True)
        sink.cull(cull_mode)
        sink.emit_arrays(mesh.verts, mesh.norms, cols)
        return self._end_mesh_build(sink, lst)

    def _get_glb_car(self, car: DriftCar) -> Tuple[GLBCarAsset, Tuple[int, int, int]]:
        glb_name = car.car_model[4:]
        if glb_name not in self.glb_assets:
            glb_path = os.path.join(self._cars_dir, f"{glb_name}.glb")
            self.glb_assets[glb_name] = load_glb_car(glb_path, self._cache_dir)
        asset = self.glb_assets[glb_name]

        paint_override = None if car.use_stock_paint else tuple(round(c, 2) for c in car.body_color)
        key = (glb_name, paint_override)
        if key not in self.glb_lists:
            b_lst = self._compile_decimated_mesh(asset.body, paint_override, cull_mode=None)
            wf_lst = self._compile_decimated_mesh(asset.wheel_front, None, cull_mode=None)
            wr_lst = self._compile_decimated_mesh(asset.wheel_rear, None, cull_mode=None)
            self.glb_lists[key] = (b_lst, wf_lst, wr_lst)
        return asset, self.glb_lists[key]

    def _get_porsche_car(self, car: DriftCar) -> Tuple[PorscheAsset, int, int, dict]:
        if self.porsche_asset is None:
            obj_fallback = r"C:\Users\THIS\Downloads\Car+cgtrader+obj.obj"
            self.porsche_asset = load_porsche_asset(obj_fallback, self._cache_dir)
        pa = self.porsche_asset
        variant = car.car_model.split(":", 1)[1] if ":" in car.car_model else "930"

        # Variant tuning: (scale_x, scale_y, scale_z, y_lift, wheel_scale, camber_f, camber_r, extra_wing)
        specs = {
            "930":    (1.00, 1.00, 1.00,  0.00, 1.00, 2.0,  2.5, False),
            "RWB":    (1.13, 0.94, 1.00, -0.05, 1.02, 7.5, 10.0, True),
            "GT3":    (1.07, 0.96, 1.00, -0.03, 1.00, 4.0,  5.5, True),
            "GULF":   (1.06, 0.97, 1.00, -0.02, 1.00, 3.5,  4.5, False),
            "SAFARI": (1.02, 1.02, 1.00, +0.16, 1.12, 0.5,  0.5, False),
            "DRIFT":  (1.10, 0.93, 1.00, -0.05, 1.02, 8.5, 11.5, True),
        }
        sx, sy, sz, y_lift, ws, cf, cr, add_wing = specs.get(variant, specs["930"])

        paint_key = None if car.use_stock_paint else tuple(round(c, 2) for c in car.body_color)
        rim_key = None if car.use_stock_paint else tuple(round(c, 2) for c in car.rim_color)
        key = (variant, paint_key, rim_key, car.wing_style)

        if key not in self.porsche_lists:
            verts = pa.body_verts.copy()
            verts[:, 0] *= sx
            verts[:, 1] *= sy
            verts[:, 2] *= sz
            cols = pa.body_colors.copy()
            pmask = pa.body_is_paint

            # Default variant liveries (unless overridden in Garage)
            default_paint = {
                "930":    (0.88, 0.14, 0.14),
                "RWB":    (0.14, 0.68, 0.88),
                "GT3":    (0.52, 0.88, 0.14),
                "GULF":   (0.30, 0.72, 0.94),
                "SAFARI": (0.82, 0.72, 0.50),
                "DRIFT":  (0.94, 0.22, 0.62),
            }.get(variant, (0.88, 0.14, 0.14))

            base_p = np.array(default_paint if car.use_stock_paint else car.body_color, dtype=np.float32)
            cols[pmask] = base_p

            # Variant racing stripes & carbon panels on the Porsche mesh!
            if variant == "GULF":
                stripe_m = pmask & (np.abs(pa.body_verts[:, 0]) < 0.25)
                cols[stripe_m] = np.array([0.98, 0.46, 0.08], dtype=np.float32)
            elif variant == "GT3":
                carbon_m = pmask & ((pa.body_verts[:, 1] > 1.05) | ((pa.body_verts[:, 2] > 0.60) & (np.abs(pa.body_verts[:, 0]) < 0.52)))
                cols[carbon_m] = np.array([0.14, 0.15, 0.18], dtype=np.float32)
            elif variant == "SAFARI":
                matte_m = pmask & (pa.body_verts[:, 2] > 0.55) & (np.abs(pa.body_verts[:, 0]) < 0.48)
                cols[matte_m] = np.array([0.14, 0.14, 0.16], dtype=np.float32)
            elif variant == "DRIFT":
                side_m = pmask & (pa.body_verts[:, 1] < 0.44)
                cols[side_m] = np.array([0.96, 0.96, 0.98], dtype=np.float32)

            b_mesh = DecimatedMesh(verts=verts, norms=pa.body_norms, colors=cols, is_paint=pmask)
            b_lst = self._compile_decimated_mesh(b_mesh, None)

            # Rim color per variant (or user rim choice)
            default_rim = {
                "930":    (0.84, 0.86, 0.90),
                "RWB":    (0.46, 0.92, 0.76),
                "GT3":    (0.16, 0.17, 0.20),
                "GULF":   (0.94, 0.76, 0.22),
                "SAFARI": (0.18, 0.18, 0.20),
                "DRIFT":  (0.98, 0.88, 0.18),
            }.get(variant, (0.84, 0.86, 0.90))
            w_cols = pa.wheel_colors.copy()
            r_col = default_rim if car.use_stock_paint else car.rim_color
            w_cols[pa.wheel_is_rim] = np.array(r_col, dtype=np.float32)
            w_mesh = DecimatedMesh(verts=pa.wheel_verts, norms=pa.wheel_norms, colors=w_cols, is_paint=pa.wheel_is_rim)
            w_lst = self._compile_decimated_mesh(w_mesh, None)

            self.porsche_lists[key] = (b_lst, w_lst)

        b_lst, w_lst = self.porsche_lists[key]
        meta = {"sx": sx, "y_lift": y_lift, "ws": ws, "cf": cf, "cr": cr, "wing": add_wing or car.wing_style == "GT"}
        return pa, b_lst, w_lst, meta

    def _draw_car(self, car: DriftCar) -> None:
        if self.use_gles2:
            self._draw_car_gles2(car)
            return
        env = self.ENV_MODES[self.env_mode_idx]
        # Ground drop shadow + Glowing Neon Underglow + Volumetric Headlight Beams!
        glDisable(GL_LIGHTING)
        glDepthMask(False)
        glPushMatrix()
        glTranslatef(float(car.pos[0]), float(car.pos[1]) - 0.33, float(car.pos[2]))
        glRotatef(math.degrees(car.yaw), 0, 1, 0)

        # Drop shadow
        glColor4f(0.03, 0.04, 0.06, 0.48)
        glBegin(GL_QUADS)
        glVertex3f(-1.18, 0.0, -2.02)
        glVertex3f(-1.18, 0.0, 2.02)
        glVertex3f(1.18, 0.0, 2.02)
        glVertex3f(1.18, 0.0, -2.02)
        glEnd()

        # Feathered Neon Underglow Pool beneath chassis (bright core + soft fade-out skirt!)
        if car.underglow_color is not None:
            ug = car.underglow_color
            glow_a = 0.58 if env == "NIGHT" else (0.42 if env == "SUNSET" else 0.24)
            ix, iz = 0.92, 1.85
            ox, oz = 1.65, 2.55
            glBegin(GL_QUADS)
            # Inner bright core
            glColor4f(ug[0], ug[1], ug[2], glow_a)
            glVertex3f(-ix, 0.02, -iz); glVertex3f(-ix, 0.02, iz); glVertex3f(ix, 0.02, iz); glVertex3f(ix, 0.02, -iz)
            # 4 feathered outer fade quads (inner glow_a -> outer 0.0)
            glColor4f(ug[0], ug[1], ug[2], glow_a); glVertex3f(-ix, 0.02, iz); glVertex3f(ix, 0.02, iz)
            glColor4f(ug[0], ug[1], ug[2], 0.0);    glVertex3f(ox, 0.02, oz); glVertex3f(-ox, 0.02, oz)

            glColor4f(ug[0], ug[1], ug[2], glow_a); glVertex3f(ix, 0.02, -iz); glVertex3f(-ix, 0.02, -iz)
            glColor4f(ug[0], ug[1], ug[2], 0.0);    glVertex3f(-ox, 0.02, -oz); glVertex3f(ox, 0.02, -oz)

            glColor4f(ug[0], ug[1], ug[2], glow_a); glVertex3f(ix, 0.02, iz); glVertex3f(ix, 0.02, -iz)
            glColor4f(ug[0], ug[1], ug[2], 0.0);    glVertex3f(ox, 0.02, -oz); glVertex3f(ox, 0.02, oz)

            glColor4f(ug[0], ug[1], ug[2], glow_a); glVertex3f(-ix, 0.02, -iz); glVertex3f(-ix, 0.02, iz)
            glColor4f(ug[0], ug[1], ug[2], 0.0);    glVertex3f(-ox, 0.02, oz); glVertex3f(-ox, 0.02, -oz)
            glEnd()

        # Headlight Beams projecting onto asphalt in NIGHT & SUNSET!
        if env in ("NIGHT", "SUNSET"):
            beam_a = 0.30 if env == "NIGHT" else 0.14
            for bx in (-0.65, 0.65):
                glBegin(GL_QUADS)
                glColor4f(1.0, 0.96, 0.78, beam_a)
                glVertex3f(bx - 0.22, 0.03, 2.05)
                glVertex3f(bx + 0.22, 0.03, 2.05)
                glColor4f(1.0, 0.96, 0.78, 0.0)
                glVertex3f(bx + 1.85, 0.03, 16.5)
                glVertex3f(bx - 1.85, 0.03, 16.5)
                glEnd()

        glPopMatrix()
        glDepthMask(True)
        glEnable(GL_LIGHTING)

        glPushMatrix()
        glTranslatef(float(car.pos[0]), float(car.pos[1]), float(car.pos[2]))
        glRotatef(math.degrees(car.yaw), 0, 1, 0)
        glRotatef(math.degrees(car.ground_pitch + car.body_pitch), 1, 0, 0)
        glRotatef(math.degrees(car.body_roll), 0, 0, 1)

        if car.car_model.startswith("P911:"):
            pa, b_lst, w_lst, meta = self._get_porsche_car(car)
            glShadeModel(GL_SMOOTH)
            glPushMatrix()
            glTranslatef(0.0, pa.y_ground_offset + meta["y_lift"], 0.0)
            glCallList(b_lst)

            # Optional GT / RWB tall wing mounted cleanly on rear deck
            if meta["wing"] and car.wing_style != "NONE":
                glShadeModel(GL_FLAT)
                glColor3f(0.12, 0.13, 0.15)
                glPushMatrix()
                glTranslatef(0.0, 1.48, -1.96)
                _draw_box(1.94 * meta["sx"], 0.06, 0.34)
                for p_x in (-0.56, 0.56):
                    glPushMatrix()
                    glTranslatef(p_x, -0.26, 0.08)
                    _draw_box(0.06, 0.52, 0.20)
                    glPopMatrix()
                glPopMatrix()
                glShadeModel(GL_SMOOTH)

            for wx, wy, wz, is_front, yaw_deg in pa.wheel_positions:
                glPushMatrix()
                glTranslatef(wx * meta["sx"], wy, wz)
                if is_front:
                    glRotatef(math.degrees(car.steer_angle), 0, 1, 0)
                if abs(yaw_deg) > 1.0:
                    glRotatef(yaw_deg, 0, 1, 0)
                camber = meta["cf"] if is_front else meta["cr"]
                camber_sign = -1.0 if wx > 0 else 1.0
                if abs(yaw_deg) > 90.0:
                    camber_sign = -camber_sign
                glRotatef(camber * camber_sign, 0, 0, 1)
                spin_sign = -1.0 if abs(yaw_deg) > 90.0 else 1.0
                glRotatef(math.degrees(car.wheel_spin) * spin_sign, 1, 0, 0)
                glScalef(meta["ws"], meta["ws"], meta["ws"])
                glCallList(w_lst)
                glPopMatrix()
            glPopMatrix()
            glShadeModel(GL_FLAT)

            if car.backfire_timer > 0.0 or car.boosting:
                glDisable(GL_LIGHTING)
                glPushMatrix()
                glTranslatef(-0.46, 0.06 + meta["y_lift"], -2.28)
                glRotatef(-90.0, 1, 0, 0)
                glColor3f(1.0, 0.45, 0.12) if car.backfire_timer > 0.0 else glColor3f(0.20, 0.88, 1.0)
                _draw_cone(0.22, 0.72, sides=5)
                glPopMatrix()
                glEnable(GL_LIGHTING)
            glPopMatrix()
            return

        if car.car_model.startswith("GLB:"):
            asset, (b_lst, wf_lst, wr_lst) = self._get_glb_car(car)
            glShadeModel(GL_SMOOTH)
            glDisable(GL_CULL_FACE)
            glPushMatrix()
            glTranslatef(0.0, asset.y_ground_offset, 0.0)
            glCallList(b_lst)
            for wx, wy, wz, is_front, yaw_deg in asset.wheel_positions:
                glPushMatrix()
                glTranslatef(wx, wy, wz)
                if is_front:
                    glRotatef(math.degrees(car.steer_angle), 0, 1, 0)
                if abs(yaw_deg) > 1.0:
                    glRotatef(yaw_deg, 0, 1, 0)
                spin_sign = -1.0 if abs(yaw_deg) > 90.0 else 1.0
                glRotatef(math.degrees(car.wheel_spin) * spin_sign, 1, 0, 0)
                glCallList(wf_lst if is_front else wr_lst)
                glPopMatrix()
            glPopMatrix()
            glShadeModel(GL_FLAT)

            if car.backfire_timer > 0.0 or car.boosting:
                glDisable(GL_LIGHTING)
                glPushMatrix()
                glTranslatef(-0.48, 0.08, -2.25)
                glRotatef(-90.0, 1, 0, 0)
                glColor3f(1.0, 0.45, 0.12) if car.backfire_timer > 0.0 else glColor3f(0.20, 0.88, 1.0)
                _draw_cone(0.22, 0.72, sides=5)
                glPopMatrix()
                glEnable(GL_LIGHTING)
            glPopMatrix()
            return

        glCallList(self._get_car_list(car))

        # Taillights + Exhaust Backfire Flame!
        glDisable(GL_LIGHTING)
        tail_col = (1.0, 0.14, 0.12) if car.braking else (0.82, 0.10, 0.10)
        glColor3f(*tail_col)
        for sx in (-0.66, 0.66):
            glPushMatrix()
            glTranslatef(sx, 0.30, -1.94)
            _draw_box(0.46, 0.14, 0.05)
            glPopMatrix()

        if car.backfire_timer > 0.0 or car.boosting:
            glPushMatrix()
            glTranslatef(-0.48, 0.12, -2.08)
            glRotatef(-90.0, 1, 0, 0)
            glColor3f(1.0, 0.45, 0.12) if car.backfire_timer > 0.0 else glColor3f(0.20, 0.88, 1.0)
            _draw_cone(0.22, 0.72, sides=5)
            glPopMatrix()
        glEnable(GL_LIGHTING)

        # 4 Deep-Dish Stanced Cambered Wheels tucked cleanly under the arches!
        w_list = self._get_wheel_list(car.rim_color)
        rw_x = 1.00 if car.car_model == "RWB911" else 0.95
        wheel_positions = [
            (-0.93, -0.02, 1.18, True, 7.5),
            (0.93, -0.02, 1.18, True, -7.5),
            (-rw_x, -0.02, -1.18, False, 9.5),
            (rw_x, -0.02, -1.18, False, -9.5),
        ]
        for wx, wy, wz, is_front, camber_deg in wheel_positions:
            glPushMatrix()
            glTranslatef(wx, wy, wz)
            if is_front:
                glRotatef(math.degrees(car.steer_angle), 0, 1, 0)
            glRotatef(camber_deg, 0, 0, 1)
            glRotatef(math.degrees(car.wheel_spin), 1, 0, 0)
            glCallList(w_list)
            glPopMatrix()

        glPopMatrix()

    def _draw_car_gles2(self, car: DriftCar) -> None:
        g = self.gles2
        assert g is not None
        env = self.ENV_MODES[self.env_mode_idx]

        def add_quad(
            buf: List[Tuple[float, ...]],
            p0: Tuple[float, float, float],
            p1: Tuple[float, float, float],
            p2: Tuple[float, float, float],
            p3: Tuple[float, float, float],
            c0: Tuple[float, float, float, float],
            c1: Tuple[float, float, float, float],
            c2: Tuple[float, float, float, float],
            c3: Tuple[float, float, float, float],
        ) -> None:
            v0 = (*p0, 0.0, 1.0, 0.0, *c0)
            v1 = (*p1, 0.0, 1.0, 0.0, *c1)
            v2 = (*p2, 0.0, 1.0, 0.0, *c2)
            v3 = (*p3, 0.0, 1.0, 0.0, *c3)
            buf.extend((v0, v1, v2, v0, v2, v3))

        # Ground shadow, feathered neon underglow, and headlight beams
        glDepthMask(False)
        g.push()
        g.translate(float(car.pos[0]), float(car.pos[1]) - 0.33, float(car.pos[2]))
        g.rotate(math.degrees(car.yaw), 0.0, 1.0, 0.0)

        fx_verts: List[Tuple[float, ...]] = []
        scol = (0.03, 0.04, 0.06, 0.48)
        add_quad(
            fx_verts,
            (-1.18, 0.0, -2.02), (-1.18, 0.0, 2.02), (1.18, 0.0, 2.02), (1.18, 0.0, -2.02),
            scol, scol, scol, scol,
        )

        if car.underglow_color is not None:
            ug = car.underglow_color
            glow_a = 0.58 if env == "NIGHT" else (0.42 if env == "SUNSET" else 0.24)
            ci = (ug[0], ug[1], ug[2], glow_a)
            co = (ug[0], ug[1], ug[2], 0.0)
            ix, iz = 0.92, 1.85
            ox, oz = 1.65, 2.55
            add_quad(fx_verts, (-ix, 0.02, -iz), (-ix, 0.02, iz), (ix, 0.02, iz), (ix, 0.02, -iz), ci, ci, ci, ci)
            add_quad(fx_verts, (-ix, 0.02, iz), (ix, 0.02, iz), (ox, 0.02, oz), (-ox, 0.02, oz), ci, ci, co, co)
            add_quad(fx_verts, (ix, 0.02, -iz), (-ix, 0.02, -iz), (-ox, 0.02, -oz), (ox, 0.02, -oz), ci, ci, co, co)
            add_quad(fx_verts, (ix, 0.02, iz), (ix, 0.02, -iz), (ox, 0.02, -oz), (ox, 0.02, oz), ci, ci, co, co)
            add_quad(fx_verts, (-ix, 0.02, -iz), (-ix, 0.02, iz), (-ox, 0.02, oz), (-ox, 0.02, -oz), ci, ci, co, co)

        if env in ("NIGHT", "SUNSET"):
            beam_a = 0.30 if env == "NIGHT" else 0.14
            b_in = (1.0, 0.96, 0.78, beam_a)
            b_out = (1.0, 0.96, 0.78, 0.0)
            for bx in (-0.65, 0.65):
                add_quad(
                    fx_verts,
                    (bx - 0.22, 0.03, 2.05), (bx + 0.22, 0.03, 2.05),
                    (bx + 1.85, 0.03, 16.5), (bx - 1.85, 0.03, 16.5),
                    b_in, b_in, b_out, b_out,
                )

        if fx_verts:
            g.draw_dynamic(np.asarray(fx_verts, dtype=np.float32), GL_TRIANGLES, use_lighting=False, cull_face=None)
        g.pop()
        glDepthMask(True)

        g.push()
        g.translate(float(car.pos[0]), float(car.pos[1]), float(car.pos[2]))
        g.rotate(math.degrees(car.yaw), 0.0, 1.0, 0.0)
        g.rotate(math.degrees(car.ground_pitch + car.body_pitch), 1.0, 0.0, 0.0)
        g.rotate(math.degrees(car.body_roll), 0.0, 0.0, 1.0)

        def draw_flame(fx: float, fy: float, fz: float) -> None:
            if (car.backfire_timer > 0.0 or car.boosting) and self._unit_cone_mesh is not None:
                fcol = (1.0, 0.45, 0.12, 1.0) if car.backfire_timer > 0.0 else (0.20, 0.88, 1.0, 1.0)
                g.push()
                g.translate(fx, fy, fz)
                g.rotate(-90.0, 1.0, 0.0, 0.0)
                g.scale(0.22, 0.72, 0.22)
                g.draw_mesh(self._unit_cone_mesh, tint=fcol, force_lighting=False)
                g.pop()

        if car.car_model.startswith("P911:"):
            pa, b_lst, w_lst, meta = self._get_porsche_car(car)
            g.push()
            g.translate(0.0, pa.y_ground_offset + meta["y_lift"], 0.0)
            g.draw_mesh(b_lst)  # type: ignore[arg-type]

            if meta["wing"] and car.wing_style != "NONE" and self._unit_box_mesh is not None:
                wcol = (0.12, 0.13, 0.15, 1.0)
                g.push()
                g.translate(0.0, 1.48, -1.96)
                g.push()
                g.scale(1.94 * meta["sx"], 0.06, 0.34)
                g.draw_mesh(self._unit_box_mesh, tint=wcol, force_lighting=True)
                g.pop()
                for p_x in (-0.56, 0.56):
                    g.push()
                    g.translate(p_x, -0.26, 0.08)
                    g.scale(0.06, 0.52, 0.20)
                    g.draw_mesh(self._unit_box_mesh, tint=wcol, force_lighting=True)
                    g.pop()
                g.pop()

            for wx, wy, wz, is_front, yaw_deg in pa.wheel_positions:
                g.push()
                g.translate(wx * meta["sx"], wy, wz)
                if is_front:
                    g.rotate(math.degrees(car.steer_angle), 0.0, 1.0, 0.0)
                if abs(yaw_deg) > 1.0:
                    g.rotate(yaw_deg, 0.0, 1.0, 0.0)
                camber = meta["cf"] if is_front else meta["cr"]
                camber_sign = -1.0 if wx > 0 else 1.0
                if abs(yaw_deg) > 90.0:
                    camber_sign = -camber_sign
                g.rotate(camber * camber_sign, 0.0, 0.0, 1.0)
                spin_sign = -1.0 if abs(yaw_deg) > 90.0 else 1.0
                g.rotate(math.degrees(car.wheel_spin) * spin_sign, 1.0, 0.0, 0.0)
                g.scale(meta["ws"], meta["ws"], meta["ws"])
                g.draw_mesh(w_lst)  # type: ignore[arg-type]
                g.pop()
            g.pop()
            draw_flame(-0.46, 0.06 + meta["y_lift"], -2.28)
            g.pop()
            return

        if car.car_model.startswith("GLB:"):
            asset, (b_lst, wf_lst, wr_lst) = self._get_glb_car(car)
            g.push()
            g.translate(0.0, asset.y_ground_offset, 0.0)
            g.draw_mesh(b_lst)  # type: ignore[arg-type]
            for wx, wy, wz, is_front, yaw_deg in asset.wheel_positions:
                g.push()
                g.translate(wx, wy, wz)
                if is_front:
                    g.rotate(math.degrees(car.steer_angle), 0.0, 1.0, 0.0)
                if abs(yaw_deg) > 1.0:
                    g.rotate(yaw_deg, 0.0, 1.0, 0.0)
                spin_sign = -1.0 if abs(yaw_deg) > 90.0 else 1.0
                g.rotate(math.degrees(car.wheel_spin) * spin_sign, 1.0, 0.0, 0.0)
                g.draw_mesh(wf_lst if is_front else wr_lst)  # type: ignore[arg-type]
                g.pop()
            g.pop()
            draw_flame(-0.48, 0.08, -2.25)
            g.pop()
            return

        g.draw_mesh(self._get_car_list(car))  # type: ignore[arg-type]
        if self._unit_box_mesh is not None:
            tcol = (1.0, 0.14, 0.12, 1.0) if car.braking else (0.82, 0.10, 0.10, 1.0)
            for sx in (-0.66, 0.66):
                g.push()
                g.translate(sx, 0.30, -1.94)
                g.scale(0.46, 0.14, 0.05)
                g.draw_mesh(self._unit_box_mesh, tint=tcol, force_lighting=False)
                g.pop()
        draw_flame(-0.48, 0.12, -2.08)

        w_list = self._get_wheel_list(car.rim_color)
        rw_x = 1.00 if car.car_model == "RWB911" else 0.95
        for wx, wy, wz, is_front, camber_deg in (
            (-0.93, -0.02, 1.18, True, 7.5),
            (0.93, -0.02, 1.18, True, -7.5),
            (-rw_x, -0.02, -1.18, False, 9.5),
            (rw_x, -0.02, -1.18, False, -9.5),
        ):
            g.push()
            g.translate(wx, wy, wz)
            if is_front:
                g.rotate(math.degrees(car.steer_angle), 0.0, 1.0, 0.0)
            g.rotate(camber_deg, 0.0, 0.0, 1.0)
            g.rotate(math.degrees(car.wheel_spin), 1.0, 0.0, 0.0)
            g.draw_mesh(w_list)  # type: ignore[arg-type]
            g.pop()
        g.pop()

    def _draw_particles_and_skids(self, cars: List[DriftCar]) -> None:
        if self.use_gles2:
            self._draw_particles_and_skids_gles2(cars)
            return
        glDisable(GL_LIGHTING)
        glDepthMask(False)

        glLineWidth(5.0)
        glBegin(GL_LINES)
        for car in cars:
            for s in car.skid_marks:
                alpha = max(0.0, min(0.55, (s.life / s.max_life) * 0.55))
                glColor4f(0.14, 0.15, 0.18, alpha)
                glVertex3f(float(s.p1[0]), float(s.p1[1]) + 0.05, float(s.p1[2]))
                glVertex3f(float(s.p2[0]), float(s.p2[1]) + 0.05, float(s.p2[2]))
        glEnd()

        # Solid white cel-shaded cartoon smoke clouds!
        glDepthMask(True)
        for car in cars:
            for p in car.particles:
                life_ratio = max(0.0, min(1.0, p.life / p.max_life))
                glPushMatrix()
                glTranslatef(float(p.pos[0]), float(p.pos[1]), float(p.pos[2]))
                sc = p.size * (0.65 + 0.55 * (1.0 - life_ratio))
                glScalef(sc, sc * 0.85, sc)
                if p.kind == "smoke":
                    glColor4f(p.color[0], p.color[1], p.color[2], min(0.95, life_ratio * 1.35))
                else:
                    glColor4f(p.color[0], p.color[1], p.color[2], life_ratio)
                glCallList(self.puff_list)
                glPopMatrix()

        glEnable(GL_LIGHTING)

    def _draw_particles_and_skids_gles2(self, cars: List[DriftCar]) -> None:
        g = self.gles2
        assert g is not None

        skid_verts: List[Tuple[float, ...]] = []
        hw = 0.12
        for car in cars:
            for s in car.skid_marks:
                alpha = max(0.0, min(0.55, (s.life / s.max_life) * 0.55))
                x1, y1, z1 = float(s.p1[0]), float(s.p1[1]) + 0.05, float(s.p1[2])
                x2, y2, z2 = float(s.p2[0]), float(s.p2[1]) + 0.05, float(s.p2[2])
                dx, dz = x2 - x1, z2 - z1
                ln = math.sqrt(dx * dx + dz * dz)
                if ln < 1e-4:
                    continue
                rx, rz = (-dz / ln) * hw, (dx / ln) * hw
                c = (0.14, 0.15, 0.18, alpha)
                v0 = (x1 - rx, y1, z1 - rz, 0.0, 1.0, 0.0, *c)
                v1 = (x1 + rx, y1, z1 + rz, 0.0, 1.0, 0.0, *c)
                v2 = (x2 + rx, y2, z2 + rz, 0.0, 1.0, 0.0, *c)
                v3 = (x2 - rx, y2, z2 - rz, 0.0, 1.0, 0.0, *c)
                skid_verts.extend((v0, v1, v2, v0, v2, v3))

        if skid_verts:
            glDepthMask(False)
            g.draw_dynamic(np.asarray(skid_verts, dtype=np.float32), GL_TRIANGLES, use_lighting=False, cull_face=None)
            glDepthMask(True)

        if isinstance(self.puff_list, VBOMesh):
            for car in cars:
                for p in car.particles:
                    life_ratio = max(0.0, min(1.0, p.life / p.max_life))
                    sc = p.size * (0.65 + 0.55 * (1.0 - life_ratio))
                    pa = min(0.95, life_ratio * 1.35) if p.kind == "smoke" else life_ratio
                    g.push()
                    g.translate(float(p.pos[0]), float(p.pos[1]), float(p.pos[2]))
                    g.scale(sc, sc * 0.85, sc)
                    g.draw_mesh(self.puff_list, tint=(p.color[0], p.color[1], p.color[2], pa), force_lighting=False)
                    g.pop()

    def _update_camera(self, player: DriftCar, dt: float, state: str, elapsed: float) -> None:
        if state == "TRACKS":
            # High aerial angle orbiting the current track for Track Select!
            ang = elapsed * 0.28
            self.cam_pos = np.array([65.0 + math.sin(ang) * 140.0, 72.0, math.cos(ang) * 140.0], dtype=np.float32)
            self.cam_look = np.array([65.0, 2.0, 0.0], dtype=np.float32)
            self.cam_fov = 52.0
            return

        if state == "MENU":
            # Framing matching FR Legends Menu Screenshot 1!
            fwd = player.forward_vec
            rgt = player.right_vec
            self.cam_pos = player.pos + fwd * 4.4 - rgt * 3.8 + np.array([0.0, 1.35, 0.0], dtype=np.float32)
            self.cam_look = player.pos - fwd * 0.2 - rgt * 0.9 + np.array([0.0, 0.85, 0.0], dtype=np.float32)
            self.cam_fov = 52.0
            return

        if state == "GARAGE":
            # Smooth showroom orbit around customized car!
            ang = elapsed * 0.55
            self.cam_pos = player.pos + np.array([math.sin(ang) * 5.6, 1.85, math.cos(ang) * 5.6], dtype=np.float32)
            self.cam_look = player.pos + np.array([0.0, 0.65, 0.0], dtype=np.float32)
            self.cam_fov = 50.0
            return

        mode = self.CAMERA_MODES[self.camera_mode_idx]
        fwd = player.forward_vec
        vel_len = player.speed_mps

        if mode == "DRIFT CAM" and vel_len > 6.0:
            vel_dir = np.array([player.vel[0] / vel_len, 0.0, player.vel[2] / vel_len], dtype=np.float32)
            cam_dir = fwd * 0.36 + vel_dir * 0.64
            cam_dir /= max(1e-5, float(np.linalg.norm(cam_dir)))
        elif vel_len > 6.0:
            vel_dir = np.array([player.vel[0] / vel_len, 0.0, player.vel[2] / vel_len], dtype=np.float32)
            cam_dir = fwd * 0.75 + vel_dir * 0.25
            cam_dir /= max(1e-5, float(np.linalg.norm(cam_dir)))
        else:
            cam_dir = fwd

        if mode == "HOOD":
            self.cam_pos = player.pos + fwd * 0.85 + np.array([0.0, 1.25, 0.0], dtype=np.float32)
            self.cam_look = player.pos + fwd * 18.0 + np.array([0.0, 0.95, 0.0], dtype=np.float32)
        elif mode == "CINEMATIC":
            ang = elapsed * 0.65
            self.cam_pos = player.pos + np.array([math.sin(ang) * 7.2, 2.2, math.cos(ang) * 7.2], dtype=np.float32)
            self.cam_look = player.pos + np.array([0.0, 0.85, 0.0], dtype=np.float32)
        else:
            dist = 8.2 if mode == "DRIFT CAM" else 10.2
            height = 3.2 if mode == "DRIFT CAM" else 4.0
            target_pos = player.pos - cam_dir * dist + np.array([0.0, height, 0.0], dtype=np.float32)
            target_look = player.pos + cam_dir * 7.0 + np.array([0.0, 1.05, 0.0], dtype=np.float32)

            self.cam_pos += (target_pos - self.cam_pos) * min(1.0, 10.0 * dt)
            self.cam_look += (target_look - self.cam_look) * min(1.0, 15.0 * dt)

        # Subtle camera rumble during Nitro Boost & Dutch tilt during drifts!
        if player.boosting:
            self.cam_pos += np.array([
                random.uniform(-0.07, 0.07),
                random.uniform(-0.05, 0.05),
                random.uniform(-0.07, 0.07),
            ], dtype=np.float32)
        target_roll = -player.angular_vel * 1.8 if player.is_drifting else 0.0
        self.cam_roll_deg += (max(-4.5, min(4.5, target_roll)) - self.cam_roll_deg) * min(1.0, 8.0 * dt)

        target_fov = 62.0 + min(13.0, player.speed_mps * 0.22) + (7.5 if player.boosting else 0.0)
        self.cam_fov += (target_fov - self.cam_fov) * min(1.0, 7.0 * dt)

    def _project_labels(self, cars: List[DriftCar], player: DriftCar) -> List[Tuple[str, int, int]]:
        """Project AI rival names from 3D world coords into 1024x512 HUD coordinates."""
        if self.use_gles2:
            if self._last_mv is None or self._last_pj is None:
                return []
            mv, pj = self._last_mv, self._last_pj
            vp = (0, 0, self.width, self.height)
        else:
            mv = glGetDoublev(GL_MODELVIEW_MATRIX)
            pj = glGetDoublev(GL_PROJECTION_MATRIX)
            vp = glGetIntegerv(GL_VIEWPORT)

        labels: List[Tuple[str, int, int]] = []
        for car in cars:
            if car is player:
                continue
            d = float(np.linalg.norm(car.pos - player.pos))
            if d > 85.0:
                continue
            try:
                if self.use_gles2:
                    proj_pt = project_point((float(car.pos[0]), float(car.pos[1]) + 1.85, float(car.pos[2])), mv, pj, vp)
                    if proj_pt is None:
                        continue
                    sx, sy, sz = proj_pt
                else:
                    sx, sy, sz = gluProject(float(car.pos[0]), float(car.pos[1]) + 1.85, float(car.pos[2]), mv, pj, vp)
                if 0.0 < sz < 1.0:
                    hx = int(sx / max(1, self.width) * self.HUD_W)
                    hy = int((self.height - sy) / max(1, self.height) * self.HUD_H)
                    if 20 < hx < self.HUD_W - 20 and 20 < hy < self.HUD_H - 20:
                        labels.append((car.name, hx, hy))
            except Exception:
                pass
        return labels

    def render(
        self,
        cars: List[DriftCar],
        player: DriftCar,
        dt: float,
        elapsed: float,
        state: str,
        countdown_val: float,
        rank: int,
        menu_sel: int = 0,
        garage_info: dict | None = None,
        touch_enabled: bool = True,
        touch_active: Dict[str, bool] | None = None,
        splash_info: dict | None = None,
        mp_info: dict | None = None,
    ) -> None:
        if state == "SPLASH":
            glClearColor(0.0, 0.0, 0.0, 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            self._render_splash_hud(splash_info or {})
            self._upload_hud()
            self._draw_hud_quad("SPLASH", False, None, False)
            return

        if self.use_gles2:
            self._render_gles2(
                cars, player, dt, elapsed, state, countdown_val, rank,
                menu_sel, garage_info, touch_enabled, touch_active, mp_info,
            )
            return

        env = self.ENV_MODES[self.env_mode_idx]
        if env == "NIGHT":
            glClearColor(0.04, 0.06, 0.14, 1.0)
            glFogfv(GL_FOG_COLOR, (0.06, 0.08, 0.16, 1.0))
            glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (0.28, 0.30, 0.40, 1.0))
            glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.48, 0.56, 0.78, 1.0))
        elif env == "SUNSET":
            glClearColor(0.92, 0.48, 0.34, 1.0)
            glFogfv(GL_FOG_COLOR, (0.94, 0.58, 0.40, 1.0))
            glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (0.54, 0.44, 0.44, 1.0))
            glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.0, 0.72, 0.46, 1.0))
        else:
            glClearColor(0.50, 0.77, 0.96, 1.0)
            glFogfv(GL_FOG_COLOR, (0.68, 0.84, 0.96, 1.0))
            glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (0.58, 0.60, 0.64, 1.0))
            glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.98, 0.96, 0.92, 1.0))

        self._update_camera(player, dt, state, elapsed)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(self.cam_fov, self.width / max(1, self.height), 0.3, 460.0)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        if state in ("RACING", "COUNTDOWN") and abs(self.cam_roll_deg) > 0.05:
            glRotatef(self.cam_roll_deg, 0.0, 0.0, 1.0)
        gluLookAt(
            float(self.cam_pos[0]), float(self.cam_pos[1]), float(self.cam_pos[2]),
            float(self.cam_look[0]), float(self.cam_look[1]), float(self.cam_look[2]),
            0.0, 1.0, 0.0,
        )
        glLightfv(GL_LIGHT0, GL_POSITION, (0.45, 0.85, 0.35, 0.0))

        # Stars & Moon / Sunset Sun disc in sky
        if env in ("NIGHT", "SUNSET"):
            glDisable(GL_LIGHTING)
            glDisable(GL_FOG)
            glDepthMask(False)
            if env == "NIGHT":
                glColor3f(0.92, 0.95, 1.0)
                for sx, sy, sz in self._stars:
                    glPushMatrix()
                    glTranslatef(float(self.cam_pos[0]) + sx, sy, float(self.cam_pos[2]) + sz)
                    _draw_box(0.75, 0.75, 0.75)
                    glPopMatrix()
                # Glowing Moon
                glPushMatrix()
                glTranslatef(float(self.cam_pos[0]) + 120.0, 75.0, float(self.cam_pos[2]) + 190.0)
                glColor3f(0.98, 0.96, 0.84)
                _draw_ellipsoid(11.0, 11.0, 11.0, stacks=5, slices=10)
                glPopMatrix()
            else:
                # Golden Sunset Sun low on horizon
                glPushMatrix()
                glTranslatef(float(self.cam_pos[0]) + 150.0, 26.0, float(self.cam_pos[2]) + 210.0)
                glColor3f(1.0, 0.84, 0.32)
                _draw_ellipsoid(16.0, 16.0, 16.0, stacks=5, slices=10)
                glPopMatrix()
            glDepthMask(True)
            glEnable(GL_FOG)
            glEnable(GL_LIGHTING)

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        if self.world_list is not None:
            glCallList(self.world_list)

        if state in ("TRACKS", "MULTIPLAYER"):
            pass
        elif state == "MENU":
            # Draw hero car + white-helmeted driver standing beside it!
            self._draw_car(player)
            glPushMatrix()
            driver_pos = player.pos - player.right_vec * 1.45 - player.forward_vec * 0.55 + np.array([0.0, -0.35, 0.0], dtype=np.float32)
            glTranslatef(float(driver_pos[0]), float(driver_pos[1]), float(driver_pos[2]))
            glRotatef(math.degrees(player.yaw) - 25.0, 0, 1, 0)
            glScalef(0.88, 0.92, 0.88)
            glCallList(self.driver_list)
            glPopMatrix()
        elif state == "GARAGE":
            self._draw_car(player)
        else:
            for car in cars:
                if self.CAMERA_MODES[self.camera_mode_idx] == "HOOD" and car is player:
                    continue
                self._draw_car(car)
            self._draw_particles_and_skids(cars)

        show_banner = (
            (player.is_drifting and player.active_drift_points > 8)
            or player.last_drift_banner_timer > 0.0
            or player.clip_banner_timer > 0.0
        )
        self._frame_counter += 1
        if state != self._last_hud_state or self._frame_counter % 3 == 1 or state != "RACING":
            self._last_hud_state = state
            self._cached_labels = self._project_labels(cars, player) if state == "RACING" else []
            self._render_hud_surface(
                cars, player, state, countdown_val, rank, menu_sel, garage_info,
                self._cached_labels, touch_enabled, touch_active or {}, mp_info or {},
            )
            self._upload_hud()

        self._draw_hud_quad(state, show_banner, self._cached_labels, touch_enabled, player.boosting)

    def _render_gles2(
        self,
        cars: List[DriftCar],
        player: DriftCar,
        dt: float,
        elapsed: float,
        state: str,
        countdown_val: float,
        rank: int,
        menu_sel: int,
        garage_info: dict | None,
        touch_enabled: bool,
        touch_active: Dict[str, bool] | None,
        mp_info: dict | None,
    ) -> None:
        g = self.gles2
        assert g is not None

        env = self.ENV_MODES[self.env_mode_idx]
        if env == "NIGHT":
            clear_c = (0.04, 0.06, 0.14)
            fog_c = (0.06, 0.08, 0.16)
            amb_c = (0.28, 0.30, 0.40)
            diff_c = (0.48, 0.56, 0.78)
        elif env == "SUNSET":
            clear_c = (0.92, 0.48, 0.34)
            fog_c = (0.94, 0.58, 0.40)
            amb_c = (0.54, 0.44, 0.44)
            diff_c = (1.0, 0.72, 0.46)
        else:
            clear_c = (0.50, 0.77, 0.96)
            fog_c = (0.68, 0.84, 0.96)
            amb_c = (0.58, 0.60, 0.64)
            diff_c = (0.98, 0.96, 0.92)

        self._update_camera(player, dt, state, elapsed)
        glClearColor(clear_c[0], clear_c[1], clear_c[2], 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        proj = mat4_perspective(self.cam_fov, self.width / max(1, self.height), 0.3, 460.0)
        view = mat4_look_at(self.cam_pos, self.cam_look, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        if state in ("RACING", "COUNTDOWN") and abs(self.cam_roll_deg) > 0.05:
            view = mat4_rotate(self.cam_roll_deg, 0.0, 0.0, 1.0) @ view

        self._last_pj = proj
        self._last_mv = view
        g.begin_scene(proj, view, self.cam_pos, amb_c, diff_c, fog_c)

        if env in ("NIGHT", "SUNSET"):
            g.set_fog(False)
            glDepthMask(False)
            if env == "NIGHT":
                if self._unit_box_mesh is not None:
                    for sx, sy, sz in self._stars:
                        g.push()
                        g.translate(float(self.cam_pos[0]) + sx, sy, float(self.cam_pos[2]) + sz)
                        g.scale(0.75, 0.75, 0.75)
                        g.draw_mesh(self._unit_box_mesh, tint=(0.92, 0.95, 1.0, 1.0), force_lighting=False)
                        g.pop()
                if self._unit_sphere_mesh is not None:
                    g.push()
                    g.translate(float(self.cam_pos[0]) + 120.0, 75.0, float(self.cam_pos[2]) + 190.0)
                    g.scale(11.0, 11.0, 11.0)
                    g.draw_mesh(self._unit_sphere_mesh, tint=(0.98, 0.96, 0.84, 1.0), force_lighting=False)
                    g.pop()
            elif self._unit_sphere_mesh is not None:
                g.push()
                g.translate(float(self.cam_pos[0]) + 150.0, 26.0, float(self.cam_pos[2]) + 210.0)
                g.scale(16.0, 16.0, 16.0)
                g.draw_mesh(self._unit_sphere_mesh, tint=(1.0, 0.84, 0.32, 1.0), force_lighting=False)
                g.pop()
            glDepthMask(True)
            g.set_fog(True)

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        if isinstance(self.world_list, VBOMesh):
            g.draw_mesh(self.world_list)

        if state in ("TRACKS", "MULTIPLAYER"):
            pass
        elif state == "MENU":
            self._draw_car_gles2(player)
            if isinstance(self.driver_list, VBOMesh):
                g.push()
                driver_pos = player.pos - player.right_vec * 1.45 - player.forward_vec * 0.55 + np.array([0.0, -0.35, 0.0], dtype=np.float32)
                g.translate(float(driver_pos[0]), float(driver_pos[1]), float(driver_pos[2]))
                g.rotate(math.degrees(player.yaw) - 25.0, 0.0, 1.0, 0.0)
                g.scale(0.88, 0.92, 0.88)
                g.draw_mesh(self.driver_list)
                g.pop()
        elif state == "GARAGE":
            self._draw_car_gles2(player)
        else:
            for car in cars:
                if self.CAMERA_MODES[self.camera_mode_idx] == "HOOD" and car is player:
                    continue
                self._draw_car_gles2(car)
            self._draw_particles_and_skids_gles2(cars)

        show_banner = (
            (player.is_drifting and player.active_drift_points > 8)
            or player.last_drift_banner_timer > 0.0
            or player.clip_banner_timer > 0.0
        )
        self._frame_counter += 1
        if state != self._last_hud_state or self._frame_counter % 3 == 1 or state != "RACING":
            self._last_hud_state = state
            self._cached_labels = self._project_labels(cars, player) if state == "RACING" else []
            self._render_hud_surface(
                cars, player, state, countdown_val, rank, menu_sel, garage_info,
                self._cached_labels, touch_enabled, touch_active or {}, mp_info or {},
            )
            self._upload_hud()

        self._draw_hud_quad(state, show_banner, self._cached_labels, touch_enabled, player.boosting)

    def _render_splash_hud(self, splash_info: dict) -> None:
        """Pure black ABHI Studio loading screen."""
        s = self.hud_surface
        s.fill((0, 0, 0, 255))
        w, h = self.HUD_W, self.HUD_H

        prog = max(0.0, min(1.0, float(splash_info.get("progress", 0.5))))
        alpha = int(max(0, min(255, float(splash_info.get("alpha", 1.0)) * 255)))
        msg = str(splash_info.get("msg", "LOADING..."))

        # "ABHI" in crisp white + "Studio" in signature gold/amber on pure black
        abhi_s = self.font_title.render("ABHI", True, (255, 255, 255))
        studio_s = self.font_title.render(" Studio", True, (255, 195, 45))
        tot_w = abhi_s.get_width() + studio_s.get_width()
        tx = (w - tot_w) // 2
        ty = h // 2 - 68

        abhi_s.set_alpha(alpha)
        studio_s.set_alpha(alpha)
        s.blit(abhi_s, (tx, ty))
        s.blit(studio_s, (tx + abhi_s.get_width(), ty))

        # Subtle crimson underline accent
        line_w = int(tot_w * min(1.0, prog * 1.4 + 0.2))
        pygame.draw.rect(s, (235, 50, 55, alpha), ((w - line_w) // 2, ty + 76, line_w, 4), border_radius=2)

        sub = self.font_small.render("PRESENTS  |  FR LEGENDS 3D DRIFT EDITION", True, (170, 178, 192))
        sub.set_alpha(alpha)
        s.blit(sub, ((w - sub.get_width()) // 2, ty + 90))

        # Sleek bottom loading bar
        bw, bh = 380, 12
        bx, by = (w - bw) // 2, h - 84
        pygame.draw.rect(s, (28, 30, 38), (bx, by, bw, bh), border_radius=6)
        fw = int(bw * prog)
        if fw > 0:
            pygame.draw.rect(s, (255, 195, 45), (bx, by, fw, bh), border_radius=6)
        pygame.draw.rect(s, (75, 80, 96), (bx, by, bw, bh), 1, border_radius=6)

        m_surf = self.font_small.render(f"{msg}  {int(prog * 100)}%", True, (185, 195, 210))
        s.blit(m_surf, ((w - m_surf.get_width()) // 2, by + 20))

    def _format_time(self, secs: float) -> str:
        mins = int(secs // 60)
        rem = secs % 60
        return f"{mins:02d}:{rem:05.2f}"

    def _draw_panel(self, rect: Tuple[int, int, int, int], alpha: int = 195, border_col=(255, 255, 255, 75)) -> None:
        x, y, w, h = rect
        pygame.draw.rect(self.hud_surface, (16, 18, 26, alpha), (x, y, w, h), border_radius=8)
        pygame.draw.rect(self.hud_surface, border_col, (x, y, w, h), width=2, border_radius=8)

    def _draw_fr_button(self, rect: Tuple[int, int, int, int], label: str, selected: bool = False, icon: str = "") -> pygame.Rect:
        x, y, w, h = rect
        # Chunky black drop shadow + bright yellow FR Legends button!
        pygame.draw.rect(self.hud_surface, (15, 15, 18, 240), (x + 4, y + 4, w, h), border_radius=3)
        bg = (255, 232, 85) if selected else (246, 206, 44)
        pygame.draw.rect(self.hud_surface, bg, (x, y, w, h), border_radius=3)
        pygame.draw.rect(self.hud_surface, (20, 20, 24), (x, y, w, h), width=3 if selected else 2, border_radius=3)

        text_x = x + 18
        if icon:
            icx, icy = x + 22, y + h // 2
            if icon == "PLAY":
                pygame.draw.polygon(self.hud_surface, (255, 255, 255), [(icx - 6, icy - 9), (icx - 6, icy + 9), (icx + 10, icy)])
                pygame.draw.polygon(self.hud_surface, (20, 20, 24), [(icx - 6, icy - 9), (icx - 6, icy + 9), (icx + 10, icy)], 2)
            elif icon == "GARAGE":
                pygame.draw.polygon(self.hud_surface, (255, 255, 255), [(icx - 10, icy - 1), (icx, icy - 10), (icx + 10, icy - 1)])
                pygame.draw.rect(self.hud_surface, (255, 255, 255), (icx - 8, icy - 1, 16, 10))
                pygame.draw.rect(self.hud_surface, (90, 95, 105), (icx - 4, icy + 2, 8, 7))
            elif icon == "CONTROLS":
                pygame.draw.circle(self.hud_surface, (255, 255, 255), (icx, icy), 9)
                pygame.draw.circle(self.hud_surface, (20, 20, 24), (icx, icy), 9, 2)
            elif icon == "BACK":
                pygame.draw.polygon(self.hud_surface, (255, 255, 255), [(icx + 8, icy - 8), (icx + 8, icy + 8), (icx - 7, icy)])
            text_x = x + 44

        # Bold white text with black shadow
        shd = self.font_large.render(label, True, (20, 20, 24))
        txt = self.font_large.render(label, True, (255, 255, 255))
        ty = y + (h - txt.get_height()) // 2
        self.hud_surface.blit(shd, (text_x + 2, ty + 2))
        self.hud_surface.blit(txt, (text_x, ty))
        return pygame.Rect(x, y, w, h)

    def _draw_analog_tach(self, player: DriftCar, cx: int, cy: int) -> None:
        """Draw the iconic FR Legends circular analog tachometer + red gear box at top-right!"""
        s = self.hud_surface
        rad = 44
        # Outer white/black dial ring
        pygame.draw.circle(s, (245, 245, 248, 245), (cx, cy), rad)
        pygame.draw.circle(s, (15, 15, 18, 255), (cx, cy), rad, 4)
        pygame.draw.circle(s, (24, 26, 32, 245), (cx, cy), rad - 13)

        # Dial numbers 0..9
        for i in range(10):
            ang = math.radians(135 + i * 26.0)
            tx = int(cx + math.cos(ang) * (rad - 8))
            ty = int(cy + math.sin(ang) * (rad - 8))
            col = (230, 40, 40) if i >= 8 else (15, 15, 18)
            num = self.font_small.render(str(i), True, col)
            s.blit(num, (tx - num.get_width() // 2, ty - num.get_height() // 2))

        # Red RPM needle
        needle_ang = math.radians(135 + player.rpm_ratio * 234.0)
        nx = int(cx + math.cos(needle_ang) * (rad - 12))
        ny = int(cy + math.sin(needle_ang) * (rad - 12))
        pygame.draw.line(s, (235, 38, 42), (cx, cy), (nx, ny), 4)
        pygame.draw.circle(s, (15, 15, 18), (cx, cy), 6)

        # Speed box + Red Gear Square right beside dial (Screenshot 2!)
        pygame.draw.rect(s, (24, 26, 32, 235), (cx - 12, cy + 12, 54, 28))
        pygame.draw.rect(s, (15, 15, 18, 255), (cx - 12, cy + 12, 54, 28), 2)
        spd = self.font_med.render(f"{player.speed_kmh:3d}", True, (230, 50, 55))
        s.blit(spd, (cx - 6, cy + 15))

        pygame.draw.rect(s, (220, 38, 42, 245), (cx + 44, cy + 6, 34, 36))
        pygame.draw.rect(s, (15, 15, 18, 255), (cx + 44, cy + 6, 34, 36), 3)
        g_txt = self.font_large.render(player.gear, True, (20, 20, 22))
        s.blit(g_txt, (cx + 44 + (34 - g_txt.get_width()) // 2, cy + 8))

    def _render_hud_surface(
        self,
        cars: List[DriftCar],
        player: DriftCar,
        state: str,
        countdown_val: float,
        rank: int,
        menu_sel: int,
        garage_info: dict | None,
        rival_labels: List[Tuple[str, int, int]],
        touch_enabled: bool = True,
        touch_active: Dict[str, bool] | None = None,
        mp_info: dict | None = None,
    ) -> None:
        s = self.hud_surface
        s.fill((0, 0, 0, 0))
        w, h = self.HUD_W, self.HUD_H

        if state == "MENU":
            # FR Legends slanted bold yellow-orange title!
            title_str = "FR LEGENDS"
            t_shd = self.font_title.render(title_str, True, (18, 18, 22))
            t_mid = self.font_title.render(title_str, True, (245, 115, 30))
            t_top = self.font_title.render(title_str, True, (255, 222, 55))
            tx = (w - t_top.get_width()) // 2
            s.blit(t_shd, (tx + 5, 22))
            s.blit(t_mid, (tx + 2, 19))
            s.blit(t_top, (tx, 16))

            sub_str = f"Track: {self.track.name}  |  Sky [V]: {self.ENV_MODES[self.env_mode_idx]}  |  WASD / SPACE Drift"
            sub = self.font_small.render(sub_str, True, (255, 255, 255))
            sub_shd = self.font_small.render(sub_str, True, (15, 15, 18))
            sx_sub = (w - sub.get_width()) // 2
            s.blit(sub_shd, (sx_sub + 1, 93))
            s.blit(sub, (sx_sub, 92))

            self.menu_buttons = [
                ("SOLO", self._draw_fr_button((24, h - 320, 248, 42), "SOLO RUN", menu_sel == 0, icon="PLAY")),
                ("TANDEM", self._draw_fr_button((24, h - 270, 248, 42), "TANDEM BATTLE", menu_sel == 1, icon="PLAY")),
                ("MULTI", self._draw_fr_button((24, h - 220, 248, 42), "MULTIPLAYER", menu_sel == 2, icon="PLAY")),
                ("TRACKS", self._draw_fr_button((24, h - 170, 248, 42), "TRACKS", menu_sel == 3, icon="CONTROLS")),
                ("GARAGE", self._draw_fr_button((24, h - 120, 248, 42), "GARAGE", menu_sel == 4, icon="GARAGE")),
                ("CONTROLS", self._draw_fr_button((24, h - 70, 248, 42), "CONTROLS", menu_sel == 5, icon="CONTROLS")),
            ]
            return

        if state == "MULTIPLAYER":
            mp = mp_info or {}
            t_shd = self.font_large.render("MULTIPLAYER LOBBY (LAN / WIFI)", True, (15, 15, 18))
            t_txt = self.font_large.render("MULTIPLAYER LOBBY (LAN / WIFI)", True, (255, 220, 55))
            s.blit(t_shd, (26, 20))
            s.blit(t_txt, (24, 18))

            ip_str = mp.get("join_ip", "127.0.0.1")
            self.mp_buttons = [
                ("HOST", self._draw_fr_button((24, 92, 340, 48), "HOST ROOM (50505)", menu_sel == 0, icon="PLAY")),
                ("JOIN", self._draw_fr_button((24, 154, 340, 48), f"JOIN: {ip_str}", menu_sel == 1)),
                ("START", self._draw_fr_button((24, 216, 340, 48), "START RACE", menu_sel == 2, icon="PLAY")),
                ("BACK", self._draw_fr_button((24, 278, 340, 48), "BACK TO MENU", menu_sel == 3, icon="BACK")),
            ]

            self._draw_panel((395, 92, 595, 315), alpha=210, border_col=(255, 215, 55, 220))
            st_msg = mp.get("status", "Choose HOST ROOM or type friend IP and click JOIN")
            s.blit(self.font_med.render("ROOM STATUS:", True, (255, 215, 55)), (418, 112))
            s.blit(self.font_med.render(st_msg, True, (120, 240, 155)), (418, 142))
            s.blit(self.font_small.render(f"YOUR LOCAL IP: {mp.get('local_ip', '127.0.0.1')}:50505", True, (150, 225, 255)), (418, 178))
            s.blit(self.font_small.render(f"CONNECTED FRIENDS: {mp.get('peers', 0)}", True, (235, 240, 250)), (418, 206))

            peers_list = mp.get("peer_names", [])
            py = 236
            for pname in peers_list[:5]:
                s.blit(self.font_small.render(f"• {pname}", True, (255, 255, 255)), (432, py))
                py += 22

            s.blit(self.font_small.render("TIP: Type friend's IP (e.g. 192.168.1.10) with number keys + '.'", True, (200, 212, 228)), (418, 348))
            s.blit(self.font_small.render("Same Wi-Fi / Hotspot / ZeroTier VPN works directly!", True, (200, 212, 228)), (418, 372))
            return

        if state == "TRACKS":
            t_shd = self.font_large.render("SELECT TRACK (FRLMODS)", True, (15, 15, 18))
            t_txt = self.font_large.render("SELECT TRACK (FRLMODS)", True, (255, 220, 55))
            s.blit(t_shd, (26, 18))
            s.blit(t_txt, (24, 16))

            self.track_buttons = []
            for idx, spec in enumerate(TRACK_CATALOG):
                btn_y = 66 + idx * 54
                self.track_buttons.append((
                    spec["id"],
                    self._draw_fr_button((24, btn_y, 280, 44), spec["name"], menu_sel == idx),
                ))
            self.track_buttons.append((
                "BACK",
                self._draw_fr_button((24, 66 + len(TRACK_CATALOG) * 54 + 8, 280, 44), "RACE THIS TRACK", menu_sel == len(TRACK_CATALOG), icon="PLAY"),
            ))

            # Right-side Track Info & Layout Preview Card
            self._draw_panel((340, 66, 650, 390), alpha=205, border_col=(255, 215, 55, 220))
            name_surf = self.font_large.render(self.track.name, True, (255, 220, 55))
            sub_surf = self.font_small.render(self.track.subtitle, True, (235, 240, 248))
            len_surf = self.font_med.render(
                f"LENGTH: {int(self.track.total_length)} m   |   CLIP ZONES: {len(self.track.clip_zones)}   |   WIDTH: {self.track.ROAD_HALF_WIDTH * 2:.1f} m",
                True, (130, 225, 255),
            )
            s.blit(name_surf, (366, 84))
            s.blit(sub_surf, (366, 122))
            s.blit(len_surf, (366, 150))

            # Big crisp track shape preview
            pv_x, pv_y, pv_w, pv_h = 420, 185, 480, 245
            span_x = max(1.0, self.map_max_x - self.map_min_x)
            span_z = max(1.0, self.map_max_z - self.map_min_z)
            sc = min((pv_w - 20) / span_x, (pv_h - 20) / span_z)
            ox = pv_x + (pv_w - span_x * sc) * 0.5
            oy = pv_y + (pv_h - span_z * sc) * 0.5
            pts_pv = [
                (int(ox + (float(self.track.points[i].pos[0]) - self.map_min_x) * sc),
                 int(oy + (float(self.track.points[i].pos[2]) - self.map_min_z) * sc))
                for i in range(0, self.track.num_samples, 3)
            ]
            if len(pts_pv) > 2:
                pygame.draw.lines(s, (235, 240, 248), True, pts_pv, 8)
                pygame.draw.circle(s, (255, 65, 85), pts_pv[0], 7)
            for cz in self.track.clip_zones:
                cx = int(ox + (float(cz.pos[0]) - self.map_min_x) * sc)
                cy = int(oy + (float(cz.pos[2]) - self.map_min_z) * sc)
                pygame.draw.circle(s, (255, 210, 40), (cx, cy), 5)
            return

        if state == "GARAGE":
            info = garage_info or {}
            t_shd = self.font_large.render("GARAGE CUSTOMIZE", True, (15, 15, 18))
            t_txt = self.font_large.render("GARAGE CUSTOMIZE", True, (255, 220, 55))
            s.blit(t_shd, (26, 20))
            s.blit(t_txt, (24, 18))

            self.garage_buttons = [
                ("MODEL", self._draw_fr_button((24, 72, 380, 44), f"CAR: {info.get('model', 'PORSCHE 930')}", menu_sel == 0)),
                ("PAINT", self._draw_fr_button((24, 126, 380, 44), f"PAINT: {info.get('paint', 'STOCK LIVERY')}", menu_sel == 1)),
                ("RIMS", self._draw_fr_button((24, 180, 380, 44), f"RIMS: {info.get('rim', 'MINT')}", menu_sel == 2)),
                ("WING", self._draw_fr_button((24, 234, 380, 44), f"WING: {info.get('wing', 'GT')}", menu_sel == 3)),
                ("NEON", self._draw_fr_button((24, 288, 380, 44), f"NEON: {info.get('neon', 'CYBER CYAN')}", menu_sel == 4)),
                ("SMOKE", self._draw_fr_button((24, 342, 380, 44), f"SMOKE: {info.get('smoke', 'WHITE')}", menu_sel == 5)),
                ("BACK", self._draw_fr_button((24, 404, 380, 46), "SAVE & BACK", menu_sel == 6, icon="BACK")),
            ]
            hint = self.font_small.render("Press [V] anytime to preview NIGHT / SUNSET / DAY lighting!", True, (255, 255, 255))
            s.blit(hint, (425, h - 34))
            return

        # --- RACING / COUNTDOWN / PAUSED / FINISHED HUD ---
        # Floating Rival Nametags (Screenshots 2 & 4!)
        for rname, lx, ly in rival_labels:
            nt_shd = self.font_small.render(rname, True, (15, 15, 18))
            nt_txt = self.font_small.render(rname, True, (255, 255, 255))
            s.blit(nt_shd, (lx - nt_txt.get_width() // 2 + 1, ly + 1))
            s.blit(nt_txt, (lx - nt_txt.get_width() // 2, ly))

        # Top-left Race Stats & Drift Cash + Rank!
        self._draw_panel((16, 14, 220, 100))
        rank_suffix = {1: "ST", 2: "ND", 3: "RD"}.get(rank, "TH")
        pos_surf = self.font_large.render(f"{rank}{rank_suffix}", True, (255, 205, 55))
        of_surf = self.font_med.render(f"/ {len(cars)}   LAP {player.lap}/3", True, (235, 240, 250))
        time_surf = self.font_mono.render(f"TIME {self._format_time(player.lap_time)}", True, (220, 235, 255))
        cash_surf = self.font_small.render(f"${player.drift_cash:,}  |  RANK {player.drift_rank}", True, (110, 245, 165))
        s.blit(pos_surf, (28, 17))
        s.blit(of_surf, (84, 24))
        s.blit(time_surf, (28, 54))
        s.blit(cash_surf, (28, 82))

        # Anime Nitro Speed Lines around screen perimeter when boosting!
        if state == "RACING" and player.boosting:
            for li in range(18):
                ang = (li / 18.0) * 2.0 * math.pi + (self._frame_counter * 0.25)
                x0 = w * 0.5 + math.cos(ang) * (w * 0.34)
                y0 = h * 0.5 + math.sin(ang) * (h * 0.34)
                x1 = w * 0.5 + math.cos(ang) * (w * 0.55)
                y1 = h * 0.5 + math.sin(ang) * (h * 0.55)
                pygame.draw.line(s, (120, 235, 255, 175), (int(x0), int(y0)), (int(x1), int(y1)), 3)

        # Top-right FR Legends Analog Tachometer + Red Gear Square!
        self._draw_analog_tach(player, w - 98, 58)

        # Mini-map tucked cleanly below Top-Left card
        map_size = 104
        mx, my = 16, 118
        self._draw_panel((mx, my, map_size, map_size), alpha=165)
        span_x = max(1.0, self.map_max_x - self.map_min_x)
        span_z = max(1.0, self.map_max_z - self.map_min_z)
        scale = (map_size - 18) / max(span_x, span_z)
        off_x = mx + (map_size - span_x * scale) * 0.5
        off_y = my + (map_size - span_z * scale) * 0.5

        def to_map(pos: np.ndarray) -> Tuple[int, int]:
            return (int(off_x + (float(pos[0]) - self.map_min_x) * scale),
                    int(off_y + (float(pos[2]) - self.map_min_z) * scale))

        pts_2d = [to_map(self.track.points[i].pos) for i in range(0, self.track.num_samples, 4)]
        if len(pts_2d) > 2:
            pygame.draw.lines(s, (180, 190, 205, 220), True, pts_2d, 3)
        for cz in self.track.clip_zones:
            pygame.draw.circle(s, (255, 210, 40), to_map(cz.pos), 3)
        for car in cars:
            col = (255, 215, 45) if car is player else (
                int(car.body_color[0] * 255), int(car.body_color[1] * 255), int(car.body_color[2] * 255)
            )
            pygame.draw.circle(s, col, to_map(car.pos), 4 if car is player else 3)

        # Top-center Drift Angle & Score Banner
        if player.is_drifting and player.active_drift_points > 8:
            pts = int(player.active_drift_points)
            ang = int(player.drift_angle_deg)
            bw = 305
            bx = (w - bw) // 2
            self._draw_panel((bx, 14, bw, 64), alpha=205, border_col=(255, 205, 45, 220))
            t_tag = "   TANDEM!" if player.tandem_active else ""
            hdr = self.font_small.render(f"DRIFTING   {ang}°   x{player.drift_multiplier}{t_tag}", True, (255, 210, 60))
            val = self.font_large.render(f"+{pts:,}", True, (255, 255, 255))
            s.blit(hdr, (bx + (bw - hdr.get_width()) // 2, 19))
            s.blit(val, (bx + (bw - val.get_width()) // 2, 38))
        elif player.last_drift_banner_timer > 0.0:
            txt = self.font_large.render(player.last_drift_banner, True, (255, 215, 60))
            bw = txt.get_width() + 34
            bx = (w - bw) // 2
            self._draw_panel((bx, 16, bw, 44), alpha=200, border_col=(255, 215, 60, 200))
            s.blit(txt, (bx + 17, 22))

        if player.clip_banner_timer > 0.0:
            ctxt = self.font_med.render(player.clip_banner, True, (255, 240, 80))
            s.blit(ctxt, ((w - ctxt.get_width()) // 2, 86))

        # Bottom-left Tire Grip Bar + Drift Pts (Screenshot 2!)
        self._draw_panel((16, h - 74, 345, 60), alpha=190)
        # Tire icon
        pygame.draw.circle(s, (245, 245, 245), (38, h - 52), 13, 3)
        pygame.draw.circle(s, (20, 20, 24), (38, h - 52), 9, 2)
        # Tire wear bar (green -> yellow -> red)
        tw_w = 100
        pygame.draw.rect(s, (34, 38, 46), (58, h - 58, tw_w, 12))
        fill_tw = int(tw_w * (player.tire_health / 100.0))
        t_col = (70, 220, 95) if player.tire_health > 55 else ((245, 200, 45) if player.tire_health > 30 else (235, 55, 55))
        if fill_tw > 0:
            pygame.draw.rect(s, t_col, (58, h - 58, fill_tw, 12))
        pygame.draw.rect(s, (235, 235, 240), (58, h - 58, tw_w, 12), 2)

        d_total = self.font_med.render(f"DRIFT: {player.total_drift_score:,}", True, (255, 215, 65))
        s.blit(d_total, (172, h - 62))
        hint_lbl = self.font_small.render(
            f"[C] {self.CAMERA_MODES[self.camera_mode_idx]} | [V] {self.ENV_MODES[self.env_mode_idx]} | [T] TOUCH",
            True, (205, 215, 228),
        )
        s.blit(hint_lbl, (26, h - 34))

        # Bottom-right Nitro Bar
        self._draw_panel((w - 196, h - 46, 180, 32), alpha=190)
        nlbl = self.font_small.render("NITRO", True, (110, 230, 255))
        s.blit(nlbl, (w - 186, h - 38))
        pygame.draw.rect(s, (36, 42, 54), (w - 134, h - 35, 108, 10), border_radius=4)
        nw = int(108 * (player.nitro / 100.0))
        if nw > 0:
            ncol = (255, 155, 30) if player.boosting else (40, 220, 255)
            pygame.draw.rect(s, ncol, (w - 134, h - 35, nw, 10), border_radius=4)

        # Mobile Touch Controls Overlay (Toggle with [T])
        if state == "RACING" and touch_enabled:
            ta = touch_active or {}
            btn_labels = {
                "LEFT":  ("◀", (55, 62, 78)),
                "RIGHT": ("▶", (55, 62, 78)),
                "DRIFT": ("DRIFT", (210, 60, 65)),
                "NITRO": ("NITRO", (35, 165, 225)),
                "BRAKE": ("BRK", (165, 55, 55)),
                "GAS":   ("GAS", (45, 165, 85)),
                "CAM":   ("CAM", (45, 52, 68)),
                "SKY":   ("SKY", (65, 52, 95)),
                "PAUSE": ("II", (45, 52, 68)),
            }
            for k, rect in self.touch_rects.items():
                lbl, base_rgb = btn_labels[k]
                pressed = bool(ta.get(k, False))
                alpha = 215 if pressed else 140
                fill_rgb = (min(255, base_rgb[0] + 55), min(255, base_rgb[1] + 55), min(255, base_rgb[2] + 55)) if pressed else base_rgb
                pygame.draw.rect(s, (*fill_rgb, alpha), rect, border_radius=10)
                pygame.draw.rect(s, (255, 255, 255, 185 if pressed else 110), rect, 2, border_radius=10)
                if k == "LEFT":
                    cx, cy = rect.centerx, rect.centery
                    pygame.draw.polygon(s, (255, 255, 255), [(cx - 14, cy), (cx + 10, cy - 13), (cx + 10, cy + 13)])
                elif k == "RIGHT":
                    cx, cy = rect.centerx, rect.centery
                    pygame.draw.polygon(s, (255, 255, 255), [(cx + 14, cy), (cx - 10, cy - 13), (cx - 10, cy + 13)])
                else:
                    fnt = self.font_small if len(lbl) > 2 else self.font_med
                    t_s = fnt.render(lbl, True, (255, 255, 255))
                    s.blit(t_s, (rect.x + (rect.w - t_s.get_width()) // 2, rect.y + (rect.h - t_s.get_height()) // 2))

        # Overlays
        if state == "COUNTDOWN":
            label = "GO!" if countdown_val <= 0.6 else str(int(math.ceil(countdown_val - 0.6)))
            col = (80, 255, 130) if label == "GO!" else (255, 215, 60)
            c_surf = self.font_title.render(label, True, col)
            s.blit(c_surf, ((w - c_surf.get_width()) // 2, h // 2 - 42))
        elif state == "CONTROLS":
            self._draw_center_card(
                title="CONTROLS & TIPS",
                subtitle="How to Drift Like FR Legends",
                lines=[
                    "W / Up Arrow       Throttle",
                    "S / Down Arrow     Brake / Reverse",
                    "A / D or Left/Right Steer & Counter-Steer",
                    "SPACE              E-Brake Drift (Hit Yellow Clip Zones!)",
                    "SHIFT              Nitro Boost (Warp Speed!)",
                    "C / V / T / M      Camera / Night-Sunset-Day / Touch / Mute",
                ],
                prompt="PRESS ESC OR ENTER TO RETURN",
                accent=(255, 215, 55),
            )
        elif state == "PAUSED":
            self._draw_center_card(
                title="PAUSED",
                subtitle="Drift Park Pit Lane",
                lines=["ESC / ENTER    Resume", "R              Restart Race", "M              Return to Main Menu", "Q              Quit"],
                prompt="PRESS ESC TO RESUME",
                accent=(255, 215, 55),
            )
        elif state == "FINISHED":
            best = self._format_time(player.best_lap) if player.best_lap else "--:--.--"
            self._draw_center_card(
                title=f"FINISH #{rank}!",
                subtitle=f"Total Time: {self._format_time(player.total_race_time)}",
                lines=[
                    f"Best Lap:         {best}",
                    f"Drift Points:     {player.total_drift_score:,}",
                    f"Total Score:      {player.total_drift_score + max(0, (4 - rank) * 1500):,}",
                ],
                prompt="PRESS R OR ENTER TO RACE AGAIN",
                accent=(95, 245, 150),
            )

    def _draw_center_card(self, title: str, subtitle: str, lines: List[str], prompt: str, accent: Tuple[int, int, int]) -> None:
        w, h = self.HUD_W, self.HUD_H
        cw, ch = 460, 285
        cx, cy = (w - cw) // 2, (h - ch) // 2
        self._draw_panel((cx, cy, cw, ch), alpha=228, border_col=(*accent, 220))
        t_surf = self.font_large.render(title, True, accent)
        sub_surf = self.font_small.render(subtitle, True, (205, 215, 230))
        self.hud_surface.blit(t_surf, (cx + (cw - t_surf.get_width()) // 2, cy + 16))
        self.hud_surface.blit(sub_surf, (cx + (cw - sub_surf.get_width()) // 2, cy + 52))
        ly = cy + 86
        for line in lines:
            l_surf = self.font_small.render(line, True, (232, 238, 248))
            self.hud_surface.blit(l_surf, (cx + 42, ly))
            ly += 24
        p_surf = self.font_med.render(prompt, True, (255, 255, 255))
        self.hud_surface.blit(p_surf, (cx + (cw - p_surf.get_width()) // 2, cy + ch - 40))

    def _upload_hud(self) -> None:
        raw = pygame.image.tobytes(self.hud_surface, "RGBA", False)
        glBindTexture(GL_TEXTURE_2D, self.hud_tex)
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.HUD_W, self.HUD_H, GL_RGBA, GL_UNSIGNED_BYTE, raw)

    def _draw_hud_quad(
        self,
        state: str = "RACING",
        show_banner: bool = False,
        rival_labels: List[Tuple[str, int, int]] | None = None,
        touch_enabled: bool = True,
        player_boosting: bool = False,
    ) -> None:
        if self.use_gles2:
            self._draw_hud_quad_gles2(state, show_banner, rival_labels, touch_enabled, player_boosting)
            return
        glDisable(GL_LIGHTING)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_FOG)
        glDisable(GL_CULL_FACE)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0.0, float(self.width), float(self.height), 0.0, -1.0, 1.0)

        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glBindTexture(GL_TEXTURE_2D, self.hud_tex)
        glColor4f(1.0, 1.0, 1.0, 1.0)

        sx = self.width / self.HUD_W
        sy = self.height / self.HUD_H

        def emit_rect(rx: float, ry: float, rw: float, rh: float) -> None:
            u0, v0 = rx / self.HUD_W, ry / self.HUD_H
            u1, v1 = (rx + rw) / self.HUD_W, (ry + rh) / self.HUD_H
            x0, y0 = rx * sx, ry * sy
            x1, y1 = (rx + rw) * sx, (ry + rh) * sy
            glTexCoord2f(u0, v0); glVertex3f(x0, y0, 0.0)
            glTexCoord2f(u1, v0); glVertex3f(x1, y0, 0.0)
            glTexCoord2f(u1, v1); glVertex3f(x1, y1, 0.0)
            glTexCoord2f(u0, v1); glVertex3f(x0, y1, 0.0)

        glBegin(GL_QUADS)
        if state != "RACING" or player_boosting:
            emit_rect(0.0, 0.0, float(self.HUD_W), float(self.HUD_H))
        else:
            emit_rect(12.0, 12.0, 224.0, 216.0)                     # Top-left card + mini-map
            emit_rect(self.HUD_W - 155.0, 8.0, 145.0, 104.0)         # Top-right analog tach + gear
            emit_rect(12.0, self.HUD_H - 78.0, 354.0, 66.0)          # Bottom-left tire wear + drift pts
            emit_rect(self.HUD_W - 200.0, self.HUD_H - 50.0, 188.0, 38.0)  # Bottom-right nitro bar
            if show_banner:
                emit_rect(280.0, 12.0, 464.0, 100.0)
            if rival_labels:
                for _, lx, ly in rival_labels:
                    emit_rect(max(0.0, lx - 60.0), max(0.0, ly - 4.0), 120.0, 24.0)
            if touch_enabled:
                emit_rect(14.0, self.HUD_H - 154.0, 174.0, 74.0)             # LEFT + RIGHT touch
                emit_rect(self.HUD_W - 262.0, self.HUD_H - 194.0, 252.0, 142.0)  # GAS/BRK/DRIFT/NITRO
                emit_rect(240.0, 10.0, 162.0, 36.0)                          # CAM + SKY buttons
                emit_rect(self.HUD_W - 230.0, 10.0, 82.0, 36.0)              # PAUSE button
        glEnd()

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        glDisable(GL_TEXTURE_2D)
        glEnable(GL_CULL_FACE)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_FOG)

    def _draw_hud_quad_gles2(
        self,
        state: str = "RACING",
        show_banner: bool = False,
        rival_labels: List[Tuple[str, int, int]] | None = None,
        touch_enabled: bool = True,
        player_boosting: bool = False,
    ) -> None:
        assert self.gles2 is not None and self.hud_tex is not None
        sx = self.width / self.HUD_W
        sy = self.height / self.HUD_H
        tris: List[Tuple[float, float, float, float]] = []

        def emit_rect(rx: float, ry: float, rw: float, rh: float) -> None:
            u0, v0 = rx / self.HUD_W, ry / self.HUD_H
            u1, v1 = (rx + rw) / self.HUD_W, (ry + rh) / self.HUD_H
            x0, y0 = rx * sx, ry * sy
            x1, y1 = (rx + rw) * sx, (ry + rh) * sy
            tris.extend((
                (x0, y0, u0, v0),
                (x1, y0, u1, v0),
                (x1, y1, u1, v1),
                (x0, y0, u0, v0),
                (x1, y1, u1, v1),
                (x0, y1, u0, v1),
            ))

        if state != "RACING" or player_boosting:
            emit_rect(0.0, 0.0, float(self.HUD_W), float(self.HUD_H))
        else:
            emit_rect(12.0, 12.0, 224.0, 216.0)
            emit_rect(self.HUD_W - 155.0, 8.0, 145.0, 104.0)
            emit_rect(12.0, self.HUD_H - 78.0, 354.0, 66.0)
            emit_rect(self.HUD_W - 200.0, self.HUD_H - 50.0, 188.0, 38.0)
            if show_banner:
                emit_rect(280.0, 12.0, 464.0, 100.0)
            if rival_labels:
                for _, lx, ly in rival_labels:
                    emit_rect(max(0.0, lx - 60.0), max(0.0, ly - 4.0), 120.0, 24.0)
            if touch_enabled:
                emit_rect(14.0, self.HUD_H - 154.0, 174.0, 74.0)
                emit_rect(self.HUD_W - 262.0, self.HUD_H - 194.0, 252.0, 142.0)
                emit_rect(240.0, 10.0, 162.0, 36.0)
                emit_rect(self.HUD_W - 230.0, 10.0, 82.0, 36.0)

        self.gles2.draw_hud_triangles(np.asarray(tris, dtype=np.float32), self.hud_tex, self.width, self.height)
