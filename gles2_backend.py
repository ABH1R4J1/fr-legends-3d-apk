"""OpenGL ES 2.0 / GLSL 1.20 shader & VBO rendering backend for Android + Desktop."""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


IS_ANDROID = (
    ("ANDROID_ARGUMENT" in os.environ)
    or ("ANDROID_BOOTLOGO" in os.environ)
    or ("ANDROID_PRIVATE" in os.environ)
    or ("P4A_MINSDK" in os.environ)
    or (sys.platform == "android")
)


class _AndroidGLES2Shim:
    """Zero-dependency ctypes wrapper around Android libGLESv2.so (avoids PyOpenGL platform crashes)."""

    GL_FALSE = 0
    GL_TRUE = 1
    GL_LINES = 0x0001
    GL_TRIANGLES = 0x0004
    GL_SRC_ALPHA = 0x0302
    GL_ONE_MINUS_SRC_ALPHA = 0x0303
    GL_FRONT = 0x0404
    GL_BACK = 0x0405
    GL_CULL_FACE = 0x0B44
    GL_DEPTH_TEST = 0x0B71
    GL_BLEND = 0x0BE2
    GL_TEXTURE_2D = 0x0DE1
    GL_UNSIGNED_BYTE = 0x1401
    GL_FLOAT = 0x1406
    GL_RGBA = 0x1908
    GL_VERSION = 0x1F02
    GL_NEAREST = 0x2600
    GL_LINEAR = 0x2601
    GL_TEXTURE_MAG_FILTER = 0x2800
    GL_TEXTURE_MIN_FILTER = 0x2801
    GL_TEXTURE_WRAP_S = 0x2802
    GL_TEXTURE_WRAP_T = 0x2803
    GL_CLAMP_TO_EDGE = 0x812F
    GL_TEXTURE0 = 0x84C0
    GL_ARRAY_BUFFER = 0x8892
    GL_STATIC_DRAW = 0x88E4
    GL_DYNAMIC_DRAW = 0x88E8
    GL_FRAGMENT_SHADER = 0x8B30
    GL_VERTEX_SHADER = 0x8B31
    GL_COMPILE_STATUS = 0x8B81
    GL_LINK_STATUS = 0x8B82
    GL_DEPTH_BUFFER_BIT = 0x00000100
    GL_COLOR_BUFFER_BIT = 0x00004000

    def __init__(self, lib_path: Optional[str] = None) -> None:
        if lib_path is not None:
            lib = ctypes.CDLL(lib_path)
        else:
            found = ctypes.util.find_library("GLESv2") or "libGLESv2.so"
            lib = ctypes.CDLL(found)
        self._lib = lib

        c_int = ctypes.c_int
        c_uint = ctypes.c_uint
        c_float = ctypes.c_float
        c_ubyte = ctypes.c_ubyte
        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_ssize_p = ctypes.c_ssize_t

        def bind(name: str, argtypes: list, restype=None):
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        self._glGetString = bind("glGetString", [c_uint], c_char_p)
        self.glViewport = bind("glViewport", [c_int, c_int, c_int, c_int])
        self.glClearColor = bind("glClearColor", [c_float, c_float, c_float, c_float])
        self.glClear = bind("glClear", [c_uint])
        self.glEnable = bind("glEnable", [c_uint])
        self.glDisable = bind("glDisable", [c_uint])
        self.glCullFace = bind("glCullFace", [c_uint])
        self.glBlendFunc = bind("glBlendFunc", [c_uint, c_uint])
        self._glDepthMask = bind("glDepthMask", [c_ubyte])

        self.glCreateShader = bind("glCreateShader", [c_uint], c_uint)
        self._glShaderSource = bind("glShaderSource", [c_uint, c_int, ctypes.POINTER(c_char_p), ctypes.POINTER(c_int)])
        self.glCompileShader = bind("glCompileShader", [c_uint])
        self._glGetShaderiv = bind("glGetShaderiv", [c_uint, c_uint, ctypes.POINTER(c_int)])
        self._glGetShaderInfoLog = bind("glGetShaderInfoLog", [c_uint, c_int, ctypes.POINTER(c_int), c_char_p])

        self.glCreateProgram = bind("glCreateProgram", [], c_uint)
        self.glAttachShader = bind("glAttachShader", [c_uint, c_uint])
        self.glLinkProgram = bind("glLinkProgram", [c_uint])
        self._glGetProgramiv = bind("glGetProgramiv", [c_uint, c_uint, ctypes.POINTER(c_int)])
        self._glGetProgramInfoLog = bind("glGetProgramInfoLog", [c_uint, c_int, ctypes.POINTER(c_int), c_char_p])
        self.glDeleteShader = bind("glDeleteShader", [c_uint])
        self.glUseProgram = bind("glUseProgram", [c_uint])

        self._glGetAttribLocation = bind("glGetAttribLocation", [c_uint, c_char_p], c_int)
        self._glGetUniformLocation = bind("glGetUniformLocation", [c_uint, c_char_p], c_int)

        self.glUniform1f = bind("glUniform1f", [c_int, c_float])
        self.glUniform1i = bind("glUniform1i", [c_int, c_int])
        self._glUniform3fv = bind("glUniform3fv", [c_int, c_int, ctypes.POINTER(c_float)])
        self.glUniform4f = bind("glUniform4f", [c_int, c_float, c_float, c_float, c_float])
        self._glUniformMatrix4fv = bind("glUniformMatrix4fv", [c_int, c_int, c_ubyte, ctypes.POINTER(c_float)])

        self.glEnableVertexAttribArray = bind("glEnableVertexAttribArray", [c_uint])
        self.glDisableVertexAttribArray = bind("glDisableVertexAttribArray", [c_uint])
        self._glVertexAttribPointer = bind("glVertexAttribPointer", [c_uint, c_int, c_uint, c_ubyte, c_int, c_void_p])

        self._glGenBuffers = bind("glGenBuffers", [c_int, ctypes.POINTER(c_uint)])
        self._glDeleteBuffers = bind("glDeleteBuffers", [c_int, ctypes.POINTER(c_uint)])
        self.glBindBuffer = bind("glBindBuffer", [c_uint, c_uint])
        self._glBufferData = bind("glBufferData", [c_uint, c_ssize_p, c_void_p, c_uint])
        self.glDrawArrays = bind("glDrawArrays", [c_uint, c_int, c_int])

        self._glGenTextures = bind("glGenTextures", [c_int, ctypes.POINTER(c_uint)])
        self.glBindTexture = bind("glBindTexture", [c_uint, c_uint])
        self.glActiveTexture = bind("glActiveTexture", [c_uint])
        self.glTexParameteri = bind("glTexParameteri", [c_uint, c_uint, c_int])
        self._glTexImage2D = bind("glTexImage2D", [c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p])
        self._glTexSubImage2D = bind("glTexSubImage2D", [c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p])

    def glGetString(self, name: int):
        return self._glGetString(name)

    def glDepthMask(self, flag: bool) -> None:
        self._glDepthMask(1 if flag else 0)

    def glShaderSource(self, shader: int, src: str) -> None:
        raw = src.encode("utf-8")
        c_buf = ctypes.c_char_p(raw)
        arr = (ctypes.c_char_p * 1)(c_buf)
        length = ctypes.c_int(len(raw))
        self._glShaderSource(shader, 1, arr, ctypes.byref(length))

    def glGetShaderiv(self, shader: int, pname: int) -> int:
        val = ctypes.c_int(0)
        self._glGetShaderiv(shader, pname, ctypes.byref(val))
        return int(val.value)

    def glGetShaderInfoLog(self, shader: int) -> bytes:
        buf = ctypes.create_string_buffer(2048)
        ln = ctypes.c_int(0)
        self._glGetShaderInfoLog(shader, 2048, ctypes.byref(ln), buf)
        return buf.raw[:ln.value]

    def glGetProgramiv(self, prog: int, pname: int) -> int:
        val = ctypes.c_int(0)
        self._glGetProgramiv(prog, pname, ctypes.byref(val))
        return int(val.value)

    def glGetProgramInfoLog(self, prog: int) -> bytes:
        buf = ctypes.create_string_buffer(2048)
        ln = ctypes.c_int(0)
        self._glGetProgramInfoLog(prog, 2048, ctypes.byref(ln), buf)
        return buf.raw[:ln.value]

    def glGetAttribLocation(self, prog: int, name: str) -> int:
        return int(self._glGetAttribLocation(prog, name.encode("ascii")))

    def glGetUniformLocation(self, prog: int, name: str) -> int:
        return int(self._glGetUniformLocation(prog, name.encode("ascii")))

    def glUniform3fv(self, loc: int, count: int, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self._glUniform3fv(loc, count, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    def glUniformMatrix4fv(self, loc: int, count: int, transpose: int, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self._glUniformMatrix4fv(loc, count, int(transpose), a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    def glVertexAttribPointer(self, idx: int, size: int, typ: int, norm: int, stride: int, ptr) -> None:
        if isinstance(ptr, int):
            ptr = ctypes.c_void_p(ptr)
        self._glVertexAttribPointer(idx, size, typ, int(norm), stride, ptr)

    def glGenBuffers(self, n: int):
        arr = (ctypes.c_uint * n)()
        self._glGenBuffers(n, arr)
        return int(arr[0]) if n == 1 else [int(arr[i]) for i in range(n)]

    def glDeleteBuffers(self, n: int, bufs) -> None:
        arr = (ctypes.c_uint * n)(*[int(x) for x in bufs[:n]])
        self._glDeleteBuffers(n, arr)

    def glBufferData(self, target: int, size: int, data: np.ndarray, usage: int) -> None:
        a = np.ascontiguousarray(data)
        self._glBufferData(target, int(size), a.ctypes.data_as(ctypes.c_void_p), usage)

    def glGenTextures(self, n: int):
        arr = (ctypes.c_uint * n)()
        self._glGenTextures(n, arr)
        return int(arr[0]) if n == 1 else [int(arr[i]) for i in range(n)]

    def glTexImage2D(self, target, level, internalfmt, w, h, border, fmt, typ, pixels) -> None:
        buf = ctypes.c_char_p(bytes(pixels)) if isinstance(pixels, (bytes, bytearray, memoryview)) else pixels
        self._glTexImage2D(target, level, internalfmt, w, h, border, fmt, typ, ctypes.cast(buf, ctypes.c_void_p))

    def glTexSubImage2D(self, target, level, xoff, yoff, w, h, fmt, typ, pixels) -> None:
        buf = ctypes.c_char_p(bytes(pixels)) if isinstance(pixels, (bytes, bytearray, memoryview)) else pixels
        self._glTexSubImage2D(target, level, xoff, yoff, w, h, fmt, typ, ctypes.cast(buf, ctypes.c_void_p))


if IS_ANDROID:
    gl = _AndroidGLES2Shim()
else:
    import OpenGL  # type: ignore
    OpenGL.ERROR_CHECKING = False
    import OpenGL.GL as gl  # type: ignore


def is_android_env() -> bool:
    return IS_ANDROID


def detect_gl_version() -> Tuple[int, int, bool]:
    """Return (major, minor, is_es) from the active OpenGL context."""
    try:
        raw = gl.glGetString(gl.GL_VERSION)
        if not raw:
            return (2, 0, True) if IS_ANDROID else (1, 1, False)
        ver_str = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
    except Exception:
        return (2, 0, True) if IS_ANDROID else (1, 1, False)

    is_es = ("OpenGL ES" in ver_str) or IS_ANDROID
    cleaned = ver_str.replace("OpenGL ES", "").replace("CM", "").strip()
    major, minor = (2, 0) if IS_ANDROID else (1, 1)
    for token in cleaned.split():
        parts = token.split(".")
        if len(parts) >= 2 and parts[0].isdigit():
            major = int(parts[0])
            digits = "".join(ch for ch in parts[1] if ch.isdigit())
            minor = int(digits) if digits else 0
            break
    return (major, minor, is_es)


# ---------------------------------------------------------------------------
# Pure NumPy 4x4 Matrix Math (GLES2 requires transpose=GL_FALSE)
# ---------------------------------------------------------------------------

def mat4_identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def mat4_perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(1e-4, aspect)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def mat4_look_at(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = center.astype(np.float32) - eye.astype(np.float32)
    fn = float(np.linalg.norm(f))
    if fn > 1e-6:
        f = f / fn
    u = up.astype(np.float32)
    s = np.cross(f, u)
    sn = float(np.linalg.norm(s))
    if sn > 1e-6:
        s = s / sn
    u_ortho = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u_ortho
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u_ortho, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def mat4_translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def mat4_scale(sx: float, sy: float, sz: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = sx
    m[1, 1] = sy
    m[2, 2] = sz
    return m


def mat4_rotate(angle_deg: float, ax: float, ay: float, az: float) -> np.ndarray:
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-6:
        return mat4_identity()
    x, y, z = ax / n, ay / n, az / n
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    t = 1.0 - c
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = t * x * x + c
    m[0, 1] = t * x * y - s * z
    m[0, 2] = t * x * z + s * y
    m[1, 0] = t * x * y + s * z
    m[1, 1] = t * y * y + c
    m[1, 2] = t * y * z - s * x
    m[2, 0] = t * x * z - s * y
    m[2, 1] = t * y * z + s * x
    m[2, 2] = t * z * z + c
    return m


def project_point(
    obj_xyz: Tuple[float, float, float],
    mv: np.ndarray,
    proj: np.ndarray,
    viewport: Tuple[int, int, int, int],
) -> Optional[Tuple[float, float, float]]:
    """Pure-NumPy replacement for gluProject returning (win_x, win_y, win_z)."""
    v = np.array([obj_xyz[0], obj_xyz[1], obj_xyz[2], 1.0], dtype=np.float32)
    clip = proj @ (mv @ v)
    w = float(clip[3])
    if abs(w) < 1e-6:
        return None
    ndc_x = float(clip[0]) / w
    ndc_y = float(clip[1]) / w
    ndc_z = float(clip[2]) / w
    vx, vy, vw, vh = viewport
    win_x = vx + (ndc_x * 0.5 + 0.5) * vw
    win_y = vy + (ndc_y * 0.5 + 0.5) * vh
    win_z = ndc_z * 0.5 + 0.5
    return (win_x, win_y, win_z)


# ---------------------------------------------------------------------------
# Shader Sources (Valid GLSL ES 1.00 & Desktop GLSL 1.20)
# ---------------------------------------------------------------------------

_SCENE_VERT_BODY = """
attribute vec3 a_pos;
attribute vec3 a_norm;
attribute vec4 a_col;

uniform mat4 u_mvp;
uniform mat4 u_model;

varying vec3 v_world_pos;
varying vec3 v_norm;
varying vec4 v_col;

void main() {
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world_pos = wp.xyz;
    v_norm = mat3(u_model) * a_norm;
    v_col = a_col;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_SCENE_FRAG_BODY = """
varying vec3 v_world_pos;
varying vec3 v_norm;
varying vec4 v_col;

uniform vec3 u_light_dir;
uniform vec3 u_ambient;
uniform vec3 u_diffuse;
uniform float u_use_lighting;
uniform float u_use_fog;
uniform vec3 u_fog_color;
uniform float u_fog_start;
uniform float u_fog_end;
uniform vec3 u_cam_pos;
uniform vec4 u_tint;

void main() {
    vec4 base = v_col * u_tint;
    vec3 rgb = base.rgb;
    if (u_use_lighting > 0.5) {
        vec3 n = normalize(v_norm);
        float ndotl = max(dot(n, normalize(u_light_dir)), 0.0);
        vec3 lit = u_ambient + u_diffuse * ndotl;
        rgb = rgb * clamp(lit, 0.0, 1.35);
    }
    if (u_use_fog > 0.5) {
        float dist = length(v_world_pos - u_cam_pos);
        float fog_f = clamp((dist - u_fog_start) / max(1.0, (u_fog_end - u_fog_start)), 0.0, 1.0);
        rgb = mix(rgb, u_fog_color, fog_f);
    }
    gl_FragColor = vec4(rgb, base.a);
}
"""

_HUD_VERT_BODY = """
attribute vec2 a_pos;
attribute vec2 a_uv;

uniform mat4 u_ortho;

varying vec2 v_uv;

void main() {
    v_uv = a_uv;
    gl_Position = u_ortho * vec4(a_pos, 0.0, 1.0);
}
"""

_HUD_FRAG_BODY = """
varying vec2 v_uv;
uniform sampler2D u_tex;

void main() {
    gl_FragColor = texture2D(u_tex, v_uv);
}
"""


def _compile_shader(src: str, stype: int) -> int:
    sid = int(gl.glCreateShader(stype))
    gl.glShaderSource(sid, src)
    gl.glCompileShader(sid)
    ok = gl.glGetShaderiv(sid, gl.GL_COMPILE_STATUS)
    if not ok:
        log = gl.glGetShaderInfoLog(sid)
        raise RuntimeError(f"Shader compile error: {log}")
    return sid


def _link_program(vert_src: str, frag_src: str) -> int:
    vs = _compile_shader(vert_src, gl.GL_VERTEX_SHADER)
    fs = _compile_shader(frag_src, gl.GL_FRAGMENT_SHADER)
    pid = int(gl.glCreateProgram())
    gl.glAttachShader(pid, vs)
    gl.glAttachShader(pid, fs)
    gl.glLinkProgram(pid)
    ok = gl.glGetProgramiv(pid, gl.GL_LINK_STATUS)
    if not ok:
        log = gl.glGetProgramInfoLog(pid)
        raise RuntimeError(f"Program link error: {log}")
    gl.glDeleteShader(vs)
    gl.glDeleteShader(fs)
    return pid


# ---------------------------------------------------------------------------
# GPU VBO Meshes & State-grouped Recorder
# ---------------------------------------------------------------------------

STRIDE_BYTES = 10 * 4  # x,y,z, nx,ny,nz, r,g,b,a


@dataclass
class MeshSegment:
    gl_mode: int
    use_lighting: bool
    cull_face: Optional[int]  # GL_BACK, GL_FRONT, or None
    vbo: int
    vert_count: int


def _gen_buffer() -> int:
    buf = gl.glGenBuffers(1)
    if hasattr(buf, "__len__"):
        return int(buf[0])
    return int(buf)


class VBOMesh:
    """Static cached mesh stored in GPU vertex buffer objects."""

    def __init__(self, segments: List[MeshSegment]) -> None:
        self.segments = segments

    def delete(self) -> None:
        for seg in self.segments:
            if seg.vbo:
                try:
                    gl.glDeleteBuffers(1, np.array([seg.vbo], dtype=np.uint32))
                except Exception:
                    pass
        self.segments.clear()


class MeshRecorder:
    """Records procedural GL calls + NumPy arrays into merged GPU VBO segments."""

    def __init__(self) -> None:
        self._mat_stack: List[np.ndarray] = [mat4_identity()]
        self._color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
        self._normal: Tuple[float, float, float] = (0.0, 1.0, 0.0)
        self._lighting: bool = True
        self._cull: Optional[int] = gl.GL_BACK

        self._cur_mode: Optional[str] = None
        self._cur_verts: List[Tuple[float, ...]] = []
        self._chunks: List[Tuple[int, bool, Optional[int], np.ndarray]] = []

    def push(self) -> None:
        self._mat_stack.append(self._mat_stack[-1].copy())

    def pop(self) -> None:
        if len(self._mat_stack) > 1:
            self._mat_stack.pop()

    def translate(self, x: float, y: float, z: float) -> None:
        self._mat_stack[-1] = self._mat_stack[-1] @ mat4_translate(x, y, z)

    def rotate(self, deg: float, ax: float, ay: float, az: float) -> None:
        self._mat_stack[-1] = self._mat_stack[-1] @ mat4_rotate(deg, ax, ay, az)

    def scale(self, sx: float, sy: float, sz: float) -> None:
        self._mat_stack[-1] = self._mat_stack[-1] @ mat4_scale(sx, sy, sz)

    def color(self, r: float, g: float, b: float, a: float = 1.0) -> None:
        self._color = (float(r), float(g), float(b), float(a))

    def normal(self, nx: float, ny: float, nz: float) -> None:
        self._normal = (float(nx), float(ny), float(nz))

    def set_lighting(self, enabled: bool) -> None:
        self._lighting = enabled

    def set_cull(self, cull_mode: Optional[int]) -> None:
        self._cull = cull_mode

    def begin(self, mode: str) -> None:
        self._cur_mode = mode
        self._cur_verts = []

    def vertex(self, x: float, y: float, z: float) -> None:
        nx, ny, nz = self._normal
        r, g, b, a = self._color
        self._cur_verts.append((float(x), float(y), float(z), nx, ny, nz, r, g, b, a))

    def end(self) -> None:
        if not self._cur_verts or self._cur_mode is None:
            self._cur_mode = None
            return
        arr = np.asarray(self._cur_verts, dtype=np.float32)
        if self._cur_mode == "QUADS":
            n_q = (len(arr) // 4) * 4
            if n_q == 0:
                self._cur_mode = None
                return
            q = arr[:n_q].reshape(-1, 4, 10)
            tri = np.empty((len(q) * 6, 10), dtype=np.float32)
            tri[0::6] = q[:, 0]
            tri[1::6] = q[:, 1]
            tri[2::6] = q[:, 2]
            tri[3::6] = q[:, 0]
            tri[4::6] = q[:, 2]
            tri[5::6] = q[:, 3]
            arr = tri
            gl_mode = gl.GL_TRIANGLES
        elif self._cur_mode == "LINES":
            gl_mode = gl.GL_LINES
        else:
            gl_mode = gl.GL_TRIANGLES

        self._push_transformed_chunk(gl_mode, arr)
        self._cur_mode = None
        self._cur_verts = []

    def emit_triangle_arrays(
        self,
        verts: np.ndarray,
        norms: np.ndarray,
        colors: np.ndarray,
        alpha: float = 1.0,
    ) -> None:
        n = len(verts)
        if n == 0:
            return
        arr = np.empty((n, 10), dtype=np.float32)
        arr[:, 0:3] = verts
        arr[:, 3:6] = norms
        arr[:, 6:9] = colors
        arr[:, 9] = alpha
        self._push_transformed_chunk(gl.GL_TRIANGLES, arr)

    def _push_transformed_chunk(self, gl_mode: int, arr: np.ndarray) -> None:
        m = self._mat_stack[-1]
        if not np.allclose(m, np.eye(4, dtype=np.float32), atol=1e-6):
            pos4 = np.ones((len(arr), 4), dtype=np.float32)
            pos4[:, :3] = arr[:, :3]
            arr[:, :3] = (pos4 @ m.T)[:, :3]
            m3 = m[:3, :3]
            try:
                norm_mat = np.linalg.inv(m3).T
            except np.linalg.LinAlgError:
                norm_mat = m3
            nrm = arr[:, 3:6] @ norm_mat.T
            nl = np.linalg.norm(nrm, axis=1, keepdims=True)
            arr[:, 3:6] = np.where(nl > 1e-6, nrm / np.maximum(1e-6, nl), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        self._chunks.append((gl_mode, self._lighting, self._cull, arr))

    def finish(self) -> VBOMesh:
        if not self._chunks:
            return VBOMesh([])

        merged: List[Tuple[int, bool, Optional[int], List[np.ndarray]]] = []
        for gl_mode, lighting, cull, arr in self._chunks:
            if merged and merged[-1][0] == gl_mode and merged[-1][1] == lighting and merged[-1][2] == cull:
                merged[-1][3].append(arr)
            else:
                merged.append((gl_mode, lighting, cull, [arr]))

        segments: List[MeshSegment] = []
        for gl_mode, lighting, cull, parts in merged:
            data = np.ascontiguousarray(np.vstack(parts), dtype=np.float32)
            vbo = _gen_buffer()
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, data.nbytes, data, gl.GL_STATIC_DRAW)
            segments.append(MeshSegment(gl_mode, lighting, cull, vbo, len(data)))
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        self._chunks.clear()
        return VBOMesh(segments)


# ---------------------------------------------------------------------------
# Active GLES2 Pipeline State + Dynamic Renderer
# ---------------------------------------------------------------------------

class GLES2Backend:
    """Manages GLSL ES 2.0 programs, matrix stack, lighting/fog uniforms, and VBO drawing."""

    def __init__(self, is_es: bool) -> None:
        self.is_es = is_es
        header = "#version 100\nprecision mediump float;\n" if is_es else "#version 120\n"

        self.scene_prog = _link_program(header + _SCENE_VERT_BODY, header + _SCENE_FRAG_BODY)
        self.hud_prog = _link_program(header + _HUD_VERT_BODY, header + _HUD_FRAG_BODY)

        self.a_pos = gl.glGetAttribLocation(self.scene_prog, "a_pos")
        self.a_norm = gl.glGetAttribLocation(self.scene_prog, "a_norm")
        self.a_col = gl.glGetAttribLocation(self.scene_prog, "a_col")

        self.u_mvp = gl.glGetUniformLocation(self.scene_prog, "u_mvp")
        self.u_model = gl.glGetUniformLocation(self.scene_prog, "u_model")
        self.u_light_dir = gl.glGetUniformLocation(self.scene_prog, "u_light_dir")
        self.u_ambient = gl.glGetUniformLocation(self.scene_prog, "u_ambient")
        self.u_diffuse = gl.glGetUniformLocation(self.scene_prog, "u_diffuse")
        self.u_use_lighting = gl.glGetUniformLocation(self.scene_prog, "u_use_lighting")
        self.u_use_fog = gl.glGetUniformLocation(self.scene_prog, "u_use_fog")
        self.u_fog_color = gl.glGetUniformLocation(self.scene_prog, "u_fog_color")
        self.u_fog_start = gl.glGetUniformLocation(self.scene_prog, "u_fog_start")
        self.u_fog_end = gl.glGetUniformLocation(self.scene_prog, "u_fog_end")
        self.u_cam_pos = gl.glGetUniformLocation(self.scene_prog, "u_cam_pos")
        self.u_tint = gl.glGetUniformLocation(self.scene_prog, "u_tint")

        self.h_a_pos = gl.glGetAttribLocation(self.hud_prog, "a_pos")
        self.h_a_uv = gl.glGetAttribLocation(self.hud_prog, "a_uv")
        self.h_u_ortho = gl.glGetUniformLocation(self.hud_prog, "u_ortho")
        self.h_u_tex = gl.glGetUniformLocation(self.hud_prog, "u_tex")

        self.proj = mat4_identity()
        self.view = mat4_identity()
        self.model_stack: List[np.ndarray] = [mat4_identity()]
        self.ambient = (0.35, 0.38, 0.48)
        self.diffuse = (0.70, 0.72, 0.80)
        self.light_dir = (0.45, 0.85, 0.35)
        self.fog_color = (0.06, 0.08, 0.16)
        self.fog_start = 160.0
        self.fog_end = 390.0
        self.use_fog = True
        self.cam_pos = (0.0, 5.0, -12.0)

        self._dyn_vbo = _gen_buffer()
        self._hud_vbo = _gen_buffer()

    def begin_scene(
        self,
        proj: np.ndarray,
        view: np.ndarray,
        cam_pos: np.ndarray,
        ambient: Tuple[float, float, float],
        diffuse: Tuple[float, float, float],
        fog_color: Tuple[float, float, float],
    ) -> None:
        self.proj = proj
        self.view = view
        self.model_stack = [mat4_identity()]
        self.cam_pos = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        self.ambient = ambient
        self.diffuse = diffuse
        self.fog_color = fog_color
        self.use_fog = True

        gl.glUseProgram(self.scene_prog)
        gl.glUniform3fv(self.u_light_dir, 1, np.asarray(self.light_dir, dtype=np.float32))
        gl.glUniform3fv(self.u_ambient, 1, np.asarray(self.ambient, dtype=np.float32))
        gl.glUniform3fv(self.u_diffuse, 1, np.asarray(self.diffuse, dtype=np.float32))
        gl.glUniform3fv(self.u_fog_color, 1, np.asarray(self.fog_color, dtype=np.float32))
        gl.glUniform1f(self.u_fog_start, self.fog_start)
        gl.glUniform1f(self.u_fog_end, self.fog_end)
        gl.glUniform1f(self.u_use_fog, 1.0)
        gl.glUniform3fv(self.u_cam_pos, 1, np.asarray(self.cam_pos, dtype=np.float32))
        gl.glUniform4f(self.u_tint, 1.0, 1.0, 1.0, 1.0)

    def push(self) -> None:
        self.model_stack.append(self.model_stack[-1].copy())

    def pop(self) -> None:
        if len(self.model_stack) > 1:
            self.model_stack.pop()

    def translate(self, x: float, y: float, z: float) -> None:
        self.model_stack[-1] = self.model_stack[-1] @ mat4_translate(x, y, z)

    def rotate(self, deg: float, ax: float, ay: float, az: float) -> None:
        self.model_stack[-1] = self.model_stack[-1] @ mat4_rotate(deg, ax, ay, az)

    def scale(self, sx: float, sy: float, sz: float) -> None:
        self.model_stack[-1] = self.model_stack[-1] @ mat4_scale(sx, sy, sz)

    def set_fog(self, enabled: bool) -> None:
        self.use_fog = enabled
        gl.glUniform1f(self.u_use_fog, 1.0 if enabled else 0.0)

    def _upload_transforms(self, tint: Tuple[float, float, float, float]) -> None:
        model = self.model_stack[-1]
        mvp = self.proj @ (self.view @ model)
        gl.glUniformMatrix4fv(self.u_model, 1, gl.GL_FALSE, np.ascontiguousarray(model.T, dtype=np.float32))
        gl.glUniformMatrix4fv(self.u_mvp, 1, gl.GL_FALSE, np.ascontiguousarray(mvp.T, dtype=np.float32))
        gl.glUniform4f(self.u_tint, float(tint[0]), float(tint[1]), float(tint[2]), float(tint[3]))

    def draw_mesh(
        self,
        mesh: VBOMesh,
        tint: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        force_lighting: Optional[bool] = None,
        force_cull: Optional[int] = -1,
    ) -> None:
        if not mesh.segments:
            return
        self._upload_transforms(tint)

        gl.glEnableVertexAttribArray(self.a_pos)
        gl.glEnableVertexAttribArray(self.a_norm)
        gl.glEnableVertexAttribArray(self.a_col)

        for seg in mesh.segments:
            if seg.vert_count <= 0:
                continue
            use_lit = seg.use_lighting if force_lighting is None else force_lighting
            gl.glUniform1f(self.u_use_lighting, 1.0 if use_lit else 0.0)
            cull = seg.cull_face if force_cull == -1 else force_cull
            if cull is None:
                gl.glDisable(gl.GL_CULL_FACE)
            else:
                gl.glEnable(gl.GL_CULL_FACE)
                gl.glCullFace(cull)

            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, seg.vbo)
            gl.glVertexAttribPointer(self.a_pos, 3, gl.GL_FLOAT, gl.GL_FALSE, STRIDE_BYTES, ctypes.c_void_p(0))
            gl.glVertexAttribPointer(self.a_norm, 3, gl.GL_FLOAT, gl.GL_FALSE, STRIDE_BYTES, ctypes.c_void_p(12))
            gl.glVertexAttribPointer(self.a_col, 4, gl.GL_FLOAT, gl.GL_FALSE, STRIDE_BYTES, ctypes.c_void_p(24))
            gl.glDrawArrays(seg.gl_mode, 0, seg.vert_count)

        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        gl.glDisableVertexAttribArray(self.a_pos)
        gl.glDisableVertexAttribArray(self.a_norm)
        gl.glDisableVertexAttribArray(self.a_col)
        gl.glEnable(gl.GL_CULL_FACE)
        gl.glCullFace(gl.GL_BACK)

    def draw_dynamic(
        self,
        data: np.ndarray,
        gl_mode: int,
        use_lighting: bool = False,
        cull_face: Optional[int] = None,
    ) -> None:
        if len(data) == 0:
            return
        buf = np.ascontiguousarray(data, dtype=np.float32)
        self._upload_transforms((1.0, 1.0, 1.0, 1.0))
        gl.glUniform1f(self.u_use_lighting, 1.0 if use_lighting else 0.0)
        if cull_face is None:
            gl.glDisable(gl.GL_CULL_FACE)
        else:
            gl.glEnable(gl.GL_CULL_FACE)
            gl.glCullFace(cull_face)

        gl.glEnableVertexAttribArray(self.a_pos)
        gl.glEnableVertexAttribArray(self.a_norm)
        gl.glEnableVertexAttribArray(self.a_col)

        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._dyn_vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, buf.nbytes, buf, gl.GL_DYNAMIC_DRAW)
        gl.glVertexAttribPointer(self.a_pos, 3, gl.GL_FLOAT, gl.GL_FALSE, STRIDE_BYTES, ctypes.c_void_p(0))
        gl.glVertexAttribPointer(self.a_norm, 3, gl.GL_FLOAT, gl.GL_FALSE, STRIDE_BYTES, ctypes.c_void_p(12))
        gl.glVertexAttribPointer(self.a_col, 4, gl.GL_FLOAT, gl.GL_FALSE, STRIDE_BYTES, ctypes.c_void_p(24))
        gl.glDrawArrays(gl_mode, 0, len(buf))

        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        gl.glDisableVertexAttribArray(self.a_pos)
        gl.glDisableVertexAttribArray(self.a_norm)
        gl.glDisableVertexAttribArray(self.a_col)
        gl.glEnable(gl.GL_CULL_FACE)
        gl.glCullFace(gl.GL_BACK)

    def draw_hud_triangles(self, verts_uv: np.ndarray, tex_id: int, width: int, height: int) -> None:
        if len(verts_uv) == 0:
            return
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

        gl.glUseProgram(self.hud_prog)
        ortho = mat4_ortho(0.0, float(width), float(height), 0.0, -1.0, 1.0)
        gl.glUniformMatrix4fv(self.h_u_ortho, 1, gl.GL_FALSE, np.ascontiguousarray(ortho.T, dtype=np.float32))

        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex_id)
        gl.glUniform1i(self.h_u_tex, 0)

        buf = np.ascontiguousarray(verts_uv, dtype=np.float32)
        gl.glEnableVertexAttribArray(self.h_a_pos)
        gl.glEnableVertexAttribArray(self.h_a_uv)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._hud_vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, buf.nbytes, buf, gl.GL_DYNAMIC_DRAW)
        gl.glVertexAttribPointer(self.h_a_pos, 2, gl.GL_FLOAT, gl.GL_FALSE, 16, ctypes.c_void_p(0))
        gl.glVertexAttribPointer(self.h_a_uv, 2, gl.GL_FLOAT, gl.GL_FALSE, 16, ctypes.c_void_p(8))
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, len(buf))

        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        gl.glDisableVertexAttribArray(self.h_a_pos)
        gl.glDisableVertexAttribArray(self.h_a_uv)
        gl.glEnable(gl.GL_CULL_FACE)
        gl.glEnable(gl.GL_DEPTH_TEST)
