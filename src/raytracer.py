"""A small ray tracer written from scratch on top of numpy.

No rendering library, no shaders, no GPU. Analytic primitives, a pinhole
camera, point lights with shadow rays, one reflection bounce, distance fog and
a filmic tonemap. Every operation is vectorised over the whole frame, so one
frame is a handful of numpy passes and a whole animation is a loop.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-4
F32 = np.float32
INF = np.inf


def dot(a, b):
    """Dot product along the last axis. Explicit sums beat einsum here."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def length(v):
    return np.sqrt(dot(v, v))


def normalize(v):
    return v / np.maximum(length(v), 1e-12)[..., None]


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], F32)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], F32)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], F32)


class Material:
    """Surface parameters.

    albedo     diffuse colour
    spec       strength of the specular highlight
    shininess  Blinn-Phong exponent
    reflect    0 = matte, 1 = mirror
    emissive   colour added straight to the pixel
    pattern    0 = flat, 1 = floor grid lines
    """

    __slots__ = ("albedo", "spec", "shininess", "reflect", "emissive", "pattern")

    def __init__(self, albedo=(0.8, 0.8, 0.8), spec=0.25, shininess=40.0,
                 reflect=0.0, emissive=(0.0, 0.0, 0.0), pattern=0):
        self.albedo = np.asarray(albedo, F32)
        self.spec = float(spec)
        self.shininess = float(shininess)
        self.reflect = float(reflect)
        self.emissive = np.asarray(emissive, F32)
        self.pattern = int(pattern)


class Sphere:
    __slots__ = ("center", "radius", "material", "shadow")

    def __init__(self, center, radius, material, shadow=True):
        self.center = np.asarray(center, F32)
        self.radius = float(radius)
        self.material = material
        self.shadow = bool(shadow)

    def intersect(self, o, d):
        oc = o - self.center
        b = dot(d, oc)
        c = dot(oc, oc) - self.radius * self.radius
        disc = b * b - c
        sq = np.sqrt(np.maximum(disc, 0.0))
        t = np.where(-b - sq > EPS, -b - sq, -b + sq)
        return np.where((disc > 0.0) & (t > EPS), t, INF)

    def normal(self, p):
        return normalize(p - self.center)


class Box:
    """Oriented box; rot holds the box's local axes as columns."""

    __slots__ = ("center", "half", "rot", "material", "shadow")

    def __init__(self, center, half, material, rot=None, shadow=True):
        self.center = np.asarray(center, F32)
        self.half = np.asarray(half, F32)
        self.rot = np.eye(3, dtype=F32) if rot is None else np.asarray(rot, F32)
        self.material = material
        self.shadow = bool(shadow)

    def intersect(self, o, d):
        ol = (o - self.center) @ self.rot
        dl = d @ self.rot
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / dl
            t1 = (-self.half - ol) * inv
            t2 = (self.half - ol) * inv
        tmin = np.minimum(t1, t2).max(axis=-1)
        tmax = np.maximum(t1, t2).min(axis=-1)
        t = np.where(tmin > EPS, tmin, tmax)
        return np.where((tmax >= tmin) & (t > EPS), t, INF)

    def normal(self, p):
        pl = (p - self.center) @ self.rot
        axis = np.argmax(np.abs(pl) / self.half, axis=-1)[..., None]
        face = np.take_along_axis(pl, axis, -1)
        n_local = np.zeros_like(pl)
        np.put_along_axis(n_local, axis, np.sign(face), -1)
        return n_local @ self.rot.T


class Plane:
    __slots__ = ("point", "n", "material", "shadow")

    def __init__(self, point, normal, material):
        self.point = np.asarray(point, F32)
        self.n = normalize(np.asarray(normal, F32))
        self.material = material
        self.shadow = False

    def intersect(self, o, d):
        denom = dot(d, self.n)
        num = dot(self.point - o, self.n)
        safe = np.where(np.abs(denom) < 1e-7, INF, denom)
        t = num / safe
        return np.where(t > EPS, t, INF)

    def normal(self, p):
        return np.broadcast_to(self.n, p.shape).copy()


class Light:
    __slots__ = ("pos", "color", "intensity")

    def __init__(self, pos, color=(1.0, 1.0, 1.0), intensity=1.0):
        self.pos = np.asarray(pos, F32)
        self.color = np.asarray(color, F32)
        self.intensity = float(intensity)


class Camera:
    def __init__(self, pos, target, up=(0.0, 1.0, 0.0), vfov_deg=38.0):
        self.pos = np.asarray(pos, F32)
        f = normalize(np.asarray(target, F32) - self.pos)
        r = normalize(np.cross(f, np.asarray(up, F32)))
        u = np.cross(r, f)
        self.basis = (r.astype(F32), u.astype(F32), f.astype(F32))
        self.vfov_deg = float(vfov_deg)

    def rays(self, width, height, offset=(0.0, 0.0)):
        """Origins (H,W,3) and unit directions (H,W,3), one per pixel."""
        r, u, f = self.basis
        xs = ((np.arange(width, dtype=F32) + 0.5 + offset[0]) / width) * 2.0 - 1.0
        ys = 1.0 - ((np.arange(height, dtype=F32) + 0.5 + offset[1]) / height) * 2.0
        tan_half = np.tan(np.radians(self.vfov_deg) * 0.5)
        aspect = width / height
        dx = xs[None, :] * tan_half * aspect
        dy = ys[:, None] * tan_half
        d = f[None, None, :] + dx[..., None] * r[None, None, :] + dy[..., None] * u[None, None, :]
        d = normalize(d).astype(F32)
        o = np.broadcast_to(self.pos, d.shape).astype(F32).copy()
        return o, d


class Scene:
    """Primitives, lights and atmosphere, packed into arrays for fast shading."""

    def __init__(self, prims, lights, bg_top=(0.02, 0.03, 0.06),
                 bg_bottom=(0.005, 0.006, 0.01), fog=(0.05, 0.055, 0.075),
                 fog_density=0.02, ambient=0.06, exposure=1.0):
        self.prims = list(prims)
        self.lights = list(lights)
        self.bg_top = np.asarray(bg_top, F32)
        self.bg_bottom = np.asarray(bg_bottom, F32)
        self.fog = np.asarray(fog, F32)
        self.fog_density = float(fog_density)
        self.ambient = float(ambient)
        self.exposure = float(exposure)
        self.pack()

    def pack(self):
        mats = [p.material for p in self.prims]
        self.albedo = np.stack([m.albedo for m in mats]).astype(F32)
        self.spec = np.array([m.spec for m in mats], F32)
        self.shin = np.array([m.shininess for m in mats], F32)
        self.refl = np.array([m.reflect for m in mats], F32)
        self.emis = np.stack([m.emissive for m in mats]).astype(F32)
        self.patt = np.array([m.pattern for m in mats], np.int32)
        self._all = list(enumerate(self.prims))
        self._casters = [(i, p) for i, p in self._all if p.shadow]

    # -- geometry ---------------------------------------------------------
    def intersect(self, o, d, subset=None):
        """Nearest hit distance (H,W) and primitive index (H,W, -1 = miss)."""
        t_best = np.full(d.shape[:2], INF, F32)
        id_best = np.full(d.shape[:2], -1, np.int32)
        for i, p in (self._all if subset is None else subset):
            t = p.intersect(o, d)
            m = (t < t_best) & (t > EPS)
            if m.any():
                t_best = np.where(m, t, t_best)
                id_best = np.where(m, i, id_best)
        return t_best, id_best

    def normals_at(self, p, idx):
        n = np.zeros_like(p)
        for i, prim in enumerate(self.prims):
            m = idx == i
            if m.any():
                n[m] = prim.normal(p[m])
        return n

    # -- shading ----------------------------------------------------------
    def _local(self, p, idx, n, v, with_shadow=True):
        base = self.albedo[idx]
        # floor grid: thin lines every 0.5 units in x and z
        grid = (self.patt[idx] == 1)
        if grid.any():
            g = np.abs(np.sin(p * np.pi))          # 0 on a line, 1 between
            line = (g[..., 0] < 0.045) | (g[..., 2] < 0.045)
            base = np.where((line & grid)[..., None], base * 0.35, base)
        col = base * self.ambient + self.emis[idx]
        ndv = np.clip(dot(n, v), 0.0, 1.0)
        for lt in self.lights:
            lv = lt.pos - p
            dist = np.sqrt(np.sum(lv * lv, axis=-1, keepdims=True))
            ldir = lv / np.maximum(dist, 1e-6)
            ndl = np.clip(dot(n, ldir), 0.0, 1.0)
            att = lt.intensity / (1.0 + 0.06 * dist[..., 0] ** 2)
            if with_shadow:
                sh_o = p + n * 3e-3
                t_s, _ = self.intersect(sh_o, ldir, self._casters)
                lit = (t_s > dist[..., 0] - 2e-3).astype(F32)
            else:
                lit = np.ones_like(ndl)
            diff = (ndl * att * lit)[..., None] * lt.color
            h = normalize(ldir + v)
            spec = (np.clip(dot(n, h), 0.0, 1.0) ** self.shin[idx]) * self.spec[idx]
            col = col + base * diff + (spec * att * lit)[..., None] * lt.color
        # a touch of rim so silhouettes read against the dark background
        rim = np.clip(1.0 - ndv, 0.0, 1.0) ** 3
        col = col + rim[..., None] * 0.16 * np.array([0.30, 0.55, 1.0], F32)
        return col

    def shade(self, o, d, t, idx, depth=0):
        hit = idx >= 0
        p = o + d * np.where(np.isfinite(t), t, 0.0)[..., None]
        n = self.normals_at(p, idx)
        flip = dot(n, d) > 0
        n = np.where(flip[..., None], -n, n)
        v = -d
        col = self._local(p, np.maximum(idx, 0), n, v)
        col = np.where(hit[..., None], col, 0.0)

        if depth == 0:
            refl = np.where(hit, self.refl[np.maximum(idx, 0)], 0.0)
            if (refl > 0).any():
                rd = d - 2.0 * dot(d, n)[..., None] * n
                ro = p + n * 3e-3
                t2, i2 = self.intersect(ro, rd)
                bg = self.background(rd)
                sub = self._local(ro + rd * np.where(np.isfinite(t2), t2, 0.0)[..., None],
                                  np.maximum(i2, 0),
                                  self.normals_at(ro + rd * np.where(np.isfinite(t2), t2, 0.0)[..., None],
                                                  i2),
                                  -rd, with_shadow=False)
                sub = np.where((i2 >= 0)[..., None], sub, bg)
                # Fresnel-ish: mirrors get stronger at grazing angles
                fres = np.clip(1.0 - np.clip(dot(n, v), 0.0, 1.0), 0.0, 1.0) ** 4
                w = np.clip(refl + (1.0 - refl) * fres, 0.0, 1.0)[..., None]
                col = col * (1.0 - w) + sub * w

        fog = 1.0 - np.exp(-self.fog_density * np.where(np.isfinite(t), t, 0.0))
        col = col * (1.0 - fog[..., None]) + self.fog * fog[..., None]
        return col

    def background(self, d):
        """Sky: horizon colour matches the fog, plus a soft band for reflections."""
        h = np.clip(d[..., 1], 0.0, 1.0)[..., None]
        h = h * h * (3.0 - 2.0 * h)
        sky = self.bg_bottom * (1.0 - h) + self.bg_top * h
        band = np.exp(-((d[..., 1] - 0.02) / 0.13) ** 2)[..., None]
        return sky + band * np.array([0.006, 0.009, 0.018], F32)


def _blur_axis(img, r, axis):
    n = 2 * r + 1
    pad = [(0, 0), (0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="edge")
    zero = np.zeros_like(np.take(p, [0], axis=axis))
    c = np.cumsum(np.concatenate([zero, p], axis=axis), axis=axis)
    size = img.shape[axis]
    hi = np.take(c, np.arange(n, n + size), axis=axis)
    lo = np.take(c, np.arange(0, size), axis=axis)
    return (hi - lo) / n


def _upsample(img, height, width):
    h, w = img.shape[:2]
    ys = np.linspace(0.0, h - 1, height, dtype=F32)
    xs = np.linspace(0.0, w - 1, width, dtype=F32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    a = img[y0][:, x0]
    b = img[y0][:, x1]
    c = img[y1][:, x0]
    d = img[y1][:, x1]
    return a * (1 - wy) * (1 - wx) + b * (1 - wy) * wx + c * wy * (1 - wx) + d * wy * wx


def bloom(hdr, threshold=0.70, strength=0.70, downsample=8):
    """Cheap glow: bright parts blurred at low resolution and added back."""
    h, w = hdr.shape[:2]
    bright = np.maximum(hdr - threshold, 0.0)
    hh, ww = (h // downsample) * downsample, (w // downsample) * downsample
    small = bright[:hh, :ww].reshape(hh // downsample, downsample,
                                     ww // downsample, downsample, 3).mean(axis=(1, 3))
    small = _blur_axis(_blur_axis(small, 2, 0), 2, 1)
    small = _blur_axis(_blur_axis(small, 3, 0), 3, 1)
    return hdr + _upsample(small, h, w) * strength


def tonemap(x, exposure=1.0, gamma=2.2):
    """ACES-style filmic curve, then gamma, then clamp. Returns uint8 (H,W,3)."""
    x = np.maximum(x * exposure, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    y = (x * (a * x + b)) / (x * (c * x + d) + e)
    y = np.clip(y, 0.0, 1.0) ** (1.0 / gamma)
    # gentle vignette
    h, w = y.shape[:2]
    ys = (np.arange(h, dtype=F32) / max(h - 1, 1)) * 2 - 1
    xs = (np.arange(w, dtype=F32) / max(w - 1, 1)) * 2 - 1
    r2 = xs[None, :] ** 2 * 0.75 + ys[:, None] ** 2
    vig = np.clip(1.0 - 0.22 * r2, 0.0, 1.0)[..., None]
    y = y * vig
    return (np.clip(y, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def render_frame(scene, camera, width, height, spp=1):
    """Trace one frame. Returns uint8 (H,W,3)."""
    acc = np.zeros((height, width, 3), F32)
    n = max(1, int(round(np.sqrt(spp))))
    for j in range(n):
        for i in range(n):
            off = ((i + 0.5) / n, (j + 0.5) / n)
            o, d = camera.rays(width, height, off)
            t, idx = scene.intersect(o, d)
            acc += scene.shade(o, d, t, idx)
    acc /= float(n * n)
    return tonemap(bloom(acc), scene.exposure)
