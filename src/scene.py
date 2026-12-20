"""The scene: ORBIT, forty seconds with a small glowing core and the bodies
that circle it.

Everything is a pure function of time in seconds, so frame N always renders the
same picture no matter what order the frames are produced in.
"""

from __future__ import annotations

import numpy as np

from .raytracer import Box, Camera, Light, Material, Plane, Scene, Sphere, rot_y, rot_z

DURATION = 40.0
FPS = 30
FRAMES = int(DURATION * FPS)

CORE_Y = 1.50


# -- easing ---------------------------------------------------------------
def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def keyed(t, keys):
    """Piecewise smoothstep through (time, value) keyframes."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            u = smoothstep((t - t0) / max(t1 - t0, 1e-9))
            return v0 + (v1 - v0) * u
    return keys[-1][1]


def pulse(t):
    """Two slow swells on top of a breathing baseline."""
    return (1.0
            + 0.85 * np.exp(-((t - 17.5) / 2.4) ** 2)
            + 0.60 * np.exp(-((t - 30.0) / 2.2) ** 2)
            + 0.07 * np.sin(2.0 * np.pi * t / 6.0))


# -- materials ------------------------------------------------------------
CHROME = Material((0.62, 0.65, 0.72), spec=1.0, shininess=320.0, reflect=0.80)
GLASS_BLUE = Material((0.05, 0.14, 0.42), spec=1.0, shininess=180.0, reflect=0.55)
CORAL = Material((0.78, 0.17, 0.09), spec=0.55, shininess=70.0, reflect=0.10)
PEARL = Material((0.86, 0.84, 0.80), spec=0.9, shininess=200.0, reflect=0.35)
DARK_CHROME = Material((0.22, 0.25, 0.32), spec=1.0, shininess=260.0, reflect=0.70)
FLOOR = Material((0.020, 0.024, 0.034), spec=0.25, shininess=90.0, reflect=0.72, pattern=1)


def orbit(angle, radius, height, tilt, phase=0.0, wave=0.30):
    """A point on a tilted circle, with a gentle vertical wave."""
    x = np.cos(angle) * radius
    z = np.sin(angle) * radius
    y = height + wave * np.sin(angle * 2.0 + phase)
    ct, st = np.cos(tilt), np.sin(tilt)
    return np.array([x, y * ct - z * st, y * st + z * ct], np.float32)


def build_scene(t):
    p = pulse(t)
    prims = []

    # the core: a hot lamp with a dimmer shell around it
    prims.append(Sphere((0.0, CORE_Y, 0.0), 0.17,
                        Material((1.0, 0.70, 0.35), spec=0.0,
                                 emissive=np.array([1.0, 0.50, 0.16], np.float32) * (2.2 * p))))
    prims.append(Sphere((0.0, CORE_Y, 0.0), 0.24,
                        Material((0.9, 0.55, 0.30), spec=0.6, shininess=90.0, reflect=0.22,
                                 emissive=np.array([0.22, 0.09, 0.03], np.float32) * p)))

    # three large bodies on tilted orbits
    prims.append(Sphere(orbit(t * 0.26 + 0.4, 1.50, CORE_Y + 0.35, np.radians(14)),
                        0.60, CHROME))
    prims.append(Sphere(orbit(-t * 0.19 + 2.3, 1.95, CORE_Y - 0.15, np.radians(-12)),
                        0.46, GLASS_BLUE))
    prims.append(Sphere(orbit(t * 0.34 + 4.1, 1.05, CORE_Y + 0.75, np.radians(30)),
                        0.34, CORAL))

    # a counter-rotating ring of small bodies
    for i in range(11):
        a = 2.0 * np.pi * i / 11.0 - t * 0.12
        r = 2.25 + 0.28 * np.sin(i * 1.7)
        h = CORE_Y + 0.35 * np.sin(i * 2.3 + t * 0.15)
        s = 0.055 + 0.045 * (0.5 + 0.5 * np.sin(i * 3.1))
        mat = PEARL if i % 4 == 1 else DARK_CHROME
        prims.append(Sphere(orbit(a, r, h, np.radians(9), phase=i, wave=0.22), s, mat,
                            shadow=False))

    # two thin light pillars standing behind the sculpture
    prims.append(Box((-3.60, 0.70, -2.40), (0.045, 0.70, 0.045),
                     Material((0.2, 0.6, 1.0), spec=0.0,
                              emissive=np.array([0.10, 0.42, 0.85], np.float32) * p),
                     rot=rot_y(np.radians(14))))
    prims.append(Box((3.45, 0.80, -2.20), (0.045, 0.80, 0.045),
                     Material((1.0, 0.3, 0.7), spec=0.0,
                              emissive=np.array([0.80, 0.14, 0.48], np.float32) * p),
                     rot=rot_y(np.radians(-18))))

    prims.append(Plane((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), FLOOR))

    lights = [
        Light((-2.6, 4.6, 1.6), (1.0, 0.95, 0.88), 3.60),
        Light((1.6, 3.0, -4.2), (0.35, 0.62, 1.0), 1.60),
        Light((4.2, 1.4 + 0.3 * np.sin(t * 0.23), 0.8), (1.0, 0.30, 0.62), 1.10),
        Light((0.0, CORE_Y, 0.0), (1.0, 0.62, 0.30), 2.40 * p),
    ]

    return Scene(
        prims, lights,
        bg_top=(0.0016, 0.0024, 0.0055),
        bg_bottom=(0.012, 0.015, 0.028),
        fog=(0.018, 0.024, 0.046),
        fog_density=0.011,
        ambient=0.030,
        exposure=keyed(t, [(0.0, 1.15), (14.0, 1.08), (17.5, 1.22),
                           (24.0, 1.10), (40.0, 1.12)]),
    )


def camera_at(t):
    theta = np.radians(keyed(t, [(0.0, -40.0), (10.0, 15.0), (24.0, 100.0), (40.0, 145.0)]))
    radius = keyed(t, [(0.0, 7.0), (10.0, 5.9), (24.0, 5.6), (40.0, 6.4)])
    height = keyed(t, [(0.0, 1.20), (10.0, 1.70), (24.0, 2.55), (40.0, 2.00)])
    target_y = keyed(t, [(0.0, 1.45), (24.0, 1.62), (40.0, 1.50)])
    fov = keyed(t, [(0.0, 42.0), (20.0, 37.0), (40.0, 40.0)])

    pos = np.array([np.sin(theta) * radius, height, np.cos(theta) * radius], np.float32)
    target = np.array([0.0, target_y, 0.0], np.float32)
    return Camera(pos, target, vfov_deg=fov)
