"""Tests for the ray tracer and the scene. Run with `python -m pytest -q`."""

import numpy as np
import pytest

from src.raytracer import (Camera, Light, Material, Plane, Scene, Sphere, dot,
                           normalize, render_frame, tonemap)
from src.scene import (DURATION, FPS, FRAMES, build_scene, camera_at, keyed,
                       pulse)


def ray(origin, direction, shape=(1, 1)):
    o = np.array(origin, np.float32).reshape(1, 1, 3) * np.ones(shape + (3,), np.float32)
    d = normalize(np.array(direction, np.float32)).reshape(1, 1, 3) * np.ones(shape + (3,), np.float32)
    return o.astype(np.float32), d.astype(np.float32)


def test_sphere_hit_distance():
    s = Sphere((0, 0, 0), 1.0, Material())
    o, d = ray((0, 0, -5), (0, 0, 1))
    assert s.intersect(o, d)[0, 0] == pytest.approx(4.0, abs=1e-5)


def test_sphere_miss_is_infinite():
    s = Sphere((0, 0, 0), 1.0, Material())
    o, d = ray((0, 3, -5), (0, 0, 1))
    assert np.isinf(s.intersect(o, d)[0, 0])


def test_sphere_behind_camera_is_ignored():
    s = Sphere((0, 0, 0), 1.0, Material())
    o, d = ray((0, 0, 5), (0, 0, 1))
    assert np.isinf(s.intersect(o, d)[0, 0])


def test_sphere_normal_is_unit_length():
    s = Sphere((1, 2, 3), 0.5, Material())
    p = np.array([[[1.3, 2.4, 3.0]]], np.float32)
    n = s.normal(p)
    assert np.linalg.norm(n[0, 0]) == pytest.approx(1.0, abs=1e-5)


def test_plane_hit_distance():
    pl = Plane((0, 1, 0), (0, 1, 0), Material())
    o, d = ray((0, 5, 0), (0, -1, 0))
    assert pl.intersect(o, d)[0, 0] == pytest.approx(4.0, abs=1e-5)


def test_box_hit_distance():
    from src.raytracer import Box
    b = Box((0, 0, 0), (1, 1, 1), Material())
    o, d = ray((0, 0, -5), (0, 0, 1))
    assert b.intersect(o, d)[0, 0] == pytest.approx(4.0, abs=1e-5)


def test_camera_centre_ray_points_at_target():
    cam = Camera((0, 0, 5), (0, 0, 0), vfov_deg=40)
    o, d = cam.rays(64, 36)
    # the centre of the image sits between the four middle pixels
    mid = d[18, 32]
    assert mid[2] == pytest.approx(-1.0, abs=0.02)
    assert abs(mid[0]) < 0.02 and abs(mid[1]) < 0.02
    assert np.allclose(o[0, 0], [0, 0, 5])


def test_camera_rays_are_unit_length():
    cam = Camera((1, 2, 3), (0, 0, 0))
    _, d = cam.rays(32, 18)
    assert np.allclose(np.linalg.norm(d, axis=-1), 1.0, atol=1e-5)


def test_tonemap_returns_uint8_in_range():
    x = np.array([[[0.0, 0.0, 0.0], [1.0, 4.0, 100.0]]], np.float32)
    img = tonemap(x)
    assert img.dtype == np.uint8
    assert img.min() >= 0 and img.max() <= 255
    assert img[0, 0].tolist() == [0, 0, 0]


def test_render_is_deterministic():
    a = render_frame(build_scene(7.0), camera_at(7.0), 48, 27, 1)
    b = render_frame(build_scene(7.0), camera_at(7.0), 48, 27, 1)
    assert np.array_equal(a, b)


def test_render_frame_shape_and_dtype():
    img = render_frame(build_scene(0.0), camera_at(0.0), 40, 24, 1)
    assert img.shape == (24, 40, 3)
    assert img.dtype == np.uint8


def test_render_is_not_blank():
    img = render_frame(build_scene(17.5), camera_at(17.5), 80, 45, 1)
    assert img.max() > 60          # something bright is in frame
    assert img.min() < 40          # and there is dark space too


def test_frame_count_matches_40_seconds():
    assert FPS == 30
    assert DURATION == 40.0
    assert FRAMES == 1200


def test_keyed_interpolates_and_clamps():
    keys = [(0.0, 1.0), (10.0, 3.0)]
    assert keyed(-5.0, keys) == 1.0
    assert keyed(0.0, keys) == 1.0
    assert keyed(10.0, keys) == 3.0
    assert keyed(99.0, keys) == 3.0
    assert 1.0 < keyed(5.0, keys) < 3.0


def test_pulse_swells_at_the_two_peaks():
    assert pulse(17.5) > pulse(5.0) + 0.4
    assert pulse(30.0) > pulse(5.0) + 0.3
    assert pulse(0.0) > 0.5


def test_scene_has_geometry_and_lights():
    s = build_scene(12.0)
    assert len(s.prims) == 19   # 2 core + 3 big + 11 ring + 2 pillars + floor
    assert len(s.lights) == 4
    assert s.prims[-1].__class__.__name__ == "Plane"


def test_camera_stays_in_its_orbit():
    for frame in range(0, FRAMES, 60):
        t = frame / FPS
        cam = camera_at(t)
        radius = float(np.linalg.norm(cam.pos))
        assert 4.0 < radius < 8.0
        assert 0.8 < float(cam.pos[1]) < 3.0


def test_camera_moves_smoothly():
    prev = camera_at(0.0).pos
    for frame in range(1, 240):
        cur = camera_at(frame / FPS).pos
        step = float(np.linalg.norm(cur - prev))
        assert step < 0.25, f"camera jumped at frame {frame}"
        prev = cur


def test_material_defaults_are_matte():
    m = Material()
    assert m.reflect == 0.0
    assert float(np.sum(m.emissive)) == 0.0


def test_dot_matches_numpy():
    a = np.random.RandomState(0).randn(4, 5, 3).astype(np.float32)
    b = np.random.RandomState(1).randn(4, 5, 3).astype(np.float32)
    assert np.allclose(dot(a, b), np.sum(a * b, axis=-1), atol=1e-5)
