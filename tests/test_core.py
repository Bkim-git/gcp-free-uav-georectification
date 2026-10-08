"""Self-checks: python tests/test_core.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from uav_pose_georect import pbr, cbr, io  # noqa: E402
from evaluate import frame_stats  # noqa: E402

RNG = np.random.default_rng(0)
FX = FY = 2237.4
IMAGE_SIZE = (3840, 2160)
POSE = np.array([10.0, 20.0, 30.0, np.deg2rad(-45), 0.0, np.deg2rad(160),
                 np.deg2rad(-3), np.deg2rad(1), np.deg2rad(161)])
WORLD = RNG.uniform(-8, 8, (9, 2)) + np.array([20.0, -8.0])  # on the ground ~30 m ahead of POSE


def pixels_from_world(world, pose, lever):
    H_i2w = pbr.image_to_world_homography(IMAGE_SIZE, pose, FX, FY, lever)
    w = np.hstack([world, np.ones((len(world), 1))])
    p = (np.linalg.inv(H_i2w) @ w.T).T
    return p[:, :2] / p[:, 2:3]


def test_pbr_round_trip():
    px = pixels_from_world(WORLD, POSE, pbr.DEFAULT_LEVER)
    back = pbr.project_pixels_to_world(px, POSE, FX, FY, IMAGE_SIZE)
    assert np.allclose(back, WORLD, atol=1e-6)


def test_pbr_nadir_north_is_upright():
    pose = np.array([0, 0, 50, -np.pi / 2, 0, 0])
    R = pbr.world_to_camera_rotation(*pose[3:6])
    assert np.allclose(R, np.diag([1, -1, -1]), atol=1e-12)


def test_lever_arm_moves_camera_centre():
    with_lever = pbr.apply_lever(POSE, pbr.DEFAULT_LEVER)
    assert not np.allclose(with_lever[:3], POSE[:3])
    assert np.allclose(pbr.apply_lever(POSE, (0, 0, 0)), POSE)


def test_estimate_delta_recovers_injected_bias():
    delta_true = np.array([-3.0, -4.3, -2.6, np.deg2rad(-2.7), np.deg2rad(2.3), np.deg2rad(2.0)])
    px = pixels_from_world(WORLD, pbr.apply_delta(POSE, delta_true), pbr.DEFAULT_LEVER)
    fit = pbr.estimate_delta(WORLD, px, POSE, FX, FY, IMAGE_SIZE)
    assert np.allclose(fit["delta"], delta_true, atol=1e-4), fit["delta"] - delta_true
    assert fit["rms"] < 1e-6
    assert fit["n_pts"] == 9


def test_estimate_delta_pooled_frames():
    delta_true = np.array([1.0, -2.0, 0.5, 0.01, -0.02, 0.03])
    poses = np.stack([POSE, POSE + np.r_[2, 1, -3, 0.05, 0, 0.1, 0, 0, 0]])
    px = np.stack([pixels_from_world(WORLD, pbr.apply_delta(p, delta_true), pbr.DEFAULT_LEVER)
                   for p in poses])
    fit = pbr.estimate_delta(WORLD, px, poses, FX, FY, IMAGE_SIZE)
    assert np.allclose(fit["delta"], delta_true, atol=1e-4)
    assert fit["n_pts"] == 18


def test_cbr_homography_round_trip():
    px = pixels_from_world(WORLD, POSE, (0, 0, 0))
    back = cbr.project_pixels_to_world(px, px, WORLD, IMAGE_SIZE)
    assert np.allclose(back, WORLD, atol=1e-4)


def test_cbr_ignores_out_of_frame_gcps():
    px = pixels_from_world(WORLD, POSE, (0, 0, 0))
    px_bad = px.copy()
    px_bad[0] = (-1, -1)
    back = cbr.project_pixels_to_world(px[1:], px_bad, WORLD, IMAGE_SIZE)
    assert np.allclose(back, WORLD[1:], atol=1e-4)


def test_tracker_follows_shifted_image():
    img = RNG.integers(0, 255, (300, 400), dtype=np.uint8)
    pts = np.array([[100.0, 100.0], [250.0, 80.0], [300.0, 200.0], [120.0, 220.0]])
    shifted = np.roll(img, (3, 5), axis=(0, 1))
    tracker = cbr.GcpTracker(img, pts, gcps_world=None)
    out = tracker.update(shifted)
    assert np.allclose(out, pts + [5, 3], atol=0.5), out - pts


def test_metrics_frame_stats():
    s = frame_stats(np.array([[1.0, 0.0], [0.0, 1.0]]), np.zeros((2, 2)))
    assert s["n"] == 2 and np.isclose(s["mean_euclid"], 1.0) and np.isclose(s["bias_x"], 0.5)


SRT = """1
00:00:00,000 --> 00:00:01,000
<font size="36">FrameCnt : 1, DiffTime : 33ms
2025-11-23 10:00:00,000
[iso : 100] F/2.8, SS 1000.00, ISO 100, EV 0, RTK (126.912345, 37.456789, 16), HOME (126.9, 37.4, 100), D 20.0m, H 16.2m, H.S 0.0m/s, V.S 0.0m/s, F.PRY (-3.3°, 1.0°, -165.5°), G.PRY (-44.7°, 0.0°, -164.6°)</font>

2
00:00:01,000 --> 00:00:02,000
<font size="36">FrameCnt : 31, DiffTime : 33ms
2025-11-23 10:00:01,000
[iso : 100] F/2.8, SS 1000.00, ISO 100, EV 0, RTK (126.912355, 37.456799, 16), HOME (126.9, 37.4, 100), D 20.0m, H 16.3m, H.S 0.0m/s, V.S 0.0m/s, F.PRY (-3.4°, 1.1°, -165.6°), G.PRY (-44.8°, 0.1°, -164.7°)</font>
"""


def test_parse_srt():
    t, data = io.parse_srt(SRT)
    assert t.shape == (2,) and data.shape == (2, 9)
    assert np.isclose(t[0], 0.5)
    assert np.isclose(data[0, 2], 16.2)
    assert np.isclose(data[0, 3], np.deg2rad(-44.7))
    assert np.isclose(data[0, 6], np.deg2rad(-3.3))
    assert np.isclose(data[1, 0], 126.912355)


def test_pixels_csv_round_trip(tmp_path=None):
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "px.csv")
    px = np.array([[1.5, 2.0], [3.0, 4.25]])
    io.save_pixels_csv(path, px)
    assert np.allclose(io.load_pixels_csv(path), px)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok ", fn.__name__)
    print(f"{len(fns)} passed")
