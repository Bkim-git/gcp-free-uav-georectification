"""Constant six-parameter pose-bias calibration (dX, dY, dZ, dpitch, droll, dyaw)."""
import numpy as np
from scipy.optimize import least_squares

from . import pbr

DELTA_NAMES = ("dX", "dY", "dZ", "dpitch", "droll", "dyaw")


def apply_delta(pose, delta):
    out = np.asarray(pose, float).copy()
    out[:6] += np.asarray(delta, float)
    return out


def estimate_delta(gcps_world, gcps_px, poses, fx, fy, image_size, lever=pbr.DEFAULT_LEVER):
    """Fit delta from GCP correspondences on one frame ((N,2), (>=6,)) or several ((T,N,2), (T,>=6)).

    Out-of-frame pixels are ignored. Returns dict(delta, rms, n_pts).
    """
    gcps_world = np.asarray(gcps_world, float)[:, :2]
    gcps_px = np.asarray(gcps_px, float)
    poses = np.asarray(poses, float)
    if gcps_px.ndim == 2:
        gcps_px, poses = gcps_px[None], poses[None]
    W, H = image_size
    pairs = []
    for px, pose in zip(gcps_px, poses):
        ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        if ok.sum() >= 4:
            pairs.append((px[ok], gcps_world[ok], pose))
    n_pts = sum(len(p[0]) for p in pairs)
    if n_pts < 4:
        raise ValueError("need >= 4 in-frame GCPs")

    def residuals(delta):
        return np.concatenate([
            (pbr.project_pixels_to_world(px, apply_delta(pose, delta), fx, fy, image_size, lever) - wd).ravel()
            for px, wd, pose in pairs])

    res = least_squares(residuals, np.zeros(6), method="lm")
    return dict(delta=res.x, rms=float(np.sqrt(np.mean(res.fun ** 2))), n_pts=n_pts)


def project_corrected(pixels, pose, delta, fx, fy, image_size, lever=pbr.DEFAULT_LEVER):
    return pbr.project_pixels_to_world(pixels, apply_delta(pose, delta), fx, fy, image_size, lever)


def orthorectify_corrected(image, pose, delta, fx, fy, gsd, max_dim=3000, lever=pbr.DEFAULT_LEVER):
    return pbr.orthorectify(image, apply_delta(pose, delta), fx, fy, gsd, max_dim, lever)
