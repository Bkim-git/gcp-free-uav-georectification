"""Pose-based rectification (PbR): image-to-ground homography from telemetry, plus a constant
six-parameter pose-offset calibration (dX, dY, dZ, dpitch, droll, dyaw).

Frames: world ENU (X east, Y north, Z up); camera OpenCV (X right, Y down, Z forward).
Pose row: [X, Y, Z, gimbal_pitch, gimbal_roll, gimbal_yaw, body_pitch, body_roll, body_yaw]
(metres, radians). DJI gimbal pitch: 0 horizontal, -pi/2 nadir; yaw: compass heading CW from north.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

# DJI P4 RTK antenna-to-camera lever arm in the body frame (forward, right, down), metres.
DEFAULT_LEVER = (0.036, 0.0, 0.192)


def body_to_world_rotation(pitch, roll, yaw):
    cp, sp, cr, sr, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll), np.cos(yaw), np.sin(yaw)
    bx = np.array([cp * sy, cp * cy, sp])
    bz = np.array([sy * sp, cy * sp, -cp])
    by = np.cross(bz, bx)
    by, bz = cr * by + sr * bz, -sr * by + cr * bz
    return np.column_stack([bx, by, bz])


def apply_lever(pose, lever=DEFAULT_LEVER):
    """Move the GNSS antenna position to the camera centre using the body attitude (pose[6:9])."""
    pose = np.asarray(pose, float).copy()
    if np.allclose(lever, 0):
        return pose
    att = pose[6:9] if len(pose) >= 9 else pose[3:6]
    pose[:3] += body_to_world_rotation(*att) @ np.asarray(lever, float)
    return pose


def world_to_camera_rotation(pitch, roll, yaw):
    cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    forward = np.array([cp * sy, cp * cy, sp])
    image_up = np.array([-sy * sp, -cy * sp, cp])
    image_right = np.cross(forward, image_up)
    R = np.column_stack([image_right, -image_up, forward]).T
    cr, sr = np.cos(roll), np.sin(roll)
    return np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ R


def image_to_world_homography(image_size, pose, fx, fy, lever=DEFAULT_LEVER):
    """Planar (Z = 0) homography; principal point at the image centre."""
    pose = apply_lever(pose, lever)
    R = world_to_camera_rotation(*pose[3:6])
    K = np.array([[fx, 0, image_size[0] / 2], [0, fy, image_size[1] / 2], [0, 0, 1]], float)
    return np.linalg.inv(K @ np.hstack([R[:, :2], -R @ pose[:3].reshape(3, 1)]))


def apply_homography(H, points):
    p = np.hstack([np.asarray(points, float), np.ones((len(points), 1))])
    w = (H @ p.T).T
    return w[:, :2] / w[:, 2:3]


def project_pixels_to_world(pixels, pose, fx, fy, image_size, lever=DEFAULT_LEVER):
    return apply_homography(image_to_world_homography(image_size, pose, fx, fy, lever), pixels)


def warp_to_ground(image, H_i2w, gsd, max_dim=3000):
    """Warp with an image-to-world homography. GSD is coarsened if the raster would exceed max_dim."""
    H_img, W_img = image.shape[:2]
    corners = apply_homography(H_i2w, [[0, 0], [W_img - 1, 0], [W_img - 1, H_img - 1], [0, H_img - 1]])
    (xmin, ymin), (xmax, ymax) = corners.min(0), corners.max(0)
    span_x, span_y = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    gsd = max(gsd, span_x / max_dim, span_y / max_dim)
    T = np.array([[1 / gsd, 0, -xmin / gsd], [0, 1 / gsd, -ymin / gsd], [0, 0, 1]])
    ortho = cv2.warpPerspective(image, T @ H_i2w, (int(span_x / gsd + 1), int(span_y / gsd + 1)))
    return ortho, (xmin, xmax, ymin, ymax), gsd


def orthorectify(image, pose, fx, fy, gsd, max_dim=3000, lever=DEFAULT_LEVER):
    """Returns (ortho_bgr, (xmin, xmax, ymin, ymax), gsd_used); raster row 0 is ymin (south)."""
    H_img, W_img = image.shape[:2]
    return warp_to_ground(image, image_to_world_homography((W_img, H_img), pose, fx, fy, lever), gsd, max_dim)


DELTA_NAMES = ("dX", "dY", "dZ", "dpitch", "droll", "dyaw")


def apply_delta(pose, delta):
    out = np.asarray(pose, float).copy()
    out[:6] += np.asarray(delta, float)
    return out


def estimate_delta(gcps_world, gcps_px, poses, fx, fy, image_size, lever=DEFAULT_LEVER):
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
            (project_pixels_to_world(px, apply_delta(pose, delta), fx, fy, image_size, lever) - wd).ravel()
            for px, wd, pose in pairs])

    res = least_squares(residuals, np.zeros(6), method="lm")
    return dict(delta=res.x, rms=float(np.sqrt(np.mean(res.fun ** 2))), n_pts=n_pts)


def project_corrected(pixels, pose, delta, fx, fy, image_size, lever=DEFAULT_LEVER):
    return project_pixels_to_world(pixels, apply_delta(pose, delta), fx, fy, image_size, lever)


def orthorectify_corrected(image, pose, delta, fx, fy, gsd, max_dim=3000, lever=DEFAULT_LEVER):
    return orthorectify(image, apply_delta(pose, delta), fx, fy, gsd, max_dim, lever)
