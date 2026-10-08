"""Pose-based rectification (PbR): image-to-ground homography from telemetry alone.

Frames: world ENU (X east, Y north, Z up); camera OpenCV (X right, Y down, Z forward).
Pose row: [X, Y, Z, gimbal_pitch, gimbal_roll, gimbal_yaw, body_pitch, body_roll, body_yaw]
(metres, radians). DJI gimbal pitch: 0 horizontal, -pi/2 nadir; yaw: compass heading CW from north.
"""
import cv2
import numpy as np

# DJI P4 RTK antenna-to-camera lever arm in body NED (forward, right, down), metres.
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


def intrinsic_matrix(fx, fy, image_size):
    W, H = image_size
    return np.array([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], float)


def image_to_world_homography(image_size, pose, fx, fy, lever=DEFAULT_LEVER):
    pose = apply_lever(pose, lever)
    R = world_to_camera_rotation(*pose[3:6])
    t = -R @ pose[:3].reshape(3, 1)
    H_w2i = intrinsic_matrix(fx, fy, image_size) @ np.hstack([R[:, :2], t])
    return np.linalg.inv(H_w2i)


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
