"""Interactive GCP pixel picker (OpenCV window)."""
import os

import cv2
import numpy as np

from .io import load_pixels_csv, save_pixels_csv

MAX_VIEW_PX = 1600


def load_or_pick(csv_path, image, n_points):
    """Load picks from csv_path, or pick them interactively and save."""
    if os.path.exists(csv_path):
        return load_pixels_csv(csv_path)
    px = pick_gcps(image, n_points)
    save_pixels_csv(csv_path, px)
    return px


def pick_gcps(image, n_points, labels=None):
    """Left-click n points in order; 'u' undoes; Enter confirms. Returns (n, 2) full-resolution pixels."""
    H, W = image.shape[:2]
    scale = min(1.0, MAX_VIEW_PX / max(H, W))
    disp = cv2.resize(image, (int(W * scale), int(H * scale)))
    labels = labels or [f"GCP{i + 1}" for i in range(n_points)]
    pts = []
    win = "Pick GCPs"

    def redraw():
        canvas = disp.copy()
        for i, (x, y) in enumerate(pts):
            p = (int(x * scale), int(y * scale))
            cv2.drawMarker(canvas, p, (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(canvas, labels[i], (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        msg = (f"click {labels[len(pts)]}  ({len(pts)}/{n_points}, u = undo)" if len(pts) < n_points
               else "Enter = confirm, u = undo")
        cv2.putText(canvas, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(win, canvas)

    def on_mouse(evt, x, y, *_):
        if evt == cv2.EVENT_LBUTTONDOWN and len(pts) < n_points:
            pts.append((x / scale, y / scale))
            redraw()

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    redraw()
    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and pts:
            pts.pop()
            redraw()
        elif key in (13, 10) and len(pts) == n_points:
            break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyWindow(win)
    if len(pts) != n_points:
        raise RuntimeError(f"picked {len(pts)}/{n_points} points")
    return np.asarray(pts, float)
