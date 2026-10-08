"""Georectify a UAV video from onboard telemetry, after calibrating a constant pose bias on the first frame.

Outputs (OUTPUT_DIR): bias.json, frames/frame_NNNNN.png (+ .pgw world files, north-up),
extents.csv, telemetry.csv, preview.mp4.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from pyproj import Transformer

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from uav_pose_georect import bias, io, pbr, picker  # noqa: E402

VIDEO = "example/clip.mov"
GCPS_CSV = "example/gcps.csv"            # id,X,Y[,Z] in a metric CRS
GCP_PIXELS_CSV = "example/gcps_px_frame0.csv"  # id,u,v on the first decoded frame; picked interactively if missing
OUTPUT_DIR = "output/run"
EPSG = 32652                             # CRS of GCPS_CSV; telemetry lon/lat is projected into it
FX = FY = 2237.4                         # focal length (px) of the dewarped video stream
LEVER = pbr.DEFAULT_LEVER                # antenna-to-camera lever arm (body NED, m); (0, 0, 0) disables
SAMPLE_FPS = 2                           # decoded frame rate
MAX_FRAMES = None
GSD = 0.05                               # requested ground sampling distance (m/px)
MAX_DIM = 3000                           # raster size cap; GSD is coarsened when exceeded
PREVIEW_FPS = 10
PREVIEW_MAX_DIM = 1200


def main():
    os.makedirs(os.path.join(OUTPUT_DIR, "frames"), exist_ok=True)
    idx, fps = io.frame_plan(VIDEO, SAMPLE_FPS, MAX_FRAMES)
    times = idx / io.video_info(VIDEO)["fps"]
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{EPSG}", always_xy=True)
    tele = io.load_telemetry(VIDEO, times, tf.transform)
    gcps = io.load_gcps_csv(GCPS_CSV)
    shift = np.floor(tele[:, :2].min(0))     # local origin keeps the homography well conditioned
    tele[:, :2] -= shift
    gcps -= shift
    print(f"[setup] {len(idx)} frames @ {fps:.2f} Hz, {len(gcps)} GCPs")

    frames = io.iter_frames(VIDEO, idx)
    first = next(frames)
    H, W = first.shape[:2]
    if os.path.exists(GCP_PIXELS_CSV):
        px = io.load_pixels_csv(GCP_PIXELS_CSV)
    else:
        px = picker.pick_gcps(first, len(gcps))
        io.save_pixels_csv(GCP_PIXELS_CSV, px)
    fit = bias.estimate_delta(gcps, px, tele[0], FX, FY, (W, H), LEVER)
    delta = fit["delta"]
    print(f"[bias] frame 0 fit on {fit['n_pts']} GCPs, RMS {fit['rms']:.3f} m")
    print("[bias] delta = ({:+.2f}, {:+.2f}, {:+.2f}) m, ({:+.2f}, {:+.2f}, {:+.2f}) deg".format(
        *delta[:3], *np.rad2deg(delta[3:])))
    with open(os.path.join(OUTPUT_DIR, "bias.json"), "w", encoding="utf-8") as f:
        json.dump(dict(delta_m_rad=dict(zip(bias.DELTA_NAMES, delta.tolist())),
                       delta_m_deg=dict(zip(bias.DELTA_NAMES, np.r_[delta[:3], np.rad2deg(delta[3:])].tolist())),
                       rms_m=fit["rms"], n_gcps=fit["n_pts"], fx=FX, fy=FY, lever=list(LEVER),
                       image_size=[W, H], epsg=EPSG), f, indent=2)

    extents = []
    t0 = time.time()
    for i, frame in enumerate(_chain(first, frames)):
        ortho, ext, gsd = bias.orthorectify_corrected(frame, tele[i], delta, FX, FY, GSD, MAX_DIM, LEVER)
        ext = (ext[0] + shift[0], ext[1] + shift[0], ext[2] + shift[1], ext[3] + shift[1])
        extents.append(ext)
        stem = os.path.join(OUTPUT_DIR, "frames", f"frame_{i:05d}")
        cv2.imwrite(stem + ".png", cv2.flip(ortho, 0))
        with open(stem + ".pgw", "w") as f:
            f.write(f"{gsd:.6f}\n0\n0\n{-gsd:.6f}\n{ext[0] + gsd / 2:.4f}\n{ext[3] - gsd / 2:.4f}\n")
        print(f"\r[ortho] {i + 1}/{len(idx)}  {ortho.shape[1]}x{ortho.shape[0]} px @ {gsd:.3f} m", end="")
    print(f"  [{time.time() - t0:.0f} s]")

    io.write_extents_csv(os.path.join(OUTPUT_DIR, "extents.csv"), extents)
    io.write_telemetry_csv(os.path.join(OUTPUT_DIR, "telemetry.csv"), times, tele + np.r_[shift, np.zeros(7)])
    write_preview(os.path.join(OUTPUT_DIR, "frames"), extents, os.path.join(OUTPUT_DIR, "preview.mp4"))
    print(f"[done] outputs in {OUTPUT_DIR}")


def _chain(first, rest):
    yield first
    yield from rest


def write_preview(frame_dir, extents, path):
    """Paste every north-up raster onto a common canvas and write an MP4."""
    e = np.asarray(extents)
    xmin, xmax, ymin, ymax = e[:, 0].min(), e[:, 1].max(), e[:, 2].min(), e[:, 3].max()
    gsd = max(xmax - xmin, ymax - ymin) / PREVIEW_MAX_DIM
    Wc, Hc = int((xmax - xmin) / gsd) + 1, int((ymax - ymin) / gsd) + 1
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), PREVIEW_FPS, (Wc, Hc))
    for i, (x0, x1, y0, y1) in enumerate(extents):
        img = cv2.imread(os.path.join(frame_dir, f"frame_{i:05d}.png"))
        w, h = max(int((x1 - x0) / gsd), 1), max(int((y1 - y0) / gsd), 1)
        canvas = np.zeros((Hc, Wc, 3), np.uint8)
        c, r = int((x0 - xmin) / gsd), int((ymax - y1) / gsd)
        canvas[r:r + h, c:c + w] = cv2.resize(img, (w, h))[:Hc - r, :Wc - c]
        writer.write(canvas)
    writer.release()


if __name__ == "__main__":
    main()
