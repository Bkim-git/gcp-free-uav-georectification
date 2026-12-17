"""Georectify a UAV video from telemetry after a single-frame pose-offset calibration."""
import json
import os
import sys
from itertools import chain

import cv2
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from uav_pose_georect import io, pbr, picker  # noqa: E402

VIDEO = "example/flight.mov"
GCPS_CSV = "example/gcps.csv"            # id,X,Y[,Z] in a metric CRS
GCP_PIXELS_CSV = "example/gcps_px_frame0.csv"  # picked interactively if missing
OUTPUT_DIR = "output/run"
EPSG = 32652                             # CRS of GCPS_CSV
FX = FY = 2237.4                         # focal length (px) of the dewarped video stream
LEVER = pbr.DEFAULT_LEVER                # body (forward, right, down) m; (0, 0, 0) disables
SAMPLE_FPS = 1
MAX_FRAMES = None
GSD = 0.05                               # m/px
MAX_DIM = 3000                           # raster size cap; GSD coarsens beyond it


def main():
    os.makedirs(os.path.join(OUTPUT_DIR, "frames"), exist_ok=True)
    idx, _, tele, gcps, shift = io.load_flight(VIDEO, GCPS_CSV, EPSG, SAMPLE_FPS, MAX_FRAMES)
    frames = io.iter_frames(VIDEO, idx)
    first = next(frames)
    H, W = first.shape[:2]
    px = picker.load_or_pick(GCP_PIXELS_CSV, first, len(gcps))
    fit = pbr.estimate_delta(gcps, px, tele[0], FX, FY, (W, H), LEVER)
    delta = fit["delta"]
    print("[calibration] delta = ({:+.2f}, {:+.2f}, {:+.2f}) m, ({:+.2f}, {:+.2f}, {:+.2f}) deg, RMS {:.3f} m on {} GCPs".format(
        *delta[:3], *np.rad2deg(delta[3:]), fit["rms"], fit["n_pts"]))
    with open(os.path.join(OUTPUT_DIR, "pbr.json"), "w", encoding="utf-8") as f:
        json.dump(dict(delta_m_rad=dict(zip(pbr.DELTA_NAMES, delta.tolist())),
                       delta_m_deg=dict(zip(pbr.DELTA_NAMES, np.r_[delta[:3], np.rad2deg(delta[3:])].tolist())),
                       rms_m=fit["rms"], n_gcps=fit["n_pts"], fx=FX, fy=FY, lever=list(LEVER),
                       image_size=[W, H], epsg=EPSG), f, indent=2)

    for i, frame in enumerate(chain([first], frames)):
        ortho, ext, gsd = pbr.orthorectify_corrected(frame, tele[i], delta, FX, FY, GSD, MAX_DIM, LEVER)
        ext = np.asarray(ext) + shift[[0, 0, 1, 1]]
        stem = os.path.join(OUTPUT_DIR, "frames", f"frame_{i:05d}")
        cv2.imwrite(stem + ".png", cv2.flip(ortho, 0))
        with open(stem + ".pgw", "w") as f:
            f.write(f"{gsd:.6f}\n0\n0\n{-gsd:.6f}\n{ext[0] + gsd / 2:.4f}\n{ext[3] - gsd / 2:.4f}\n")
        print(f"\r[ortho] {i + 1}/{len(idx)}  {ortho.shape[1]}x{ortho.shape[0]} px @ {gsd:.3f} m", end="")
    print(f"\n[done] outputs in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
