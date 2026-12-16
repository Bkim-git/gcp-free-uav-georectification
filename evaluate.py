"""Accuracy of CbR, PbR, and calibrated PbR at the GCPs."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from uav_pose_georect import cbr, io, pbr, picker  # noqa: E402

TELEMETRY_CSV = "example/telemetry.csv"  # one row per video frame
GCPS_CSV = "example/gcps.csv"
TRACKS_NPY = "example/gcp_tracks.npy"    # tracked from VIDEO if missing
VIDEO = "example/flight.mov"
GCP_PIXELS_CSV = "example/gcps_px_frame0.csv"
OUTPUT_DIR = "output/evaluate"
IMAGE_SIZE = (3840, 2160)
FX = FY = 2237.4
LEVER = pbr.DEFAULT_LEVER
CALIB_FRAME = 0


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    times = np.genfromtxt(TELEMETRY_CSV, delimiter=",", skip_header=1, usecols=0)
    tele = io.load_telemetry_csv(TELEMETRY_CSV, times)
    shift = np.floor(tele[:, :2].min(0))
    tele[:, :2] -= shift
    gcps = io.load_gcps_csv(GCPS_CSV) - shift
    if not os.path.exists(TRACKS_NPY):
        np.save(TRACKS_NPY, track(gcps, len(tele)))
    tracks = np.load(TRACKS_NPY).astype(float)

    d1 = pbr.estimate_delta(gcps, tracks[CALIB_FRAME], tele[CALIB_FRAME], FX, FY, IMAGE_SIZE, LEVER)["delta"]
    d_all = pbr.estimate_delta(gcps, tracks, tele, FX, FY, IMAGE_SIZE, LEVER)["delta"]
    methods = {
        "CbR": lambda f, px: cbr.project_pixels_to_world(px, tracks[f], gcps, IMAGE_SIZE),
        "CbR (leave-one-out)": lambda f, px: _loo(tracks[f], gcps),
        "PbR": lambda f, px: pbr.project_pixels_to_world(px, tele[f], FX, FY, IMAGE_SIZE, LEVER),
        "PbR + single-frame calibration": lambda f, px: pbr.project_corrected(px, tele[f], d1, FX, FY, IMAGE_SIZE, LEVER),
        "PbR + pooled calibration": lambda f, px: pbr.project_corrected(px, tele[f], d_all, FX, FY, IMAGE_SIZE, LEVER),
    }
    errors = {}
    rows = ["method,mean_rms,bias_x,bias_y,std_x,std_y,p95,max"]
    for label, project in methods.items():
        res = residuals(project, tracks, gcps)
        errors[label] = np.array([frame_rms(r) for r in res])
        r = np.vstack(res)
        e = np.hypot(r[:, 0], r[:, 1])
        rows.append(f"{label},{np.nanmean(errors[label]):.3f},{r[:, 0].mean():+.3f},{r[:, 1].mean():+.3f},"
                    f"{r[:, 0].std():.3f},{r[:, 1].std():.3f},{np.percentile(e, 95):.3f},{e.max():.3f}")
    print("\n".join(rows))
    with open(os.path.join(OUTPUT_DIR, "summary.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    np.savetxt(os.path.join(OUTPUT_DIR, "accuracy.csv"), np.column_stack([times, *errors.values()]), delimiter=",",
               fmt="%.6f", comments="", header="time_s," + ",".join(errors))

    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for label, e in errors.items():
        ax.plot(times, e, lw=1.2, label=label)
    ax.set(yscale="log", xlabel="Time (s)", ylabel="RMS error (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_error.png"), dpi=200)


def track(gcps, n_frames):
    frames = io.iter_frames(VIDEO, range(n_frames))
    first = next(frames)
    tracker = cbr.GcpTracker(first, picker.load_or_pick(GCP_PIXELS_CSV, first, len(gcps)), gcps)
    return np.asarray([tracker.px.copy()] + [tracker.update(frame) for frame in frames])


def _loo(px, gcps):
    ok = np.where(cbr.in_frame(px, IMAGE_SIZE))[0]
    return np.array([cbr.project_pixels_to_world(px[[i]], px[ok != i], gcps[ok != i], IMAGE_SIZE)[0] for i in ok])


def residuals(project, tracks, gcps):
    """Predicted minus surveyed positions of the in-frame GCPs, one (n, 2) array per frame (empty below four GCPs)."""
    out = []
    for f, px in enumerate(tracks):
        ok = cbr.in_frame(px, IMAGE_SIZE)
        out.append(project(f, px[ok]) - gcps[ok] if ok.sum() >= 4 else np.empty((0, 2)))
    return out


def frame_rms(r):
    return np.sqrt(np.mean(np.sum(r ** 2, axis=1))) if len(r) else np.nan


if __name__ == "__main__":
    main()
