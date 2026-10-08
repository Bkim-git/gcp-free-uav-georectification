"""Track GCPs through the video and compare georectification accuracy:
CbR (in-sample and leave-one-out), PbR baseline, single-frame bias calibration, flight-pooled calibration.

Outputs (OUTPUT_DIR): gcp_tracks.npy, accuracy_<method>.csv, summary.csv, fig_error.png.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from uav_pose_georect import cbr, io, pbr, picker  # noqa: E402

VIDEO = "example/clip.mov"
GCPS_CSV = "example/gcps.csv"
GCP_PIXELS_CSV = "example/gcps_px_frame0.csv"
OUTPUT_DIR = "output/evaluate"
EPSG = 32652
FX = FY = 2237.4
LEVER = pbr.DEFAULT_LEVER
SAMPLE_FPS = 4                           # keep inter-frame motion small for the tracker
MAX_FRAMES = None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    idx, times, tele, gcps, _ = io.load_flight(VIDEO, GCPS_CSV, EPSG, SAMPLE_FPS, MAX_FRAMES)
    frames = io.iter_frames(VIDEO, idx)
    first = next(frames)
    H, W = first.shape[:2]
    tracker = cbr.GcpTracker(first, picker.load_or_pick(GCP_PIXELS_CSV, first, len(gcps)), gcps)
    tracks = [tracker.px.copy()]
    for i, frame in enumerate(frames, 2):
        tracks.append(tracker.update(frame))
        print(f"\r[track] {i}/{len(idx)}", end="")
    tracks = np.asarray(tracks)
    np.save(os.path.join(OUTPUT_DIR, "gcp_tracks.npy"), tracks)
    print()

    fit1 = pbr.estimate_delta(gcps, tracks[0], tele[0], FX, FY, (W, H), LEVER)
    fit_all = pbr.estimate_delta(gcps, tracks, tele, FX, FY, (W, H), LEVER)
    print("[bias] single-frame delta = ({:+.2f}, {:+.2f}, {:+.2f}) m, ({:+.2f}, {:+.2f}, {:+.2f}) deg, RMS {:.3f} m".format(
        *fit1["delta"][:3], *np.rad2deg(fit1["delta"][3:]), fit1["rms"]))

    methods = {
        "cbr": ("CbR (in-sample)", lambda f, px: cbr.project_pixels_to_world(px, tracks[f], gcps, (W, H))),
        "cbr_loo": ("CbR (leave-one-out)", lambda f, px: _loo(tracks[f], gcps, (W, H))),
        "pbr": ("PbR baseline", lambda f, px: pbr.project_pixels_to_world(px, tele[f], FX, FY, (W, H), LEVER)),
        "p2": ("PbR + single-frame bias", lambda f, px: pbr.project_corrected(px, tele[f], fit1["delta"], FX, FY, (W, H), LEVER)),
        "p3": ("PbR + flight-pooled bias", lambda f, px: pbr.project_corrected(px, tele[f], fit_all["delta"], FX, FY, (W, H), LEVER)),
    }
    errors = {}
    rows = ["method,n_frames,mean_m,median_m,max_m"]
    print(f"\n{'method':28s} {'frames':>6s} {'mean':>7s} {'median':>7s} {'max':>7s}  (mean Euclidean error, m)")
    for tag, (label, project) in methods.items():
        stats = []
        for f in range(len(tracks)):
            ok = cbr.in_frame(tracks[f], (W, H))
            stats.append(frame_stats(project(f, tracks[f][ok]), gcps[ok]) if ok.sum() >= 4 else nan_stats())
        write_csv(os.path.join(OUTPUT_DIR, f"accuracy_{tag}.csv"), stats, times)
        errors[label] = [s["mean_euclid"] for s in stats]
        s = summarize(stats)
        rows.append(f"{label},{s['n_frames']},{s['mean']:.3f},{s['median']:.3f},{s['max']:.3f}")
        print(f"{label:28s} {s['n_frames']:6d} {s['mean']:7.3f} {s['median']:7.3f} {s['max']:7.3f}")
    with open(os.path.join(OUTPUT_DIR, "summary.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")

    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for label, e in errors.items():
        ax.plot(times, e, lw=1.2, label=label)
    ax.set(yscale="log", xlabel="Time (s)", ylabel="Mean Euclidean error (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_error.png"), dpi=200)
    print(f"[done] outputs in {OUTPUT_DIR}")


def _loo(px, gcps, image_size):
    """Project each in-frame GCP with a homography fitted on the other in-frame GCPs."""
    ok = np.where(cbr.in_frame(px, image_size))[0]
    return np.array([cbr.project_pixels_to_world(px[[i]], px[ok != i], gcps[ok != i], image_size)[0] for i in ok])


STAT_NAMES = ("n", "bias_x", "bias_y", "std_x", "std_y", "rmsd_x", "rmsd_y",
              "mean_euclid", "max_euclid", "drmsd")


def frame_stats(predicted_xy, true_xy):
    r = np.asarray(predicted_xy, float) - np.asarray(true_xy, float)[:, :2]
    dx, dy = r[:, 0], r[:, 1]
    e = np.hypot(dx, dy)
    return dict(n=len(r), bias_x=dx.mean(), bias_y=dy.mean(), std_x=dx.std(), std_y=dy.std(),
                rmsd_x=np.sqrt(np.mean(dx ** 2)), rmsd_y=np.sqrt(np.mean(dy ** 2)),
                mean_euclid=e.mean(), max_euclid=e.max(), drmsd=np.hypot(dx.std(), dy.std()))


def nan_stats():
    return dict.fromkeys(STAT_NAMES, np.nan) | {"n": 0}


def write_csv(path, stats_list, times=None):
    with open(path, "w", encoding="utf-8") as f:
        f.write("frame,time_s," + ",".join(STAT_NAMES) + "\n")
        for i, s in enumerate(stats_list):
            t = i if times is None else times[i]
            f.write(f"{i},{t:.3f}," + ",".join(f"{s[k]:.6f}" if k != "n" else str(s[k]) for k in STAT_NAMES) + "\n")


def summarize(stats_list):
    """Flight-mean of mean_euclid, plus median and max over frames (NaN frames ignored)."""
    e = np.array([s["mean_euclid"] for s in stats_list], float)
    e = e[np.isfinite(e)]
    return dict(n_frames=len(e), mean=e.mean(), median=np.median(e), max=e.max())


if __name__ == "__main__":
    main()
