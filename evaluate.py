"""Track GCPs through the video and compare georectification accuracy:
CbR (in-sample and leave-one-out), PbR baseline, single-frame bias calibration, flight-pooled calibration.

Outputs (OUTPUT_DIR): gcp_tracks.npy, accuracy_<method>.csv, summary.csv, fig_error.png.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from uav_pose_georect import bias, cbr, io, metrics, pbr, picker  # noqa: E402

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
    idx, fps = io.frame_plan(VIDEO, SAMPLE_FPS, MAX_FRAMES)
    times = idx / io.video_info(VIDEO)["fps"]
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{EPSG}", always_xy=True)
    tele = io.load_telemetry(VIDEO, times, tf.transform)
    gcps = io.load_gcps_csv(GCPS_CSV)
    shift = np.floor(tele[:, :2].min(0))
    tele[:, :2] -= shift
    gcps -= shift

    frames = io.iter_frames(VIDEO, idx)
    first = next(frames)
    H, W = first.shape[:2]
    if os.path.exists(GCP_PIXELS_CSV):
        px0 = io.load_pixels_csv(GCP_PIXELS_CSV)
    else:
        px0 = picker.pick_gcps(first, len(gcps))
        io.save_pixels_csv(GCP_PIXELS_CSV, px0)
    tracker = cbr.GcpTracker(first, px0, gcps)
    tracks = [px0]
    for i, frame in enumerate(frames, 1):
        tracks.append(tracker.update(frame))
        print(f"\r[track] {i + 1}/{len(idx)}", end="")
    tracks = np.asarray(tracks)
    np.save(os.path.join(OUTPUT_DIR, "gcp_tracks.npy"), tracks)
    print()

    fit1 = bias.estimate_delta(gcps, tracks[0], tele[0], FX, FY, (W, H), LEVER)
    fit_all = bias.estimate_delta(gcps, tracks, tele, FX, FY, (W, H), LEVER)
    print("[bias] single-frame delta = ({:+.2f}, {:+.2f}, {:+.2f}) m, ({:+.2f}, {:+.2f}, {:+.2f}) deg, RMS {:.3f} m".format(
        *fit1["delta"][:3], *np.rad2deg(fit1["delta"][3:]), fit1["rms"]))

    methods = {
        "cbr": ("CbR (in-sample)", lambda f, px: cbr.project_pixels_to_world(px, tracks[f], gcps, (W, H))),
        "cbr_loo": ("CbR (leave-one-out)", lambda f, px: _loo(f, tracks, gcps, (W, H))),
        "pbr": ("PbR baseline", lambda f, px: pbr.project_pixels_to_world(px, tele[f], FX, FY, (W, H), LEVER)),
        "p2": ("PbR + single-frame bias", lambda f, px: bias.project_corrected(px, tele[f], fit1["delta"], FX, FY, (W, H), LEVER)),
        "p3": ("PbR + flight-pooled bias", lambda f, px: bias.project_corrected(px, tele[f], fit_all["delta"], FX, FY, (W, H), LEVER)),
    }
    summary = {}
    for tag, (label, project) in methods.items():
        stats = []
        for f in range(len(tracks)):
            ok = cbr.in_frame(tracks[f], (W, H))
            stats.append(metrics.frame_stats(project(f, tracks[f][ok]), gcps[ok]) if ok.sum() >= 4 else metrics.nan_stats())
        metrics.write_csv(os.path.join(OUTPUT_DIR, f"accuracy_{tag}.csv"), stats, times)
        summary[label] = (metrics.summarize(stats), [s["mean_euclid"] for s in stats])

    with open(os.path.join(OUTPUT_DIR, "summary.csv"), "w", encoding="utf-8") as f:
        f.write("method,n_frames,mean_m,median_m,max_m\n")
        print(f"\n{'method':28s} {'frames':>6s} {'mean':>7s} {'median':>7s} {'max':>7s}  (mean Euclidean error, m)")
        for label, (s, _) in summary.items():
            f.write(f"{label},{s['n_frames']},{s['mean']:.3f},{s['median']:.3f},{s['max']:.3f}\n")
            print(f"{label:28s} {s['n_frames']:6d} {s['mean']:7.3f} {s['median']:7.3f} {s['max']:7.3f}")

    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for label, (_, e) in summary.items():
        ax.plot(times, e, lw=1.2, label=label)
    ax.set(yscale="log", xlabel="Time (s)", ylabel="Mean Euclidean error (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_error.png"), dpi=200)
    print(f"[done] outputs in {OUTPUT_DIR}")


def _loo(f, tracks, gcps, image_size):
    """Project each in-frame GCP with a homography fitted on the other in-frame GCPs."""
    px = tracks[f]
    ok = np.where(cbr.in_frame(px, image_size))[0]
    out = []
    for i in ok:
        rest = ok[ok != i]
        out.append(cbr.project_pixels_to_world(px[[i]], px[rest], gcps[rest], image_size)[0])
    return np.asarray(out)


if __name__ == "__main__":
    main()
