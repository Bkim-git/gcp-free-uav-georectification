"""Per-frame georectification accuracy statistics (Watts et al. 2024, Eqs. 1-12)."""
import numpy as np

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
    return dict(n=0, **{k: np.nan for k in STAT_NAMES[1:]})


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
