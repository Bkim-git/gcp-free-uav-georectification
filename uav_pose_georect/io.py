"""Video frames, DJI SRT telemetry, and CSV helpers."""
import os
import re
import shutil
import subprocess

import cv2
import numpy as np

SRT_PATTERN = re.compile(
    r"(\d\d):(\d\d):(\d\d),\d+\s-->"
    r".*?(?:GPS|RTK)\s*\(([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\)"
    r".*?H\s*([-0-9.]+)m"
    r".*?F\.PRY\s*\(([-0-9.]+)\D?,\s*([-0-9.]+)\D?,\s*([-0-9.]+)\D?\)"
    r".*?G\.PRY\s*\(([-0-9.]+)\D?,\s*([-0-9.]+)\D?,\s*([-0-9.]+)\D?\)",
    re.DOTALL)


def ffmpeg_binary():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("ffmpeg not found: install ffmpeg or `pip install imageio-ffmpeg`")


def extract_srt(video_path):
    """Return the embedded subtitle stream of a DJI video as SRT text."""
    res = subprocess.run([ffmpeg_binary(), "-i", video_path, "-map", "0:s:0", "-c:s", "srt", "-f", "srt", "-"],
                         capture_output=True)
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError("ffmpeg could not extract a subtitle stream:\n" + res.stderr[-400:].decode(errors="replace"))
    return res.stdout.decode("utf-8", errors="replace")


def parse_srt(text, crs_transformer=None):
    """SRT text -> (t_s, rows[X, Y, Z_home, gp, gr, gy, fp, fr, fy]); angles in radians, unwrapped.

    crs_transformer(lon, lat) -> (X, Y); without it X, Y stay in degrees.
    Each subtitle covers one second, so its telemetry is stamped at the interval midpoint.
    """
    rows = []
    for m in SRT_PATTERN.finditer(text):
        h, mn, s = (int(v) for v in m.group(1, 2, 3))
        lon, lat = float(m.group(4)), float(m.group(5))
        x, y = crs_transformer(lon, lat) if crs_transformer else (lon, lat)
        ang = np.deg2rad([float(v) for v in m.group(11, 12, 13, 8, 9, 10)])
        rows.append([h * 3600 + mn * 60 + s + 0.5, x, y, float(m.group(7)), *ang])
    if not rows:
        raise RuntimeError("no telemetry lines matched SRT_PATTERN; inspect the SRT text")
    rows = np.asarray(rows, float)
    rows[:, 4:] = np.unwrap(rows[:, 4:], axis=0)
    return rows[:, 0], rows[:, 1:]


def video_info(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video_path}")
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS), n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def frame_plan(video_path, sample_fps=None, max_frames=None):
    """Source frame indices to decode at the requested sampling rate, and their times (s)."""
    info = video_info(video_path)
    step = 1.0 if (sample_fps is None or sample_fps >= info["fps"]) else info["fps"] / sample_fps
    idx = np.unique(np.round(np.arange(0, info["n_frames"], step)).astype(int))
    idx = idx[idx < info["n_frames"]][:max_frames]
    return idx, idx / info["fps"]


def load_flight(video_path, gcps_csv, epsg, sample_fps=None, max_frames=None):
    """Frame indices, times, telemetry (n, 9) and GCPs, with X/Y shifted to a local origin.

    Returns (idx, times, tele, gcps, shift); add `shift` back to recover CRS coordinates.
    """
    from pyproj import Transformer
    idx, times = frame_plan(video_path, sample_fps, max_frames)
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    tele = load_telemetry(video_path, times, tf.transform)
    gcps = load_gcps_csv(gcps_csv)
    shift = np.floor(tele[:, :2].min(0))
    tele[:, :2] -= shift
    return idx, times, tele, gcps - shift, shift


def iter_frames(video_path, indices):
    """Yield BGR frames at the given sorted source indices, decoding sequentially."""
    cap = cv2.VideoCapture(video_path)
    wanted = set(int(i) for i in indices)
    last = max(wanted)
    i = 0
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            yield frame
        i += 1
    cap.release()


def load_telemetry(video_path, times_s, crs_transformer=None):
    """Telemetry from the embedded SRT, linearly interpolated to the given frame times (n, 9)."""
    t, data = parse_srt(extract_srt(video_path), crs_transformer)
    return np.column_stack([np.interp(times_s, t, data[:, k]) for k in range(data.shape[1])])


def load_telemetry_csv(path, times_s):
    """Fallback for non-DJI footage. Columns: time_s,X,Y,Z,gp_deg,gr_deg,gy_deg[,fp_deg,fr_deg,fy_deg]."""
    a = np.genfromtxt(path, delimiter=",", names=True)
    cols = [c for c in a.dtype.names if c != "time_s"]
    data = np.column_stack([a[c] for c in cols]).astype(float)
    data[:, 3:] = np.unwrap(np.deg2rad(data[:, 3:]), axis=0)
    return np.column_stack([np.interp(times_s, a["time_s"], data[:, k]) for k in range(data.shape[1])])


def load_gcps_csv(path):
    """GCP world coordinates (N, 2) from a CSV with header columns id, X, Y[, Z] (metric CRS)."""
    a = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    names = {n.lower(): n for n in a.dtype.names}
    x = next(names[k] for k in ("x", "easting", "e") if k in names)
    y = next(names[k] for k in ("y", "northing", "n") if k in names)
    return np.column_stack([a[x], a[y]]).astype(float)


def load_pixels_csv(path):
    a = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return np.column_stack([a["u"], a["v"]]).astype(float)


def save_pixels_csv(path, px):
    rows = [f"GCP{i + 1},{u:.2f},{v:.2f}" for i, (u, v) in enumerate(px)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("id,u,v\n" + "\n".join(rows) + "\n")


def write_extents_csv(path, extents):
    np.savetxt(path, np.column_stack([np.arange(len(extents)), extents]), delimiter=",", comments="",
               fmt=["%d"] + ["%.4f"] * 4, header="frame,xmin,xmax,ymin,ymax")


def write_telemetry_csv(path, times_s, tele):
    deg = tele.copy()
    deg[:, 3:] = np.rad2deg(deg[:, 3:])
    np.savetxt(path, np.column_stack([times_s, deg]), delimiter=",", fmt="%.6f", comments="",
               header="time_s,X,Y,Z,gp_deg,gr_deg,gy_deg,fp_deg,fr_deg,fy_deg")
