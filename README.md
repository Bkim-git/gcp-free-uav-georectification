# gcp-free-uav-georectification

Pose-based (GCP-free) georectification of UAV video with a single-frame pose-bias calibration.

Each frame is projected onto a horizontal ground plane using only the onboard telemetry
(GNSS position and gimbal attitude). A constant six-parameter pose offset
(dX, dY, dZ, dpitch, droll, dyaw) is estimated once, from a few ground control points (GCPs)
visible in the first frame, and then applied to every later frame without further GCP input.
`evaluate.py` additionally tracks the GCPs through the video and reports the accuracy of
correspondence-based rectification (CbR), the pose-based baseline (PbR), and the calibrated result.

Companion code for:

> B. Kim, Y. S. Park, and J. Jeon, "Uncertainty Attribution and Bias Correction in Pose-Based UAV
> Georectification over Planar Water-Surface Analogues," *IEEE Geoscience and Remote Sensing Letters*
> (under review).

## Install

```bash
pip install -r requirements.txt
```

`ffmpeg` is used to read the telemetry subtitle stream of DJI videos. If it is not on your `PATH`,
the `imageio-ffmpeg` wheel in `requirements.txt` provides a bundled binary.

## Quick start

```bash
python run.py        # georectify example/clip.mov -> output/run/
python evaluate.py   # track GCPs and compare CbR / PbR / calibrated accuracy -> output/evaluate/
python tests/test_core.py
```

All settings are constants at the top of each script. To use your own flight, edit `VIDEO`,
`GCPS_CSV`, `EPSG`, and `FX`/`FY`. Delete `GCP_PIXELS_CSV` to pick the GCPs interactively on
the first frame (left-click in order, `u` to undo, Enter to confirm).

## Example data

`example/` contains the first 30 s of the flight analysed in the paper (DJI Phantom 4 RTK,
3840 x 2160, 30 fps, re-encoded to 10 Mbit/s with the original telemetry stream), nine surveyed
GCPs in UTM 52N (`gcps.csv`), and their pixel positions on the first frame (`gcps_px_frame0.csv`).
The full 254 s flight used in the paper is available from the corresponding author.

`run.py` on the example reproduces the single-frame offset reported in the paper:
dX, dY, dZ = -3.0, -4.3, -2.6 m and dpitch, droll, dyaw = -2.7, +2.4, +2.0 deg, with a fit RMS of 0.08 m.
Accuracy over this 30 s clip (`evaluate.py`, mean Euclidean error of the projected GCPs):

| Method | Mean (m) | Median (m) | Max (m) |
|---|---|---|---|
| CbR (in-sample) | 0.03 | 0.03 | 0.03 |
| CbR (leave-one-out) | 0.06 | 0.06 | 0.06 |
| PbR baseline | 2.88 | 2.79 | 3.43 |
| PbR + single-frame bias | 0.79 | 0.84 | 1.62 |
| PbR + flight-pooled bias | 0.61 | 0.52 | 1.14 |

Errors over the full flight, which includes larger altitude and viewing-angle changes, are reported in the paper.

## Inputs

| Input | Format |
|---|---|
| Video | DJI `.mov`/`.mp4` with an embedded subtitle stream containing `RTK(lon,lat,alt)` or `GPS(...)`, `H ...m`, `F.PRY(...)`, `G.PRY(...)`. For other platforms, supply a CSV through `io.load_telemetry_csv` (`time_s,X,Y,Z,gp_deg,gr_deg,gy_deg[,fp_deg,fr_deg,fy_deg]`). |
| GCPs | CSV with header `id,X,Y[,Z]` in a metric, projected CRS (set `EPSG` accordingly). |
| GCP pixels | CSV with header `id,u,v`, one row per GCP in the same order, on the first decoded frame. |
| Intrinsics | `FX`, `FY` in pixels for the dewarped stream, calibrated separately (e.g. OpenCV `calibrateCamera`). |
| Lever arm | Antenna-to-camera offset in the body frame (forward, right, down), metres. Default is the DJI P4 RTK value; set `(0, 0, 0)` to disable. |

Altitude `Z` is the height above the take-off point (`H` in the DJI subtitle), so the ground plane
is `Z = 0` at take-off level.

## Outputs

`run.py` writes to `output/run/`:

| File | Content |
|---|---|
| `bias.json` | fitted offset (m and rad/deg), fit RMS, settings |
| `frames/frame_NNNNN.png` + `.pgw` | north-up rectified rasters with ESRI world files (open directly in QGIS) |
| `extents.csv` | per-frame `xmin,xmax,ymin,ymax` in the GCP CRS |
| `telemetry.csv` | per-frame telemetry used (projected, interpolated) |
| `preview.mp4` | all frames on a common canvas |

`evaluate.py` writes to `output/evaluate/`: `gcp_tracks.npy` (T, N, 2), per-frame
`accuracy_<method>.csv` (bias, standard deviation, RMSD, mean and maximum Euclidean error),
`summary.csv`, and `fig_error.png`.

## API

```python
from uav_pose_georect import pbr, bias, cbr, io

pose = tele[i]                                   # [X, Y, Z, gp, gr, gy, fp, fr, fy], m and rad
fit = bias.estimate_delta(gcps_world, gcps_px, tele[0], fx, fy, (W, H))
ortho, extent, gsd = bias.orthorectify_corrected(frame, pose, fit["delta"], fx, fy, gsd=0.05)
xy = bias.project_corrected(pixels, pose, fit["delta"], fx, fy, (W, H))

ortho, extent, gsd = pbr.orthorectify(frame, pose, fx, fy, gsd=0.05)      # uncalibrated baseline
ortho, extent, gsd = cbr.orthorectify(frame, gcps_px, gcps_world, gsd=0.05)  # GCP homography
```

Conventions: world ENU (X east, Y north, Z up) in a metric CRS; camera OpenCV (X right, Y down,
Z forward); DJI gimbal pitch 0 = horizontal, -90 deg = nadir; yaw = compass heading, clockwise from north.
Pass world coordinates in a local origin (e.g. subtract the minimum easting/northing) so that
the homography fits stay well conditioned.

## Limitations

- Single horizontal plane: terrain relief or a sloping water surface is projected with a lateral
  error of roughly `dz * tan(incidence angle)`.
- The calibrated offset is assumed constant over the flight; the residual grows as the operating
  altitude and viewing geometry depart from the calibration frame (see the paper).
- Frame-level rasters only; mosaicking is left to external tools.

## License

MIT
