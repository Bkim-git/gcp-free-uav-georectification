# gcp-free-uav-georectification

Pose-based (GCP-free) georectification of UAV video with a single-frame pose-bias calibration.

Code for: B. Kim, Y. S. Park, J. Jeon, "Uncertainty Attribution and Bias Correction in Pose-Based UAV
Georectification over Planar Water-Surface Analogues," *IEEE Geoscience and Remote Sensing Letters* (under review).

## Run

```bash
pip install -r requirements.txt
python run.py          # georectify example/clip.mov -> output/run/
python evaluate.py     # CbR / PbR / calibrated accuracy -> output/evaluate/
python tests/test_core.py
```

Settings are the constants at the top of each script. Delete `example/gcps_px_frame0.csv` to pick
the GCPs interactively on the first frame.

## Inputs

- Video: DJI `.mov`/`.mp4` with the telemetry subtitle stream (`RTK`/`GPS`, `H`, `F.PRY`, `G.PRY`). Needs ffmpeg (bundled via `imageio-ffmpeg`). Other platforms: `io.load_telemetry_csv`.
- `gcps.csv`: `id,X,Y[,Z]` in a metric CRS (`EPSG` in the script).
- `gcps_px_frame0.csv`: `id,u,v` on the first decoded frame.
- `FX`, `FY`: focal length (px) of the dewarped stream. `LEVER`: antenna-to-camera offset (body forward, right, down, m).

## Outputs

- `run.py`: `bias.json`, `frames/*.png` + `.pgw` (north-up, opens in QGIS), `extents.csv`, `telemetry.csv`, `preview.mp4`.
- `evaluate.py`: `gcp_tracks.npy`, `accuracy_<method>.csv`, `summary.csv`, `fig_error.png`.

## Example

First 30 s of the flight in the paper (DJI Phantom 4 RTK, 3840 x 2160, re-encoded) with nine GCPs (UTM 52N).
`run.py` gives the paper's offset: dX, dY, dZ = -3.0, -4.3, -2.6 m; dpitch, droll, dyaw = -2.7, +2.4, +2.0 deg.
`evaluate.py` (mean Euclidean error, m):

| Method | Mean | Median | Max |
|---|---|---|---|
| CbR (in-sample) | 0.03 | 0.03 | 0.03 |
| CbR (leave-one-out) | 0.06 | 0.06 | 0.06 |
| PbR baseline | 2.88 | 2.79 | 3.43 |
| PbR + single-frame bias | 0.79 | 0.84 | 1.62 |
| PbR + flight-pooled bias | 0.61 | 0.52 | 1.14 |

Full-flight results are in the paper.

## Conventions

World ENU in a metric CRS (Z = 0 at take-off height); camera OpenCV (X right, Y down, Z forward);
DJI gimbal pitch 0 = horizontal, -90 deg = nadir; yaw = compass heading. Angles are radians inside the package.
Single horizontal ground plane; frame-level rasters only.

MIT License.
