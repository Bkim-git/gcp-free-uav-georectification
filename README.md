# uav-pose-georect

Pose-based (GCP-free) georectification of UAV video, with a single-frame calibration of a constant pose offset and an accuracy evaluation against GCP-based rectification.

## Run

```
pip install -r requirements.txt
python evaluate.py
python run.py
```

evaluate.py writes the accuracy at the GCPs to output/evaluate/. run.py writes the georectified frames to output/run/ and needs example/flight.mov. Settings are the constants at the top of each script.

## Data (example/)

One flight of a DJI Phantom 4 RTK over a planar field with nine surveyed GCPs: 1,017 frames at 4 Hz, 3840 x 2160. Coordinates are EPSG:32652 (UTM 52N), m.

- flight.mov: the frames, with the 1 Hz telemetry as a subtitle stream. Provided as a separate file; place it in example/.
- telemetry.csv: the telemetry interpolated to the frame times. Position, height above take-off, and gimbal (g) and body (f) pitch, roll, yaw in degrees. Gimbal pitch 0 is horizontal and -90 is nadir; yaw is the compass heading.
- gcps.csv: surveyed coordinates of the GCPs.
- gcp_tracks.npy: pixel positions of the GCPs in every frame, shape (1017, 9, 2), within 6 px of the target centre except GCP4 and GCP7 in frames 1002 to 1016 (26 to 46 px).
- gcps_px_frame0.csv: pixel positions of the GCPs in the first frame.
