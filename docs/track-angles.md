# Selected track angles

Run from the repository with the analysis environment active.

```bash
SEG=/pscratch/sd/c/cborden/fsdcube/dqdx-matched-prc-adcbusy8.BhDjGX/prc8/segments.hdf5
python -u -m analysis.track_angles --segments "$SEG" --output-dir "$OUT/track-angles"
```

Use a fresh output directory. The paired file supplies selection paths and
size/mtime checks. To compare a different production directly, replace
`--segments "$SEG"` with `--data-selection "$DATA" --mc-selection "$MC"`
using merged selection HDF5 files. Confirm the printed input paths.

Each selected track contributes once, using the normalized physical PCA
direction in `tracks/data` before segment, timing or fiducial cuts.
Detector (x,y,z) here means FLOW (z,y,x). The program rejects conflicting
drift_direction metadata where available. Track sense is unknown.

- drift_z.pdf and pixel_x.pdf show acos of the absolute direction cosine
  to each axis in 3D, folded to 0–90 degrees.
- azimuth.pdf shows atan2(detector y, detector x) modulo 180 degrees.
  A track parallel to drift has undefined azimuth and is omitted from this
  and the joint plot. The manifest records that count.
- joint.pdf compares the drift angle and projected azimuth together in
  10-degree cells. The difference is MC minus data in percentage points.

Each sample is normalized separately. These are observed fractions per bin
without solid-angle or acceptance corrections. The 1D plots use 5-degree bins
and marginal binomial standard errors assuming independent tracks. The errors
do not include event correlations or systematics and can vanish in empty bins.
CSV fractions are in units of one. The final upper edge is included.

For later matching, join tracks.csv to segment rows by sample, file_id,
source_event_row and track_id. Recompute cell populations after applying the
same cuts as the target profile, check common support and retain whole tracks
in bootstrap draws. Segment-weighted profiles can emphasize longer tracks.
The two angles in the joint plot discard the relative sign of the drift slope
with respect to the transverse projection.
