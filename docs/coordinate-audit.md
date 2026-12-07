# Data/MC coordinate audit

`analysis.coordinate_audit` checks the FLOW hit coordinates actually used by the
analysis. It never substitutes larnd-sim internal coordinates or modifies inputs.
It reads the schema-2 selections recorded in an existing segment file, verifies
file size/mtime, and includes hits with `selected_track_id >= 0`. The hit audit
has no segmentation or face cuts. A separate audit examines the saved segments.

From the repository in the analysis environment:

```bash
python -u -m analysis.coordinate_audit \
  --segments "$SEG" \
  --output-dir "$OUT/coordinate-audit-v1"
```

Use a new directory each run. `--data-selection` and `--mc-selection` can override
relocated paths, but the size/mtime must still match the original selections.
PDFs, CSVs and a JSON manifest are written; there are no PNG or NPZ outputs.

Defaults are x=[0,46.788], y=[0,29.388], z=[0,47.616] cm. Override with
`--x-range`, `--y-range`, `--z-range`. Boundary values are included. These are
hypotheses to check, not cuts applied to the selected hits. Metadata or channel
layouts may have slightly different physical vs pixel-center bounds.

## Outputs

- `geometry_bounds.csv`: stored `lar_detector_bounds`, where finite with shape
  (2,3), versus the assumed bounds. Missing/unsupported metadata is explicitly
  reported. All copied geometry/run/calibration/t0 attributes are also retained
  in `manifest.json`, including unsupported bounds representations.
- `coordinate_summary.csv`: per sample/source-file/IO-group/axis exact extrema,
  nonfinite counts, assumed-range exclusion counts/fractions, approximate 1st,
  50th, 99th percentiles, and full-sample linear fits against stored t_drift.
  Fit columns include finite-pair count, slope [cm/tick], intercept [cm], residual
  RMS [cm], and R squared. Degenerate fits are NaN, not evidence for agreement.
- `coordinates_vs_drift.pdf`: a page per sample/source/IO group with x,y,z versus
  t_drift. Scatter points are sampled, the overlaid fits use all finite pairs.
  Expected bounds are dashed. Autoscaling retains out-of-range points.
- `pixels.csv`: each full electronics address per source, occupancy, mean y,z,
  min/max y,z and a position-variability flag. Invalid addresses or transverse
  coordinates are excluded from pixel mapping and counted in the manifest.
- `pixel_maps.pdf`: equal-aspect y-z maps per source/IO group, showing log10
  occupancy and chip colors. Up to ten addresses are labelled as
  IO-channel/chip/channel; all addresses are in the CSV. Colors identify chips
  within each page, not a cross-sample correspondence. The expected rectangle
  is dashed. These are observed channel-center maps, not physical chip outlines.
- `pixel_comparison.csv`: data/MC comparison of full addresses pooled over files,
  with MC-minus-data y,z displacement and status. `variable_mapping` flags an
  address whose position changes across hits or files; it is not averaged away.
  `data_only`/`mc_only` indicate observed occupancy, not necessarily missing
  geometry or disabled hardware. Same-address comparisons are provisional until
  channel-numbering conventions are confirmed. A permutation of address labels
  cannot be resolved automatically by this audit.
- `segment_range_check.csv`: exact per sample/file/segment-group counts and
  fraction outside the assumed transverse y,z bounds, with nonfinite counts
  separate. This measures potential follow-up-bin exclusions directly.
- `manifest.json`: completion/failure status, input identities, source hash,
  settings, metadata and pixel-consistency counts.

Ranges, fits and pixel consistency use all selected hits. Quantiles/scatters use
uniform random-priority samples (default 10,000 hits per source/IO group,
`--plot-sample`, reproducible with `--seed`). Hits are streamed in chunks
(`--chunk-rows`); memory scales with source groups and observed channels, not the
full hit table. Pixel tolerance defaults to 1e-5 cm (`--pixel-tolerance-cm`).

## Interpretation

Confirm the expected drift axis by a tight x-versus-t_drift linear relation,
checking slope sign and intercept per drift region. Convert its slope to cm/us
using that source's CRS tick period. Different drift velocities can legitimately
produce different slopes. A single IO group spanning multiple drift regions
may produce multiple lines: split by the appropriate geometry region before
interpreting a poor fit as an axis mistake.

Check y/z ranges against declared detector bounds and compare the labelled pixel
maps for translations, reflections, axis exchanges or unit factors. Finite
sampling and track acceptance can leave physical edges unpopulated. A map
mismatch needs geometry/channel-numbering investigation; occupancy differences
alone are not a geometry failure.

There is deliberately no universal pass/fail verdict: geometry bounds may be
missing, populations can differ, and IO-group/channel conventions need context.
In particular, a perfect x-versus-drift line does NOT establish correct t0:
FLOW constructs x using that same reconstructed drift time.

## Local validation example (2026-12-07)

The older local comparison `reflow-v3-feb2026_vs_fsdcube-sim-v1-prc256`, run-004,
was audited end to end. Both samples have selected-hit y from approximately
119.226 to 148.614 cm, not 0 to 29.388 cm. Their z range is approximately
0.186 to 47.430 cm. All 83,591 data and 1,609 MC segments were outside the default
y-z rectangle because of y. All 932 common observed electronics addresses had
consistent transverse positions; noncommon addresses alone do not establish
hardware differences. The x intercept is approximately 48.0675 cm, with negative
slopes of -0.01104278 cm/tick (data) and -0.01071074 cm/tick (MC).

Stored geometry metadata in this example has degenerate x bounds and y bounds
covering more than the active Cube tile. `bounds_status` flags zero-width metadata
axes explicitly. Do not infer the full drift volume from such metadata alone.
These findings concern the older local files; audit the current NERSC matched-prc
selections before changing their follow-up geometry bins or coordinate offsets.
