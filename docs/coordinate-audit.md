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
  --output-dir "$OUT/coordinate-audit-v2" \
  --plot-sample 1000 --chunk-rows 50000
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
  in `source_metadata.jsonl` (one record per sample/source), including unsupported
  bounds representations.
- `coordinate_summary.csv`: per sample/source-file/IO-group/axis exact extrema,
  nonfinite counts, assumed-range exclusion counts/fractions, approximate 1st,
  50th, 99th percentiles, and full-sample linear fits against stored t_drift.
  Fit columns include finite-pair count, slope [cm/tick], intercept [cm], residual
  RMS [cm], and R squared. Degenerate fits are NaN, not evidence for agreement.
- `coordinates_vs_drift.pdf`: a pooled page per sample/IO group with x,y,z versus
  t_drift. Scatter points are sampled, the overlaid fits use all finite pairs.
  Expected bounds are dashed. Autoscaling retains out-of-range points.
- `pixels.csv`: each full electronics address per source, occupancy, mean y,z,
  min/max y,z and a position-variability flag. Invalid addresses or transverse
  coordinates are excluded from pixel mapping and counted in `group_summary.csv`.
- `pixel_maps.pdf`: equal-aspect y-z maps pooled per sample/IO group, showing log10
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
  settings, peak process RSS, source/group counts and pixel-consistency counts.
  Metadata and group details are streamed to separate files rather than retained
  in this manifest.
- `group_summary.csv`: per-source/IO-group hit counts, invalid-pixel-hit counts
  and number of variable-position pixels.
- `source_metadata.jsonl`: one JSON object per source with `sample`, `file_id`,
  and `metadata` (the copied geometry/run/calibration/t0 attributes).

Ranges, fits and pixel consistency use all selected hits. Quantiles/scatters use
uniform random-priority samples (default 10,000 hits per source/IO group,
`--plot-sample`, reproducible with `--seed`). The pooled plots merge these samples
by priority, so files with fewer hits are not artificially given equal weight.
Pixel tolerance defaults to 1e-5 cm (`--pixel-tolerance-cm`). Pooled fits can hide
source differences; inspect per-source CSVs or enable the optional plots below.

## Memory, progress and optional source plots

The audit first streams source IDs into a temporary SQLite range index. It then
reads and finalizes one source at a time, including all of its ranges even when
sources are interleaved. CSV rows and source metadata are written incrementally.
Only one source's IO groups and the pooled physical channel maps/samples remain
in memory. Repeated detector channels no longer cost memory once per input file.
Memory still depends on the largest source's channel map, the number of unique
pooled channels/IO groups, chunk size, sample size, and open PDF batch size.

Segment bounds checks use vectorized finite/range masks and grouped counts per
chunk. SQLite combines those counts on disk rather than keeping a campaign-wide
Python dictionary. Its page cache is limited to about 8 MiB, and temporary sort
storage uses disk. The temporary `.audit-index-*` directory inside the output
directory is removed on normal completion or handled exceptions. A hard kill can
leave it behind; use a new output directory for the next run.

By default only pooled overview PDFs are produced (normally two files, with one
page per sample/IO group). To also render every source/IO group, add:

```bash
  --per-source-plots --pdf-pages-per-file 8
```

Optional PDFs go in `per_source/`. Every PDF writer, including overview writers,
is closed after at most eight pages by default, releasing the backend's retained
raster images. The first file keeps its base name; later batches have `_002`,
`_003`, etc. Smaller limits reduce retained PDF resources further. Per-source
plots still take time proportional to the number of groups.

Progress reports show elapsed seconds, current stage/source/row count, and **peak
process RSS in MiB**, at most every 30 seconds during processing. Stage completion
and PDF batch closure are always printed. Use `--progress-every-seconds` to change
the interval. Peak RSS is a high-water mark, not current memory, so it need not
fall after a source or PDF batch is released. Final peak RSS is in the manifest.
Reducing `--plot-sample` affects only scatter/quantile precision; reducing
`--chunk-rows` affects temporary memory. Neither changes the exact range/count
or regression populations. There are no changes to the coordinate assumptions,
hit selections, or t0 interpretation.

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

The memory-bounded implementation was also checked on these local inputs with
`--plot-sample 1000 --chunk-rows 50000`: 916,889 hit rows across 318 sources,
146 populated source/IO groups, and 85,200 segments completed in approximately
8.2 seconds at 225.8 MiB peak RSS on the local machine. Two overview PDFs were
produced, each with two pages. This is not a production-campaign memory estimate.
All 383,086 per-source pixel rows, 146 segment-count rows, and 15,359 pooled
pixel-comparison rows matched the prior audit exactly. Regression differences
were floating-point rounding (largest residual-RMS difference about 4e-7 cm).
Approximate quantiles/scatters need not be identical when chunking changes.
