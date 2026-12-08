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

## Extended timing and matched-geometry checks

Add `--extended-checks` to the coordinate-audit command to run checks 2–4 together:

```bash
python -u -m analysis.coordinate_audit \
  --segments "$SEG" --output-dir "$RUN" \
  --plot-sample 1000 --chunk-rows 50000 --pdf-pages-per-file 8 \
  --y-range 119 149 \
  --extended-checks \
  --check-angle-edges 0 30 60 90 \
  --check-y-edges 119 134 149 --check-z-edges 0 23.808 47.616
```

The global-y edges cover the measured 119.226–148.614 cm pixel-center range;
they are analysis bins, not inferred physical detector faces. `--y-range` changes
the audit's reference rectangle, not hit selections. The basic default reference
ranges remain unchanged so previous runs can be reproduced.

The basic audit now also writes `pixel_position_comparison.csv`. For each stable
pooled channel, it searches the opposite sample within the same IO group for
positions within `--pixel-tolerance-cm` in both y and z. Both directions are
written. A unique match is classified as `same_address` or `different_address`;
multiple candidates are `ambiguous_position`; absent stable candidates are
`no_stable_position_match`. Variable positions are flagged and excluded from
matching targets. This compares observed positions, not unobserved hardware, and
does not automatically relabel channels or transfer calibrations. Inspect both
directions to detect many-to-one mappings. IO groups must correspond physically.

Extended outputs are in `extended/`:

- `clock_geometry.csv`: per-source/IO tick duration, rollover, physical gap,
  native run electric-field metadata, measured x/time slope, inferred speed
  `abs(slope)/crs_ticks` [cm/us], fitted anode intercept, fit RMS and full-gap time
  `max_drift_distance/abs(slope)`. Any stored attributes named for drift velocity
  are included with metadata paths as JSON. Empty configured-velocity JSON means
  that those attributes were not saved; the inferred speed is not an independent
  measurement of the actual velocity or proof of the simulation's configuration.
- `timing_by_t0.pdf`, `timing_histograms.csv`, `timing_summary.csv`: selected-hit
  stored drift time, separated by the stored integer t0 type. The default
  histogram is -10,000 to 15,000 ticks, 250 bins. All finite hits contribute to
  denominators, including histogram under/overflow. Exact negative-time and
  beyond-full-gap counts, fractions, extrema and affected-event counts are
  reported regardless of display range. No timestamp is shifted or wrapped.
  Type meanings are copied per source in `t0_metadata.jsonl`; check these before
  interpreting an integer code. Events and t0 rows are joined by source/event
  identity using SQLite, not by row order. Duplicate t0 identities fail.
- `tail_examples.csv`: up to 20 first-encountered events per sample/type/tail
  category, with source identity, event start and stored t0, min/max time and
  tail-hit counts. These are debugging examples, not an unbiased sample.
- `segment_profiles.csv` and batched `segment_checks*.pdf`: the five profiles
  (hits, distinct pixels, repeats, stored charge, charge/hit) versus stored
  segment median time and reconstructed median anode distance. Distance is
  `median(fitted_anode_intercept - hit.x)` for the exact same segment hits.
  This retains t0 dependence and uses the sample's existing reconstruction scale.
  It is NOT an independent geometric drift estimate. Default profile ranges
  are 0–5000 ticks and 0–50 cm, nine bins each; under/overflow counts are in the
  manifest. Change with `--profile-time-range`, `--profile-distance-range`,
  `--profile-bins`. No recalibration, resegmentation, or charge correction is
  applied to the comparison.
- Profiles are inclusive and separately split into joint polar-angle/global-y/z
  bins. Polar angle is the unsigned PCA angle to x (0–90 degrees), using each
  filtered track/readout group. Position bins use saved segment y,z. Common bins
  control these observables coarsely; they do not imply exact distribution
  matching or reweighting. Inclusive profiles include segments outside position
  bins; exclusions from joint bins are counted. Means are descriptive, with no
  independent-hit errors. Plot points require `--check-min-segments` (default 30);
  CSVs retain all populated bins. Finite input ranges include the upper edge.
- `geometry_histograms.csv` and additional pages in `segment_checks*.pdf`:
  segment dx and PCA track/group length in the same geometry cells. Length is
  counted once per track/group per populated cell. Fractions use all entries;
  histogram totals and raw counts expose values outside the displayed ranges.
- `normalized_occupancy*.pdf`, `occupancy.csv`: y-z hit occupancy inclusive and
  in polar-angle slices, using filtered track/group hits from groups that produce
  accepted segments. Each hit is counted once in its group, not once per
  overlapping segment. Fractions use all such hits per sample/angle, including
  positions outside the map; CSV totals expose exclusions. Data/MC panels share
  a color scale. These are occupancy comparisons, not efficiency measurements.

The extended analysis uses the existing segmentation implementation to recover
pixel membership and verifies the rebuilt table against the original before
exporting segment profiles. A mismatch fails the audit; retain the failure
manifest and use the matching environment or rebuild baseline segments and
comparisons together. Never bypass this check. Input selections are unchanged.
Extended checks require a uniform negative x/time slope per source/IO group,
fit RMS <= 0.001 cm, positive source tick duration and physical gap, and one IO
group per accepted segment group. Unsupported geometry fails explicitly.

Working memory is bounded by hit chunks, an individual track/group, fixed-size
histograms, physical channel maps, small per-source fit metadata, and PDF batches.
Event/t0 joins and the temporary rebuilt segment table use disk. This takes
longer than the basic audit because hits are scanned again and segments rebuilt.
No campaign-sized track-bootstrap arrays are retained. PDFs and CSVs are the
numerical/plot outputs; no PNG or NPZ files are generated.

Extended-check validation: nine coordinate/timing tests passed, including
shuffled event/t0 identities, exact gap boundaries, physical-address permutation
and ambiguous matches. An end-to-end run on the older local selections completed
in approximately 32 seconds at 282 MiB peak RSS. Its 85,202 segments were freshly
built with the current environment and then independently rebuilt/verified by the
audit; the original older 85,200-row baseline was not overwritten. The generated
profile, timing and normalized-occupancy PDFs were visually checked. These are
local validation measurements, not estimates for the current NERSC campaign.
