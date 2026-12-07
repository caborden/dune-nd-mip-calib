# Drift-dependent hit diagnostics

Run `python -m analysis.hit_diagnostics` against the **same `segments.hdf5` used
for hit density**. The analysis reopens its schema-2 selection inputs, repeats the
stored segmentation and geometry cuts, and verifies every reconstructed segment
against the original table before exporting plots. No new track selection or MC
production is needed. The original selection files must still exist.

## NERSC example

From the repository, activate the same analysis environment used for
`analysis.hit_density`, then run:

```bash
SEG=/pscratch/sd/c/cborden/fsdcube/dqdx-matched-prc-adcbusy8.BhDjGX/prc8/segments.hdf5
OUT=/pscratch/sd/c/cborden/fsdcube/dqdx-drift-prc8-adcbusy8.0WtuWY
python -u -m analysis.hit_diagnostics \
  --segments "$SEG" \
  --output-dir "$OUT/hit-diagnostics-v1" \
  --drift-bins 9 --drift-range-ticks 0 5000 \
  --time-field ts_pps \
  --max-delta-ticks 200 --hist-bins 80 \
  --hit-charge-range 0 100 --segment-charge-range 0 400 \
  --max-hits 60 \
  --bootstrap-samples 1000 --bootstrap-seed 12345
```

Use a new output directory for each run. Existing directories are refused.
This does more work than hit density: it streams the original hits, repeats PCA,
constructs pixel groups and writes a temporary segment table for verification.
Use an appropriate interactive compute allocation for the full sample. Memory
scales with tracks and drift bins, not all selected hits; temporary disk scales
with the rebuilt segment table plus copied provenance. Profile bootstrapping can
be disabled with `--bootstrap-samples 0` for a quick diagnostic run.

The input filenames, sizes and mtimes are verified. For relocated selection
files, use `--data-selection /new/path/selection.hdf5` and/or `--mc-selection ...`;
these must preserve the recorded size and mtime. Inputs that changed require
rebuilding segments through the existing workflow, not bypassing verification.

## Outputs and interpretation

PDF and CSV are written by default, along with the JSON provenance manifest.
The default produces nine PDFs (six profiles and three slice grids), no PNGs or
NPZs, and no per-drift-bin 2D figures. Use `--write-png`, `--write-npz`, and
`--plot-2d` to opt into those outputs independently. With nine drift bins,
`--plot-2d` adds eighteen figures. `--no-write-csv` disables CSV export; the
existing `--write-csv` flag remains accepted. Histogram CSVs, including 2D
counts, remain available without rendering the 2D figures.

- `hits`, `distinct_pixels`, `repeat_hits`: segment-weighted means versus median
  segment drift. Hits = distinct pixels + repeats, separately for every segment.
- `multi_hit_pixel_fraction`: pooled number of occupied segment-pixels with two
  or more hits divided by all occupied segment-pixels in each drift bin. This is
  not the mean of per-segment fractions and includes no zero-hit pixels.
- `segment_charge`: mean stored summed charge per segment.
- `charge_per_hit`: mean of each segment's Q/N, with equal weight per segment;
  it is not the charge-weighted or pooled-hit mean.
- `delta_drift_slices`: consecutive same-pixel time-separation distributions in
  drift slices. Inspect the leading edge, short-spacing population and tails.
- `q1_drift_slices`, `q2_drift_slices`: earlier/later charge distributions for the
  same pair population, including pairs outside the displayed delta range.
- With `--plot-2d`: `q2_delta_drift_00` through `08`: later-hit Q versus separation, data and MC
  side by side with a common color scale within each drift slice.
- With `--plot-2d`: `hits_charge_drift_00` through `08`: hits per segment versus stored segment Q,
  data and MC side by side with a common color scale within each slice.
- `data_profiles.csv`, `mc_profiles.csv`: means, bootstrap errors, segment and
  contributing-track counts. Other CSVs contain raw histogram bin counts and
  edges, including empty bins. Under/overflow combined counts are in the manifest.
- With `--write-npz`: `data.npz`, `mc.npz`: all histogram counts/edges, profile sums, means, errors,
  metric names and contributing-track counts, regardless of CSV flags.
- `manifest.json`: completion/failure status, exact definitions, original
  segmentation settings, input identities, tick period, source hashes and audits.

Charge is **stored Q in ke− with no additional correction**. This analysis cannot
certify that upstream calibration omitted lifetime corrections. Check the FLOW
production provenance before calling these quantities uncorrected collected
charge; a corrected-only Q field cannot reconstruct raw charge by itself.

Pixel identity is `(io_group, io_channel, chip_id, channel_id)`, scoped to the
source file, event and selected track. Invalid addresses fail instead of silently
merging. Only hits belonging to at least one accepted segment enter timing.
Consecutive pairs are formed once on their union within a track/readout group,
including pixels with more than two hits; pairs may cross segment boundaries.
Timing is therefore different from `analysis.hit_time_difference`, which uses
exactly-two-hit pixels across all saved event hits. Timing slices use the mean
of the two hit drift times; segment plots use the segment median.

Integer timestamps are subtracted exactly before conversion to floating point.
Equal timestamps retain input order. No rollover correction is inferred. A pixel
with any nonfinite timestamp is excluded from pairing, so it cannot create a
spurious adjacent pair. CRS tick periods must agree across input sources.

Original inclusive segment boundaries are preserved: a boundary hit may count
in two segments, but is not duplicated in the timing union. Empty/one-hit windows
and incomplete end windows remain absent as in the existing segmentation. The
plots describe selected recorded hits, not absolute detection efficiency.

Profile errors resample whole `(file_id, source_event_row, track_id)` clusters,
combining readout groups, and recompute ratios on each replica. Fewer than two
contributing tracks gives no error estimate. Histogram panels have no uncertainty
estimate and normalize to entries within each panel's plotted range; compare
manifest overflow counts before interpreting shapes. Enlarge ranges in a fresh
output directory if necessary; profile means do not use histogram-range cuts.
