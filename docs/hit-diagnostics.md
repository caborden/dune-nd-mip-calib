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

## Geometry-controlled follow-ups

Add `--followup-plots` to the same command and use a new output directory.
Four multipage PDFs and three CSVs appear in `followups/`. No PNG, NPZ, or
per-drift-bin 2D figures are added. Existing nine PDFs are also produced.

- `geometry_profiles.pdf`: hit/pixel/repeat/charge profiles and dx/track-group
  length distributions, inclusive and in joint angle/azimuth/position bins.
- `pixel_charge_and_partition.pdf`: charge and hits per occupied segment-pixel;
  first/later hit charge and counts per segment, and pooled later fractions.
- `timing_profiles.pdf`: multi-hit segment-pixel time span and consecutive-pair
  fractions below/above `--short-delta-ticks` (default 40; equality is short).
- `multiplicity_at_fixed_pixel_charge.pdf`: hits per occupied segment-pixel at
  similar summed pixel charge, in drift slices and the same geometry bins.

`profiles.csv` stores all sums, denominators, counts, and means;
`conditional_pixels.csv` stores charge-conditioned sums/counts;
`geometry_histograms.csv` stores dx and length histogram counts. The manifest
records definitions, audits and PDF page counts. These follow-up profiles are
**descriptive means without uncertainty estimates**; the existing inclusive
profiles retain their whole-track bootstrap uncertainties.

Defaults assume the FSD Cube selection coordinate system: x is drift, y and z
are transverse. The track direction is physical PCA of the selected, fiducialized
track/readout group. Polar angle to the drift axis is folded to 0–90 degrees;
transverse azimuth is modulo 180 degrees. Default bins are polar [0,30,60,90],
azimuth [0,90,180], y [0,14.694,29.388] cm and z [0,23.808,47.616] cm. Position
bins use each segment's median transverse coordinates, not an extrapolated
track intercept. Override with `--drift-axis`, `--angle-edges`, `--azimuth-edges`,
`--position-u-edges`, `--position-v-edges`. The two transverse axes follow xyz
order after removing the drift axis. Confirm these ranges for other geometries.

Both samples must have at least `--min-cell-segments` entries (default 30) in a
bin for it to be drawn. Charge-conditioned panels apply this count threshold to
occupied pixels instead. CSVs retain bins below the threshold. Matching means
common joint bins, not exact matching/reweighting within bins; test finer bins
where statistics allow. Sparse cells produce fewer pages. A PDF states when no
common bins pass. Inclusive follow-ups include only the configured geometry
range; the original nine profiles still use their original populations.

First means earliest timestamp **within each segment-pixel**, not first in the
whole event. Later includes every remaining hit. Pixel charge and multiplicity
are likewise segment-scoped. Inclusive segment boundaries retain their original
sharing of hits. This differs from the existing timing slice plots, which form
pairs on the union of accepted segment hits. Time spans and pairs use exact
integer subtraction where available and no inferred rollover correction.
Segments with invalid timing are excluded from timing/first-later statistics.
The dx histogram range is 0–10 cm and length is 0–150 cm. Length is the physical
PCA span of the filtered track/group before segmentation, counted once per
geometry cell touched by that group; length samples can overlap across cells.

## Timing provenance and a geometry cross-check

Inspection on 2026-12-07 of the older local selection files found:

- `mc-FSDCubeSim_v1_prc256`: all 85 stored event t0 rows have type EXT_TRIG;
  t0 equals the earliest associated external-trigger timestamp minus two ticks.
- `data-Reflow_FSDCube_v3.binary-cosmics-2026_02`: 4,495 NONE and 5 EXT_TRIG rows;
  all NONE rows have t0 equal to the event ts_start. No LIGHT_MATCHED rows.
- In the first 10,000 stored hits checked per file, ts_pps - t0 - t_drift is zero.

These results do not authenticate the newer NERSC matched-prc/ADC-busy-8 samples.
Use events/t0, events/ext_trigs and sources/*/metadata/combined/t0 in those
selections to check the actual mixture. Selection writing copies these records
and the original calibrated-hit fields; it does not recompute t_drift.

Relevant local larnd-sim code: cli/simulate_pixels.py initializes deposition t0
from the input segments (legacy t -> t0), generates event clock offsets, and
calls fee.export_timestamp_trigger_to_hdf5. larndsim/drifting.py computes truth
arrival time as distance/v_drift + deposition t0. larndsim/fee.py converts the
ADC capture times and event offsets into packet timestamps, including the
hold/reset/busy response. These are different concepts from reconstructed t0.

The public DUNE ndlar_flow develop proto_nd_flow implementation is a reference,
not a verified checkout of the FSD Cube production:
https://github.com/DUNE/ndlar_flow/blob/develop/src/proto_nd_flow/reco/combined/t0_reco.py
https://github.com/DUNE/ndlar_flow/blob/develop/src/proto_nd_flow/reco/charge/calib_prompt_hits.py
It implements EXT_TRIG=min(trigger ts)-2, NONE=event ts_start, and optional
LIGHT_MATCHED timing. CalibHitBuilder subtracts event t0 from raw-hit ts_pps,
handles clock rollover and derives x from this time and the drift velocity.

A proposed geometry comparison is NOT yet an implemented output:

1. Start from unfiducialized selected track hits, not segments with face margins
   removed. Fit the transverse y-z projection. Require a straight, isolated,
   full-gap candidate with endpoints away from transverse side walls. The stored
   a2a flag tests reconstructed x endpoints and is only a biased candidate seed.
2. Under the explicit assumption that the two physical endpoints lie on anode
   and cathode, let u be distance along the fitted transverse line and u_A,u_C
   the endpoint coordinates. Infer d_geo=L*(u-u_A)/(u_C-u_A), then
   t_geo_ticks=d_geo/(v_drift_cm_per_us*crs_tick_us). Require sufficient projected
   length; tracks nearly parallel to drift make this estimate ill-conditioned.
3. Compare stored t_drift to t_geo and plot the residual versus t_geo, angle,
   charge, multiplicity and t0 type. Fit ts_pps versus u and extrapolate endpoint
   timestamps: t0_A=ts(u_A)-delta_electronics; t0_C=ts(u_C)-L/v_drift-delta_electronics
   in consistent units. Compare both to stored t0 and to one another.
4. Validate endpoint choices and face-crossing selection in MC truth using the
   original FLOW/larnd backtracking. Truth links are not fully retained in the
   current selection file. Account for waveform/threshold delay and incomplete
   endpoints; repeating the estimate with plausible endpoint definitions gives
   a systematic variation, not an independently measured position.

Do not use the saved x coordinate divided by v_drift as an independent geometry
clock: x already comes from t_drift. A constant residual can indicate a t0 or
readout-delay offset, a slope a velocity/endpoint-scale error, and nonlinear
structure charge-dependent response or a failed straight-track/full-gap
assumption. This proposed method is independent of the absolute event t0 but
conditional on genuine face crossings; without external tracking or truth, the
crossing classification itself is not fully independent.
