# Timing-reference comparison and drift-gap track flags

Run `python -m analysis.t0_comparison` with the segment table used for the original
five profiles. Defaults write PDFs, CSVs and a JSON manifest only. Neither the
selection nor the original segment file is modified. Use a new output directory.

```bash
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /global/common/software/dune/efield2_rcmanduj/
cd /global/cfs/cdirs/dune/users/cborden/dune-nd-mip-calib

SEG=/pscratch/sd/c/cborden/fsdcube/dqdx-matched-prc-adcbusy8.BhDjGX/prc8/segments.hdf5
OUT=/pscratch/sd/c/cborden/fsdcube/dqdx-drift-prc8-adcbusy8.0WtuWY
python -u -m analysis.t0_comparison \
  --segments "$SEG" --output-dir "$OUT/t0-comparison-v1" \
  --mc-time-origin first-charge --data-time-origin stored \
  --crossing-tolerance-cm 1 \
  --profile-range-ticks 0 5000 --bins 9 \
  --timing-range-ticks -1000 6000 --timing-bins 140 \
  --bootstrap-samples 1000 --bootstrap-seed 12345
```

## Matched EXT_TRIG profiles for ADC-busy-8

With the environment, checkout, `SEG` and `OUT` above, run the dedicated comparison
in a new output directory on a NERSC CPU node.

```bash
RUN="$OUT/ext-trig-profiles-$(date +%Y%m%d-%H%M%S)"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u -m analysis.ext_trig_profiles \
  --segments "$SEG" --output-dir "$RUN"
python -m json.tool "$RUN/manifest.json"
```

Both samples require the saved FLOW t0 type named EXT_TRIG in the source's
`combined/t0/type_lookup`. Event, t0 and external-trigger records are joined by
`(file_id, source_event_row)`. The run checks the event trigger multiplicity and
uses every associated IO group. It unwraps trigger and hit times about event
`ts_start` with the source clock's nearest-period convention (events must fit
within half a rollover of their start). The earliest trigger minus two CRS
ticks defines the common reference. The run checks NONE t0 against event start,
the triggered stored t0 against this reference, and every saved triggered hit's
stored drift against its reference-relative timestamp. A failed check marks
the manifest failed. Use only complete runs.

`event_timing.csv` gives one row per triggered event with observed offsets and
maximum absolute hit residuals in ticks. The manifest records source clocks,
event counts by type, selected triggered tracks, and unique events and tracks
with segments before and after the drift range cut. It reports included,
below-range and above-range segments. Default edges divide [0, 5000] ticks
into nine bins, with the final upper edge included.

Original selection files and segmentation settings supply the deterministic
membership replay. The code checks member counts and summed charge, then compares
the full rebuilt segment table field by field to the original. The original table
stores segment summaries, so individual hit indices are recovered by replay.
Seven PDFs and the two sample profile CSVs use these fixed segments. The five
original profiles average segment values, including the per-segment Q/N ratio.
Within each segment, count hits by (io_group, io_channel, chip_id, channel_id).
Let M count addresses with at least two hits and H count all hits on those
addresses, including the first. Each address is counted anew in each segment.

- `multi_hit_pixels.pdf` shows sum(M) / segments, including segments with M=0.
- `hits_per_multi_hit_pixel.pdf` shows sum(H) / sum(M), pooling qualifying
  pixel-segment instances. Empty denominators give NaN. Wherever defined,
  mean repeats = mean M × (hits per multi-hit pixel − 1).

The CSVs include both means, their errors, and the totals
`multi_hit_pixel_instances`, `hits_on_multi_hit_pixels`, and
`tracks_with_multi_hit_pixels`. Each bootstrap draw recomputes the ratios.
Draws with no qualifying pixels are excluded only for the conditional mean.
Its contributing tracks must each have at least one qualifying pixel.
Rerun the EXT_TRIG command to generate the new columns from hit memberships.
Error columns give
one standard deviation over 1,000 whole-track bootstrap draws; bins with fewer
than two contributing tracks have undefined errors.

`segment_population.csv` retains one row per triggered segment before the range
cut, including drift time, group, segment median x/y/z and track/group angles.
Stored theta is measured from +y after orienting the PCA direction toward
decreasing y; phi is atan2(direction x, direction z) modulo 360 degrees. These
rows permit angle and position comparisons with the same segment weighting
as the profiles. Trigger selection alone leaves those populations unmatched.

## Distinguish the timing origins

`ts_start` is the saved event-builder start. It is not guaranteed to equal the
first saved charge hit. In the older local validation sample, the first saved
hit coincided with ts_start in the first 100 data events checked. In the MC file,
the earliest saved hit was later than ts_start in every event checked. Thus
subtracting MC's existing ts_start alone need not emulate a charge-defined data
origin. This must be checked in the current NERSC production.

`event_origins.csv` reports event ts_start, the earliest recorded charge-hit
offset, the earliest associated external-trigger offset and availability counts.
The first-charge reference uses **all saved event hits**, including hits rejected
from selected tracks; it does not use only the selected muon. These saved
calibrated hits may not include every raw packet used to build the original
event. This is a controlled first-recorded-charge timing experiment, not an
exact reproduction of all event-building decisions.

## Five segment profiles

- `hits.pdf`, `distinct_pixels.pdf`, `repeat_hits.pdf`
- `segment_charge.pdf`, `charge_per_hit.pdf`

Default primary curves retain data's stored t_drift and use MC's earliest saved
event charge as t0. Additional lines show MC using event ts_start and its original
stored t_drift. Change `--mc-time-origin ts-start` for a literal ts_start primary
curve. `--data-time-origin ts-start` or `first-charge` also changes data's primary
reference; default `stored` preserves its small externally triggered component.

Reconstructed segment memberships are verified against the supplied original
segment table. Only the histogram drift coordinate changes: compute hit timing
relative to the chosen event origin, then take the median over each original
segment's hits. Charge, positions, geometry cuts, accepted tracks and segment
membership remain fixed. This isolates rebinning; it does not redo reconstruction
or undo any original t0-dependent selection/fiducial acceptance.

Data/MC primary and stored profiles plus ts_start profiles are exported as
`*_profiles.csv`, with segment/track counts and whole-track bootstrap errors.
Charge is stored Q in ke− with no new correction. Q/N is the segment-weighted
mean of the per-segment ratio. Histogram range exclusions are audited.

The command fails if original segmentation cannot be reproduced. For example,
the older local run-004 table differed by two data segments when rebuilt with
the current environment. The validation used a separate freshly built table;
the historical original was not overwritten. For such a failure on NERSC,
retain the failure manifest and use the matching segmentation environment or
rebuild the baseline and new analysis together; do not bypass verification.

## Crossing candidate flag

For each selected track within one IO group, before segment face cuts, calculate
`delta_x = max(x) - min(x)`. Read the physical gap in cm from each source's
`metadata/geometry_info/max_drift_distance`. The older FSD Cube selections store
47.75 cm, consistent with the simulation pixel-layout's 477.5 mm drift_length.
Do not replace it with the largest reconstructed x or the old 46.788 cm default.
Missing/non-scalar gaps require an explicit `--drift-length-cm` override.

Default flag: `delta_x >= gap - crossing_tolerance_cm` (default tolerance 1 cm).
The `overlong` column additionally marks `delta_x > gap + tolerance`. No upper
cut is implicit. Add `--max-overspan-cm 1` in a separate run to require a span
within 1 cm on both sides of the gap. Every valid track/IO group gets a row in
`crossing_flags.csv`, including rejected candidates, endpoint timing offsets,
hit count, span, source identity and external-trigger multiplicity. Invalid or
fewer-than-three-hit groups are counted in the manifest.

A constant t0 shift translates x and leaves delta_x invariant for a single
uniform drift region. The flag still depends on drift-velocity scale, recorded
endpoints, waveform delays, outliers, reconstruction and prior track selection.
It is a full-gap **candidate**, not proof of genuine physical face crossings.
IO groups must identify a single drift region for this command. Tracks spanning
several IO groups are treated separately rather than bridging unknown geometry.

## Crossing-track timing plots

For each flagged track/IO group, let t_i be its hit timestamps unwrapped relative
to event ts_start using the source rollover period. All subtractions use integer
arithmetic first where possible. Events must be shorter than half that period;
no multiple-rollover ambiguity is inferred.

Five references are retained:

1. `start`: hit timestamp minus saved event ts_start.
2. `first_charge`: hit timestamp minus the earliest saved charge hit in the event.
3. `anode`: hit timestamp minus the earliest selected hit on that crossing
   candidate. This estimates the readout time at the anode end; it is not a
   fitted/extrapolated physical crossing time. Missing endpoint charge and
   threshold/integration delays can bias it. It need not equal event ts_start.
4. `external`: hit timestamp minus earliest associated event external trigger,
   unwrapped relative to ts_start. This uses the event's full trigger collection,
   consistent with an event-wide origin; multiple triggers are counted in CSV.
5. `external_flow`: hit timestamp minus (external trigger minus 2 ticks), matching
   the previously inspected FLOW convention. Override the 2 with
   `--ext-trig-offset-ticks`; raw `external` is never changed by that option.

`data_timing_all.pdf` and `mc_timing_all.pdf` compare available references.
`*_timing_common.pdf` restrict every reference to the same externally triggered
crossing candidates. There is no invented external origin for events without
one. `data_mc_timing_<reference>.pdf` overlays the samples for each reference.
`*_timing_all.csv` and `*_timing_common.csv` hold raw bin counts. Timing PDFs are
hit-weighted, normalized by **all eligible hits**, including those outside the
plot range; under/overflow counts are in the manifest. No histogram error bars
are assigned. Reference offsets per crossing track are plotted in `t0_offsets.pdf`
and exported in `t0_offsets.csv`; individual offsets are in crossing_flags.csv.
Empty populations are explicitly identified. Geometry/clocks, source hashes,
input identities, counts and definitions are retained in manifest.json.

A default paired run writes 15 PDFs (five profiles, four within-sample timing
comparisons, five data/MC timing comparisons, and the origin-offset plot).

## Regenerate labels and captions from existing CSVs

No HDF5 inputs, segmentation, event scans, or bootstraps are needed:

```bash
python -u -m analysis.t0_plots \
  --from-csv "$OUT/t0-comparison-v1" \
  --output-dir "$OUT/t0-comparison-v1-relabeled"
```

The source directory must contain the complete original `manifest.json`,
`*_profiles.csv`, `*_timing_all.csv`, `*_timing_common.csv`, and `t0_offsets.csv`.
Use a new output directory. This writes the same 15 PDFs for a paired run plus
`plot_manifest.json` identifying the source manifest, CSVs, and plotting code.
It preserves CSV binning, means, error bars and normalization, including eligible
hits/track groups outside the displayed range. It never modifies the source
CSVs/PDFs. Normal analysis runs use this same renderer automatically.

Legends identify each reference explicitly: FLOW event-start/external-trigger
references, saved event `ts_start`, earliest recorded event charge, earliest
crossing-track hit, and raw/corrected data or simulated external triggers.
The correction in `external_flow` labels follows the saved configurable offset;
the original FLOW MC label describes the previously inspected two-tick convention,
which is independent of that plotting-comparison option. The earliest track hit
is explicitly described as an anode-time proxy, not a fitted geometric crossing.
Offset legends correctly count track/IO groups.

Profile captions use Matplotlib MathText (no external LaTeX installation), with
`median(hit timestamps in segment) - selected event t0`, the requested warning
that non-EXT_TRIG references do not represent true drift time, and approximately
0.85% EXT_TRIG / 99.15% event-start data references. These are the user-reported
**event fractions for the current data sample**, not fractions inferred from
profile CSVs or segment weights; they must be revised for a different sample.
The EXT_TRIG distinction is not a guarantee that trigger timing has zero offset
or detector readout bias. Brief definitions of the legend references appear below
the drift-coordinate caption. Crossing histograms and origin-offset plots have
separate captions appropriate to their hit-level and timestamp-difference axes.
