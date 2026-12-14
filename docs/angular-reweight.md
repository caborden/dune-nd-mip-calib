# Angular reweighting of EXT_TRIG drift profiles

Run from the repository with the analysis environment active and a fresh directory.

```bash
python -u -m analysis.angular_reweight --segments "$SEG" --output-dir "$RUN" \
  --label 'PRC8 data / PRC8 MC (ADC busy 8)' --angle-step 10 --min-mc-tracks 5
```

The paired segments file must point to the original merged selections. The same
timing checks as ext_trig_profiles require saved EXT_TRIG and the earliest
associated trigger minus two ticks. Only triggered events are replayed to
recover full-address pixel counts. Their segments are verified against the
original table. This comparison assumes 0.1 μs ticks and keeps median times
from 0 to 5000 ticks inclusive.

Each unique contributing (file_id, source_event_row, track_id) contributes one
physical PCA direction to the angular fit. The detector drift z angle and
pixel-plane azimuth follow track_angles.py (FLOW x drift, azimuth from FLOW z
toward FLOW y modulo 180 degrees). Use the same fitted weights at every drift
time. Each supported MC track receives the ratio of data to MC track fractions
in its angular cell, both normalized over supported cells. All its segments
inherit that weight. Cells with undefined azimuth, zero data or fewer than
--min-mc-tracks MC tracks receive zero weight. No extrapolation or clipping.

The five profile PDFs show full data, full MC, and weighted MC on supported
cells. Read shared_data_profiles.csv and shared_mc_profiles.csv to distinguish
the effect of removing unsupported cells from the effect of changing weights.
profile_differences.csv gives paired differences and standard errors. The
profile errors use independent exponential track multipliers in each sample
(1000 draws by default), refitting the ratios with fixed nominal support.
The uncertainty excludes changes in the support decision. Errors are undefined
for fewer than two contributing tracks. Effective tracks use the squared sum
of per-track segment weights divided by their sum of squares.

dqdx_mosaic.pdf uses ten 50 μs panels and 100 bins from 0 to 90 ke−/cm.
Every curve is normalized over displayed segments within its own panel.
The weighted legend reports summed weights. dqdx_mosaic.csv includes shared-cell
controls. No added lifetime correction or spectral fit is applied.

Check manifest.json for shared track and segment coverage, effective MC tracks
and maximum weight. angular_weights.csv records the actual contributing
populations, which can differ strongly from the inclusive selection. Repeat
with --angle-step 15 or 30 in a separate directory to assess sensitivity.
Matching directions globally does not guarantee matching within each time bin.
