# PRC8 FSD Cube paired selection pilot

## What changes

[PR 253](https://github.com/DUNE/ndlar_flow/pull/253) merged as
`f94be5249794725847d99b15bf06883bf082c3a3`. The comparison uses the
[pinned selector](https://github.com/DUNE/ndlar_flow/blob/b6e4d7785cdf8727835637cdfa766cb4d86c00af/src/proto_nd_flow/selection/RockMuon_selection.py)
and [YAML](https://github.com/DUNE/ndlar_flow/blob/b6e4d7785cdf8727835637cdfa766cb4d86c00af/yamls/proto_nd_flow/selections/RockMuonSelection.yaml)
as references for two existing FLOW criteria. This is a controlled comparison,
not the full upstream rock-muon selection.

| Preset | Length > 29 cm | Final quality |
|---|---|---|
| A (default) | Legacy | Standardized PC1 variance fraction > 0.973 |
| B | FLOW diameter | Standardized PC1 variance fraction > 0.973 |
| C | Legacy | Physical mean distance ≤ 1.5 cm |
| D | FLOW diameter | Physical mean distance ≤ 1.5 cm |

All presets keep calibrated prompt hits, legacy trigger handling (inclusive for FSD),
DBSCAN (9.3 cm, one sample), ≥90 hits, physical relative spread
sqrt((λ2+λ3)/λ1) ≤ 0.07, distance to initial axis <1.116 cm and ≥90 remaining
hits. No merging or face requirement. Downstream 3 cm segmentation is unchanged.

Legacy length uses the first hits at the FLOW z extrema, falling back to y then x
for constant coordinates. FLOW uses the farthest hit pair in physical space.
Above 1000 hits the code tries sorted convex hull vertices and falls back to all
hits for degenerate hulls. Blocked Euclidean distances preserve first-pair tie
order. Upstream uses ≥ at its length threshold. All pilot thresholds use strict >.
B/D write the diameter endpoints and corresponding endpoint-line hit projections.
All angular comparisons use physical PCA, independent of endpoint order.

## Local staging and publication

Run in the local repository on `fsdcube-charge-splitting`. The explicit path list
also limits the commit if unrelated work is already staged.

```bash
cd /Users/casey/MessierLab/dune-nd-mip-calib
git status -sb
files=(selection_presets.py track_selection_fsd.py track_output_hdf5.py batch_track_selection.py merge_track_outputs.py analysis/selection_pilot.py analysis/selection_validation.py tests/test_selection_presets.py docs/selection-validation.md)
git add -- "${files[@]}"
git diff --cached --check -- "${files[@]}"
git diff --cached --stat -- "${files[@]}"
git commit --only -m "Compare paired FSD length and straightness selections and retain rejected candidates" -- "${files[@]}"
git push origin fsdcube-charge-splitting
```

## Fresh NERSC Bash terminal

Use a compute allocation for reconstruction. Run blocks in order and stop on any
failure. Keep the printed RUN path for reconnecting. Use a new directory for a
new experiment. No production selections are modified.

```bash
WORK=/global/cfs/cdirs/dune/users/cborden
cd "$WORK/dune-nd-mip-calib"
git status -sb
git fetch origin
git switch fsdcube-charge-splitting
git pull --ff-only origin fsdcube-charge-splitting
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /global/common/software/dune/efield2_rcmanduj/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset FSD_ANALYSIS_ROOT
BASE=/pscratch/sd/c/cborden
NAME=FSDCubeMuons_PRC8_ADCbusy8_FFE_b10000_4500_v1
REF="$WORK/muon-skim-jobs/$NAME"
SEG="$BASE/fsdcube/dqdx-matched-prc-adcbusy8.BhDjGX/prc8/segments.hdf5"
DATA="$BASE/fsdcube/reflow-v3-feb2026-gt29cm/prc8/tracks.hdf5"
MC="$BASE/fsd-muon-production/campaigns/$NAME/tracks/$NAME.tracks.hdf5"
RUN=$(mktemp -d "$BASE/prc8-paired.XXXXXXXX")
echo "$RUN"
export MPLCONFIGDIR="$RUN/matplotlib"
git rev-parse HEAD > "$RUN/revision.txt"
python -c 'import h5flow, h5py, scipy, sklearn, matplotlib, plotly'
```

### Resolve inputs and freeze the pilot

Verify both original selection identities against the matched segment file with
the original angular analysis reader. The merged per-source metadata determines
the list, including inputs with zero accepted tracks. The README points to
`Feb2026/cold/scan/lt_prc8`. Check the printed paths against that directory.
The sibling ND_Production run-muon-skim campaign.py tracks_stage uses the flow
field of files.json. Its prepare_replay.py expects 265 new files, no pilot parts
and 4714 accepted tracks for this reference. Check summary.json for those values.

```bash
python - "$SEG" "$DATA" "$MC" <<'PY'
from argparse import Namespace
from analysis.track_angles import selections
from analysis.io import file_identity
import sys
matched = selections(Namespace(segments=sys.argv[1], data_selection=None, mc_selection=None))
print(matched)
if matched != dict(data=file_identity(sys.argv[2]), mc=file_identity(sys.argv[3])):
    raise ValueError('Selection paths disagree with matched segments')
PY
cat "$REF/summary.json"
python -m analysis.selection_pilot "$DATA" "$RUN/data" --target 2500
python -m analysis.selection_pilot "$MC" "$RUN/mc" --target 2500 --ledger "$REF/files.json"
wc -l "$RUN"/{data,mc}/inputs.txt
head -3 "$RUN"/{data,mc}/inputs.txt
```

Each pilot.json ranks all source paths by a fixed SHA-256 hash. The prefix size
is ceil(target × files / original accepted tracks), at least four and capped at
the available files. This estimates 2500 baseline tracks per sample (141 MC files
if the reference matches), without sampling on angle or selecting productive
files. All events in each chosen file are used. The tool verifies the full MC
ledger set and checks chosen input paths, sizes, mtimes and required datasets.
Investigate missing, moved or changed sources before proceeding. Avoid swapping
in a directory glob. For sparse angular bins, repeat in a fresh RUN with a larger
target such as 5000. The original pilot is a prefix of the expanded list.

### Reconstruct once per sample and merge

```bash
python batch_track_selection.py --input-list "$RUN/data/inputs.txt" --preset A --min-length-cm 29 --output-dir "$RUN/data/parts" --merged-output "$RUN/data/A.hdf5"
python batch_track_selection.py --input-list "$RUN/mc/inputs.txt" --preset A --min-length-cm 29 --output-dir "$RUN/mc/parts" --merged-output "$RUN/mc/A.hdf5"
```

For interruption recovery add `--resume` to the same command with the same RUN.
Check parts/batch_manifest.json and the corresponding log on failure. The merged
A file contains the normal A track population plus paired A–D decisions. To
materialize separate downstream event/hit files for other presets, optionally run
the following extra passes. Skip these for the angular campaign.

```bash
for sample in data mc; do
  for preset in B C D; do
    python batch_track_selection.py --input-list "$RUN/$sample/inputs.txt" --preset "$preset" --min-length-cm 29 --output-dir "$RUN/$sample/$preset-parts" --merged-output "$RUN/$sample/$preset.hdf5" || break 2
  done
done
```

### Produce the comparison

```bash
python -m analysis.selection_validation "$RUN/data/A.hdf5" "$RUN/data/plots" --sample data --pilot "$RUN/data/pilot.json"
python -m analysis.selection_validation "$RUN/mc/A.hdf5" "$RUN/mc/plots" --sample mc --pilot "$RUN/mc/pilot.json"
for sample in data mc; do
  cat "$RUN/$sample/plots/cutflow.csv"
  grep -E '^(85,95|89,91),' "$RUN/$sample/plots/slices.csv"
done
```

The pilot check compares merged A against the original source-by-source track
counts, event rows, selected hit counts, lengths and endpoints. A mismatch
requires checking input identities, code and environment before attributing
differences to the new cuts. For another render, give a fresh plot directory.
The analysis streams 16,384 rows at a time, writes separate PDFs, dense 1D bins.csv,
sparse nonzero maps.csv, slices.csv, cutflow.csv and manifest.json.

## Definitions and reading order

* `candidates/data` is keyed by file_id (see sources/<id>/metadata), source_event_row
  and DBSCAN cluster_id. It starts at 90 raw hits. pass_spread gates n_clean and
  pass_clean gates all final measurements and decisions. Ignore zero placeholders
  before their gate. Columns and rows count distinct cleaned FLOW z and y centers.
  Spans and axes are in FLOW xyz order. The two qualities are PC1 explained variance
  fractions. Projected length is the range along the refitted physical axis.
  Mean distance averages Euclidean perpendicular residuals to that axis.
* Start with cutflow.csv at 29 cm. Compare the two independent cut counts with
  accepted counts. Check distance_rejected and max_mean_cm. In exact arithmetic
  refitting PCA minimizes squared perpendicular residuals. Its RMS cannot exceed
  the RMS around the initial line on those same retained hits, which is below
  1.116 cm. Mean distance cannot exceed RMS. Expect zero failures at 1.5 cm.
* Check azimuth_zoom.pdf, efficiency_zoom.pdf and slices.csv. The final denominator
  is all cleaned candidates in each refitted azimuth bin. A→B and C→D isolate
  length. A→C and B→D isolate quality. A recovery only with D suggests overlapping
  failures. Compare 85–95° with 75–85° and 95–105°. Inspect actual denominators
  before interpreting narrow 89–91° bins. Slices are lower-inclusive, upper-exclusive.
* Inspect ratio_flow.pdf, ratio_projected.pdf, columns.pdf, length_85_95.pdf
  and its neighbors, quality.pdf, distance.pdf and quality_distance_85_95.pdf.
  Look for falling length ratios at low column occupancy or declining standardized
  quality at small physical residuals. threshold_A through threshold_D repeat
  strict 20, 25, 27 and 29 cm cuts without reconstruction.
* If D still has a dip, compare early_zoom.pdf (cumulative efficiencies relative
  to raw ≥90 clusters, using initial angles throughout), joint_pre.pdf with
  joint_A through joint_D and polar.pdf. A deficit already in the raw denominator
  cannot distinguish clustering, hit count, geometry and flux. This pilot does
  not estimate efficiency relative to all incident muons.
* FLOW x is drift, z is pixel x and y is pixel y. Azimuth is atan2(y,z) modulo
  180° and polar angle folds the drift sign. Undefined azimuths remain in totals
  and polar plots. See manifest.json for their count. Distribution panels show
  counts and fractions per displayed series, with full-range normalization
  retained in zooms. Efficiency panels divide by the indicated population in
  each bin. Empty denominators are NaN. Maps show absolute counts on a log scale.
