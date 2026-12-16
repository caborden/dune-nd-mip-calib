# Where do the PRC8 muon endpoints disappear?

Use the existing 88 candidates from the extended residual study. This CPU-only
analysis reads the production files without generating new detector simulation,
FLOW jobs or selections. It replays DBSCAN and cleaning for the target events
to recover individual hit IDs, including hits on tracks rejected by A.

## NERSC walkthrough

From a fresh Bash terminal in a CPU allocation, after pushing the branch locally:

```bash
WORK=/global/cfs/cdirs/dune/users/cborden
cd "$WORK/dune-nd-mip-calib"
git fetch origin
git switch fsdcube-charge-splitting
git pull --ff-only origin fsdcube-charge-splitting
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /global/common/software/dune/efield2_rcmanduj/
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN=/pscratch/sd/c/cborden/prc8-paired.427A0oQn
REF="$WORK/muon-skim-jobs/FSDCubeMuons_PRC8_ADCbusy8_FFE_b10000_4500_v1"
OUT="$RUN/mc-endpoint-audit-v1"
export MPLCONFIGDIR="$RUN/matplotlib"
python -c 'import h5flow, h5py, sklearn, yaml, matplotlib'
ls -lh "$RUN/mc/A.hdf5" "$RUN/residuals-ends/"{manifest.json,mc_focus.csv} "$REF/files.json"
wc -l "$RUN/residuals-ends/mc_focus.csv"
```

Expect 89 lines including the header. Use the original NERSC files, since the
input identity checks include absolute paths, sizes and modification times.

```bash
HDF5_USE_FILE_LOCKING=FALSE python -m analysis.mc_endpoint_audit \
  --selection "$RUN/mc/A.hdf5" \
  --residuals "$RUN/residuals-ends" \
  --ledger "$REF/files.json" \
  --out "$OUT"
```

The program creates OUT and refuses to overwrite it. The manifest is written
last. After an interrupted run, keep the partial directory and choose a new OUT.
The ledger maps FLOW paths to translated skims and larnd files. The audit checks
both production receipts and uses the skim's embedded geometry provenance.
If the recorded YAML path is unavailable, supply an identical layout from the
pinned larnd checkout. This does not change branches in that checkout.

```bash
LARND=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["larnd"])' "$REF/campaign.json")
git -C "$LARND" show 44c546613f5bd9e9c667a160884c06cc9b1a9dbe:larndsim/pixel_layouts/multi_tile_layout-3.0.40_fsdcube.yaml > "$RUN/audit-layout.yaml"
```

Append `--layout "$RUN/audit-layout.yaml"` to the audit command with a fresh OUT.
The SHA-256 of the pinned layout is checked either way.

## Inspect results

```bash
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
m = json.loads((out/'manifest.json').read_text())
print({k:m[k] for k in ('n','failed_29','nonqualifying','low_share','inclusive_difference')})
PY
column -s, -t "$OUT/onset.csv"
grep -E '^(group|fail29),' "$OUT/summary.csv" | column -s, -t
column -s, -t "$OUT/translations.csv"
```

Expect 88 candidates, 47 failures and 41 passes. Look at changes_fail29.pdf
alongside changes_pass29.pdf and changes_all.pdf. Positive bars indicate inward
motion of the outermost occupied row. Negative bars are recoveries. Both are
averages across the whole indicated group. summary.csv gives the numbers of
candidates affected and gross row counts. changes.csv is signed per candidate.
onset.csv counts the first stage with at least two missing rows summed over both
ends and the first such stage with no later recovery below two. This is a useful
proxy for the 29 cm cut, not a substitute for the actual D_29 decision.

| Stage | Population |
|---|---|
| truth | Matched translated Geant4 muon segments clipped in 3D to the skim's active bounds |
| active | Clipped portions of the same segments present in larnd with pixel_plane 0 |
| larnd | LArPix-v3 data packets in the larnd file associated with that muon |
| flow_all | Corresponding muon-associated packets anywhere in FLOW |
| event | Associated packets in the raw event linked to this reconstructed event |
| prompt | Event calibrated prompt hits linked to associated packets |
| raw | Associated prompt hits belonging to the original DBSCAN cluster |
| clean | Associated cluster hits retained by the original cleaning radius |

Truth rows are intersected pixel-pitch slabs, not predicted readout pixels.
The active stage uses the stored plane assignment. segments.csv lists each
clipped segment, its original and clipped y endpoints, clipped length and the
midpoint test with the pinned 0.02 cm tolerance. Plane -1 denotes absence in
larnd. Compare absent_larnd, invalid_plane and invalid_outside in candidates.csv
before attributing any difference to midpoint rejection. The truth is deposited
path coverage, not an extrapolated muon line.

The pinned FLOW generator writes the packet fraction table in packet order.
The audit follows hit-to-packet references, scores muons by summed positive
segment fractions on unique cleaned-hit packets and requires a majority of
muon weight. It verifies the skim's packed segment IDs and resolves the original
trajectory through the per-event ID map. match_share uses all positive associated
weight as denominator, including nonmuons. Inspect low shares, multiple muons,
and matches that did not qualify the skim. The stored association lists are
finite and may omit weak contributions. Every packet with positive matched
contribution counts for row coverage. Secondary particles are not automatically
included. Compare clean_inclusive_lower/upper to clean_lower/upper before
attributing the inclusive selection deficit to the matched muon.

An active-to-larnd gap combines charge transport, response, thresholds, electronics
and backtracking effects. These files cannot isolate those effects individually.
A flow_all-to-event loss points to packets outside the selected event. Check
translations.csv for shift dependence with sample sizes in mind. The unit
of analysis is a candidate, so repeated truth muons can be identified by
file_id and file_traj_id in candidates.csv.
