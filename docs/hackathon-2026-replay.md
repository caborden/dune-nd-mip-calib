# FSD Cube PRC8 simulator regression

Replay all 265 saved skims from the six originals. The reference yielded 4,714 tracks. Finish the same exposure even if the new selection crosses 4,500 early or ends below it.

## Commit and push locally

Run each block from the indicated repository. Review the staged diff before committing, particularly if you already have staged work.

```bash
cd /Users/casey/MessierLab/ND_Production
git status -sb                         # feature/muon-skim
git add run-muon-skim/{campaign.py,prepare_replay.py,setup_hackathon.sh,tests/test_replay.py}
git diff --cached --stat
git commit -m "Replay frozen FSD Cube skims with the pinned hackathon simulator"
git push origin feature/muon-skim

cd /Users/casey/MessierLab/dune-nd-mip-calib
git status -sb                         # fsdcube-charge-splitting
git add analysis/{compare_dqdx,dqdx_drift_mosaic,hit_time_difference,simulator_regression}.py \
    data_quality/run.py tests/test_simulator_regression.py docs/hackathon-2026-replay.md
git diff --cached --stat
git commit -m "Compare paired FSD Cube simulator campaigns and raw yields"
git push origin fsdcube-charge-splitting
```

## Prepare from a fresh Perlmutter bash terminal

```bash
export WORK=/global/cfs/cdirs/dune/users/cborden
module load python
source "$WORK/muon-skim-jobs/environment.sh"
export WORK=/global/cfs/cdirs/dune/users/cborden
export REF="$WORK/muon-skim-jobs/FSDCubeMuons_PRC8_ADCbusy8_FFE_b10000_4500_v1"
export NAME=FSDCubeMuons_hackathon48c058f_PRC8_ADCbusy8_FFE_b10000_4500_v1
export RUN="$WORK/muon-skim-jobs/$NAME"
export PROD="$WORK/ND_Production-hackathon-replay"
export ANA="$WORK/dune-nd-mip-calib"
export CTRL="$WORK/skim.venv/bin/python"
: "${GPU_ACCOUNT:?GPU_ACCOUNT must come from the campaign environment.sh}"

# First setup only. Keep the reference production checkout in place.
git clone --branch feature/muon-skim https://github.com/caborden/ND_Production.git "$PROD"
git -C "$ANA" status -sb
git -C "$ANA" switch fsdcube-charge-splitting
git -C "$ANA" pull --ff-only origin fsdcube-charge-splitting
cat "$REF/summary.json"
bash "$PROD/run-muon-skim/setup_hackathon.sh"
"$CTRL" "$PROD/run-muon-skim/prepare_replay.py" \
    --reference "$REF" --name "$NAME" --gpu-account "$GPU_ACCOUNT"
```

Setup uses the reference Python to create a separate venv, installs the reference's local dependencies into it, checks visible runtime package versions, and installs the pinned simulator editable. Pip needs access to the distributions or source URLs in the exported requirements. Inherited module packages follow the reference venv's system-site-packages setting. The venv contains the dependency and version records. If a frozen local package URL has expired, recover that same artifact from the reference installation records before retrying the install in the new venv.

Preparation reads the frozen launcher, campaign checksum, overrides, selector hashes, skim manifests, and GPU receipts. Each input must match the path, size and mtime recorded when the reference simulator consumed it. The saved receipts did not contain skim-content hashes. The new campaign snapshots the reference stage code, recreates only the downstream outputs, and records the explicit seed for every input. The old and new FLOW jobs use the same executable and workflows. Selection uses the archived FSD code and strict length >29 cm.

```bash
cat "$RUN/replay.json"
diff -u "$REF/detector-prc8.yaml" "$RUN/detector.yaml"
diff -u "$REF/simulation-ffe.yaml" "$RUN/simulation.yaml" || true
"$CTRL" - "$RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
cfg = json.loads((root/'campaign.json').read_text())
rows = json.loads((root/'files.json').read_text())
print(cfg['repos'], cfg['larnd_command'], cfg['larnd_overrides'])
print(len(rows), 'paired skims;', len({r['seed'] for r in rows}), 'distinct seeds')
print('first', rows[0], '\nlast', rows[-1])
PY
```

The pinned endpoints are `44c546613f5bd9e9c667a160884c06cc9b1a9dbe` and `48c058f7e879d41930018d47eb7dadf2594e82c6`. FLOW stays at `916fb2e1f023f95206632f4a839ab923c6561751`. The detector override is copied byte for byte. The FFE simulation override retains the old settings and explicitly maps exponential cosmic event spacing to the new reader's keys `non_beam_fixed_time`, `non_beam_fixed_period` and `non_beam_fixed_offset` (normally false, 100000 μs and 0 μs). The Cube uses `cosmic_sim_FFE.yaml`. The branch's edited `cosmic_sim.yaml` is a different preset.

The branch loads the response in float32, changes the pixel-to-segment association and charge response code, and splits electronics processing into noise generation, charge integration, ADC window discovery and digitization. The new integration kernel allows pre-reset current into its convolution window. The old kernel truncated that window at the last ADC reset. This gives a concrete reason to examine close two-hit pairs and charge per hit. Random draws and rounding can also differ for identical integer seeds. Its additional pixel × time × track GPU buffer can change peak memory. A GPU out-of-memory failure at batch size 10,000 should be recorded with its input and seed before interpreting yields. Changing the batch size would constitute a separate campaign. [Pinned simulator diff](https://github.com/DUNE/larnd-sim/compare/44c546613f5bd9e9c667a160884c06cc9b1a9dbe..48c058f7e879d41930018d47eb7dadf2594e82c6)

## Launch, monitor and recover

```bash
"$CTRL" "$RUN/campaign.py" submit "$RUN/campaign.json"
cat "$RUN/submission.json"
squeue -u "$USER"
ids=$("$CTRL" -c 'import json,sys; print(",".join(j["id"] for j in json.load(open(sys.argv[1]))["attempts"][-1]["jobs"]))' "$RUN/submission.json")
sacct -j "$ids" --format=JobID,JobName%48,State,ExitCode,Elapsed,MaxRSS
ls -lt "$RUN/logs" | head
cat "$RUN/summary.json"        # available after the validated merge
```

The dependency chain is GPU array → FLOW array → CPU selection and merge. The first array is held during registration. A failed array blocks the dependent stages. Read the per-file log and Slurm task output for the failed stage. After the cause is resolved and all jobs in the previous attempt have terminated, the following command reuses completed outputs with valid receipts.

```bash
"$CTRL" "$RUN/campaign.py" submit "$RUN/campaign.json" --retry
```

## Analyze the completed pair

From the same environment (or restore WORK, REF, NAME, RUN and ANA as above), submit the comparison to a CPU node. The analysis accepts a fresh output directory for each execution.

```bash
export RESULT="$SCRATCH/fsd-muon-production/comparisons/${NAME}-v1"
mkdir -p "$(dirname "$RESULT")"
sbatch --account=dune --constraint=cpu --qos=regular --nodes=1 --ntasks=1 \
    --cpus-per-task=2 --time=08:00:00 --job-name=fsd-mc-regression \
    --output="$RUN/logs/analysis-%j.out" --export=ALL <<'JOB'
#!/bin/bash
set -eo pipefail
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /global/common/software/dune/efield2_rcmanduj/
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$ANA"
python -m analysis.simulator_regression --old "$REF" --new "$RUN" --output "$RESULT"
JOB
```

Read `$RESULT/yields.csv` for old, new and signed new-minus-old counts and `regression.json` for completion, settings and simulator commits. Counts include original files and scanned events, skim files/events and input energy-deposition segments, simulator packets, FLOW files/events/prompt hits, saved events/hits, selected tracks/hits, and analysis segments.

| Comparison | Product under RESULT |
| --- | --- |
| Overall dQ/dx, component MPV, full-convolution FWHM and FWHM/MPV | `comparisons/dqdx/analysis/overlay/dqdx_overlay/dqdx_prc_overlay.pdf` and adjacent run manifest |
| Mean selected recorded hits per 3 cm segment with track-bootstrap errors | `mean_hit_density.pdf`, `hit_density.json` |
| Selected-hit Q and occupied-pixel multiplicity per saved event | `charge.pdf`, `multiplicity.pdf`, `selected_hits.json` |
| Exactly-two-hit pixel time separation using all recorded hits in saved events | `comparisons/timing/analysis/overlay/hit_time_difference/hit_time_difference.pdf` |
| Ten drift-time slices, 0–500 μs | `mosaic/dqdx_drift_mosaic.pdf`, `mosaic/histograms.csv` |
| Inclusive prompt-hit occupancy, event hit count and total stored Q | `inclusive/report.html`, `inclusive/report.pdf`, `inclusive/summary.json` |

Both samples are processed by one analysis invocation using stored Q, 3 cm windows and steps, 100 bins spanning 0–90 ke−/cm, and a Moyal–Gaussian fit over 20–50 ke−/cm. Drift-density errors resample tracks within each sample (1,000 bootstrap replicates). They describe each curve individually. The mosaic converts stored ticks using each source's CRS clock. Inclusive FLOW plots use the complete per-campaign ledger before track selection.
