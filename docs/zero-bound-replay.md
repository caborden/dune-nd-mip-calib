# Sample C and the three-way FSD Cube regression

A is the original 44c5466 campaign. B is the completed hackathon 48c058f campaign. C is a local child commit of 44c5466 on Perlmutter. The patch changes the convolution lower limit in the threshold scan and ADC hold loop. The finite lookback, ADC resets, PRC8, busy delay 8, FFE, 10,000-segment batch size, charge-only mode and strict >29 cm selection stay fixed. The new campaign uses A's 265 skims, seeds, frozen stage functions, detector and simulation files, selection code and FLOW installation.

## 1. Commit and push from your Mac

These commands target only the named files. Check the branch names and diffs before committing.

```bash
cd /Users/casey/MessierLab/ND_Production
git status -sb  # feature/muon-skim
files=(run-muon-skim/{prepare_replay.py,setup_hackathon.sh,zero-bound.patch,tests/test_replay.py})
git add -- "${files[@]}"
git diff --cached -- "${files[@]}"
git commit -m "Replay original Cube electronics with a zero convolution bound" -- "${files[@]}"
git push origin feature/muon-skim

cd /Users/casey/MessierLab/dune-nd-mip-calib
git status -sb  # fsdcube-charge-splitting
files=(analysis/{simulator_regression,dqdx_drift_mosaic,hit_time_difference}.py tests/test_simulator_regression.py docs/zero-bound-replay.md)
git add -- "${files[@]}"
git diff --cached -- "${files[@]}"
git commit -m "Compare original, hackathon and zero-bound Cube samples" -- "${files[@]}"
git push origin fsdcube-charge-splitting
```

## 2. Initialize a fresh Perlmutter Bash terminal

Repeat this block when reconnecting for monitoring or analysis.

```bash
module load python
source /global/cfs/cdirs/dune/users/cborden/muon-skim-jobs/environment.sh
export WORK=/global/cfs/cdirs/dune/users/cborden
export PROD="$WORK/ND_Production-hackathon-replay"
export ANA="$WORK/dune-nd-mip-calib"
export CTRL="$WORK/skim.venv/bin/python"
export REF="$WORK/muon-skim-jobs/FSDCubeMuons_PRC8_ADCbusy8_FFE_b10000_4500_v1"
export HACK="$WORK/muon-skim-jobs/FSDCubeMuons_hackathon48c058f_PRC8_ADCbusy8_FFE_b10000_4500_v1"
export NAME=FSDCubeMuons_44c5466_zeroBound_PRC8_ADCbusy8_FFE_b10000_4500_v1
export RUN="$WORK/muon-skim-jobs/$NAME"
export RESULT="$SCRATCH/fsd-muon-production/comparisons/${NAME}-ABC-v1"
cat "$REF/summary.json" "$HACK/summary.json"
```

## 3. Set up and prepare C once

The setup clones the existing A simulator into a separate directory, makes one local patch commit and installs it in a new venv. The local commit ID depends on commit time. The launcher verifies its parent, sole changed file, exact fee.py content and clean Git state. The setup uses the same dependency installation method as B. Keep the local clone and venv for retries.

```bash
(
  set -eo pipefail
  : "${GPU_ACCOUNT:?Check GPU_ACCOUNT in the campaign environment.sh}"
  git -C "$PROD" switch feature/muon-skim
  git -C "$PROD" pull --ff-only origin feature/muon-skim
  git -C "$ANA" switch fsdcube-charge-splitting
  git -C "$ANA" pull --ff-only origin fsdcube-charge-splitting
  bash "$PROD/run-muon-skim/setup_hackathon.sh" zero-bound
  "$CTRL" "$PROD/run-muon-skim/prepare_replay.py" --zero-bound \
      --reference "$REF" --name "$NAME" --gpu-account "$GPU_ACCOUNT"
  cmp "$REF/detector-prc8.yaml" "$RUN/detector.yaml"
  cmp "$REF/simulation-ffe.yaml" "$RUN/simulation.yaml"
  cat "$RUN/zero-bound.patch" "$RUN/replay.json"
)
```

Check that preparation reports 265 inputs, both comparisons succeed silently, and the only substitutions are `max(last_reset, floor(...))` → `max(0, floor(...))` at 621 and 655. The setup and preparation steps submit zero jobs.

## 4. Launch and monitor C

```bash
"$CTRL" "$RUN/campaign.py" submit "$RUN/campaign.json"
cat "$RUN/submission.json"
squeue -u "$USER"
ids=$("$CTRL" -c 'import json,sys; print(",".join(j["id"] for j in json.load(open(sys.argv[1]))["attempts"][-1]["jobs"]))' "$RUN/submission.json")
sacct -j "$ids" --format=JobID,JobName%48,State,ExitCode,Elapsed,MaxRSS
ls -lt "$RUN/logs" | head
cat "$RUN/summary.json"  # after the tracks job succeeds
```

The chain runs GPU simulation, FLOW, then selection and merge. For a failed attempt, inspect its logs and wait for every job in that attempt to terminate. After resolving the failure, use `"$CTRL" "$RUN/campaign.py" submit "$RUN/campaign.json" --retry` to reuse validated completed files.

## 5. Analyze A, B and C after the merge

The analysis reads all three campaigns' larnd and FLOW files, the original skim files and manifests, and the three merged selections. Use a new RESULT suffix for another analysis run.

```bash
mkdir -p "$(dirname "$RESULT")"
sbatch --account=dune --constraint=cpu --qos=regular --nodes=1 --ntasks=1 \
    --cpus-per-task=2 --time=08:00:00 --job-name=fsd-ABC \
    --output="$RUN/logs/analysis-%j.out" --export=ALL <<'JOB'
#!/bin/bash
set -eo pipefail
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /global/common/software/dune/efield2_rcmanduj/
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$ANA"
python -m analysis.simulator_regression --old "$REF" --new "$HACK" --patched "$RUN" --output "$RESULT"
cat "$RESULT/yields.csv"
JOB
```

Check `regression.json` for completion and the three simulator commits. In `yields.csv`, old = A, new = B, patched = C. The signed differences are B−A, C−A and B−C. C−A isolates the bound change on the original code. B−C includes the other simulator differences and any interactions with the changed bound. The bootstrap errors describe each curve separately.

| Product | Path under RESULT |
| --- | --- |
| Overall dQ/dx and fitted widths | `comparisons/dqdx/analysis/overlay/dqdx_overlay/dqdx_prc_overlay.pdf` |
| Mean hits per 3 cm with track bootstrap | `mean_hit_density.pdf` |
| Selected charge and pixel multiplicity | `charge.pdf`, `multiplicity.pdf` |
| Exactly two recorded hits per pixel in saved events | `comparisons/timing/analysis/overlay/hit_time_difference/hit_time_difference.pdf` |
| 2×5 drift mosaic | `mosaic/dqdx_drift_mosaic.pdf` |
| Inclusive occupancy, event hit counts and summed Q | `inclusive/report.html`, `inclusive/report.pdf` |

## Possible sample D

Start from 48c058f. Preserve the hackathon noise draws, state machine, response, pixel mapping and arithmetic. Pass the raw pixel and track currents to the active kernels. In discover_adc_windows, recompute the weighted current for ticks where the lookback crosses the most recent ADC reset, in both threshold search and hold integration. Use the existing precomputed value elsewhere. Update the boundary after accepted and rejected windows as in A. Periodic resets have their own handling and do not advance A's last_reset.

In integrate_windows use adc_last_reset for the same truncation of total and per-track current before computing truth fractions. Starting the sum at adc_last_reset alone still includes earlier current embedded in the precomputed convolution. Validate on fixed-noise waveforms covering separated pulses, close pairs, rejected windows and periodic resets. Then replay the same skims and seeds. Compare B−D against C−A to measure whether the effect of the lower bound depends on the simulator version.
