# FSD Cube PRC8 residual acceptance

Run from the repository root on NERSC after pulling the branch. The default
analysis reads the two existing paired-v1 A files. No new selections or merges
are needed.

```bash
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /global/common/software/dune/efield2_rcmanduj/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=/pscratch/sd/c/cborden/prc8-paired.427A0oQn
python -m analysis.selection_residuals \
  --data "$RUN/data/A.hdf5" --mc "$RUN/mc/A.hdf5" \
  --out "$RUN/residuals"
```

To include separate upper and lower endpoint gaps and changes from cleaning,
run the extended version below. It includes all the default reports, so you
can run it alone. It accesses original FLOW inputs through per-source metadata
for focus events only. The read-only DVS mount requires disabling file locking
for this invocation.

```bash
HDF5_USE_FILE_LOCKING=FALSE python -m analysis.selection_residuals \
  --data "$RUN/data/A.hdf5" --mc "$RUN/mc/A.hdf5" \
  --flow-endpoints --out "$RUN/residuals-ends"
```

Choose a fresh output path for each run. A completed report has manifest.json.
Candidate reads default to 16,384 records per chunk. The optional pass holds one
FLOW event at a time, checks original file identities, reruns legacy DBSCAN on
the event and applies cleaning using the saved initial axis. It verifies raw
and retained hit counts, occupied rows, xyz spans and diameter. A mismatch stops
the run. Absolute y centers are anchored independently to the extremes of
A-selected hits in each file, requiring a full 29.388 cm extent.

## Reading the comparison

1. Check regions.csv and thresholds.pdf. D means strict FLOW diameter above
   20, 25, 27 or 29 cm and mean distance ≤1.5 cm. The denominator in each
   bin is the same cleaned population. gap_pp is data minus MC in percentage
   points. In this pilot the focus row at 29 cm should give 559/605 and 41/88.
   Compare the gap at 27 cm and the number recovered in focus_summary.csv.
2. The focus is 84 ≤ azimuth < 96° and 80 ≤ drift angle ≤ 90°. Central uses
   the same azimuth at all polar angles. Compare the central slices below 70°
   and from 70 to 80°, and the high-polar sidebands at 72–84° and 96–108°.
   Lower edges are inclusive and upper edges exclusive, except for 90° polar.
   Undefined azimuth contributes only to the all region.
3. joint_*.pdf shows efficiencies and their differences in 2° bins. Use
   angular_pre.pdf and joint.csv to check sparse denominators before drawing
   conclusions from isolated cells. Blank cells have no denominator. The
   angular means cover all cleaned candidates, before final cuts.
4. focus_1.pdf through focus_3.pdf show normalized distributions for all
   candidates and 29 cm failures. focus_bins.csv includes pass counts too.
   Outer bins include tails. focus_summary.csv gives unclipped means and counts
   for all, pass, fail and those recovered at 27 cm. The sample-specific
   focus CSVs retain candidate identities, all four D flags and measurements.
5. For the 80-row, 0.372 cm grid, end_rows = 79 − round(vertical span / pitch).
   interior_rows counts skipped rows between observed extremes. Missing rows
   alone cannot distinguish geometry, trajectories exiting the active region,
   electronics losses or reconstruction. The optional focus_4.pdf separates
   lower and upper gaps and how far the extrema moved inward during cleaning.
   These extrema are the outermost occupied y centers, which can differ from
   the farthest-pair endpoints. A gap already present before cleaning does
   not establish that a physical hit was lost.
