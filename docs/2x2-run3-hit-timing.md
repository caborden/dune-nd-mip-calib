# 2x2 Run 3 charge-only selection for hit timing

Use `track_selection_fsd.py ... True` or `batch_track_selection.py --is2x2`
with these explicit settings for the initial Run 3 cosmic comparison.

```text
--min-length-cm 29
--trigger-policy none
--geometry-bounds metadata
--dbscan-eps-cm 9.3
--max-axis-distance-cm 1.116
```

The Run 3 file inspected in December 2026 has empty external-trigger tables.
The legacy 2x2 trigger policy requires iogroup 6, so the new `none` policy is
needed for this sample. `legacy` remains the default and resolves to `iogroup6`
for 2x2 and `none` for FSD. `iogroup6` can also be requested explicitly.

`--max-events 5000` processes the first 5,000 input event rows per file, including
rows rejected by selection. Omitting the flag processes the whole file. Store
pilot outputs separately from full outputs. Resume checks include the requested
trigger, geometry, spatial and event-limit options, as well as the previous
input and code checks. Changing options requires a new output directory.

The recorded selection metadata includes the effective trigger policy, maximum
requested events (-1 means unlimited), available event count, requested event
count, geometry-bounds policy and actual spatial cuts. Geometry metadata is
also copied from the source FLOW file.

The inspected pixel pitches are 0.4434, 0.4434, 0.387975 and 0.4434 cm. The pilot
uses the established fixed physical distances above. These are provisional
selection cuts and are not automatically scaled by module pitch. The historical
`pixel_pitch_cm=0.372` metadata remains the legacy reference scale; use
`dbscan_eps_cm` and `max_axis_distance_cm` for the actual acceptance settings,
and copied geometry metadata for the detector's physical pitches.

`--geometry-bounds metadata` takes the outer bounds from the FLOW file. The
current selector uses outer x bounds for the `a2a` diagnostic. It does not apply
a module-specific fiducial cut. Other legacy hit-count and PCA cuts remain
in effect, including the 90-hit minimum.

Use an analysis root such as `$SCRATCH/2x2-run3` and export
`FSD_ANALYSIS_ROOT` to that path for automatic inventory refresh. Store a data
pilot under `samples/<sample-id>/selection/pilot-5000` and a full selection
under `samples/<sample-id>/selection/v1`. The batch command writes individual
files under `parts` and publishes the merged file via `--merged-output`.

Before choosing MC, inspect `run_info/is_mc`, event content, geometry, frozen
simulation electronics settings and reconstruction version. Use compatible
cosmic MC and identical selection options for the comparison. A directory named
Cosmic or cosmics alone does not establish whether it contains data or MC.
