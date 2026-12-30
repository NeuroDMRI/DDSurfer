# Raw diffusion data, and the check of corrected data

DDSurfer++ expects distortion- and motion-corrected diffusion MRI. There are two ways to provide inputs to `run_ddsurfer_pipeline.py`:

| You have | Command |
| --- | --- |
| Data that were already corrected | `--subject <subID> --dwi ... --bval ... --bvec ... --mask ...` (or `--auto-mask`). An automatic check inspects them and only warns. |
| One raw run and one b0 with the opposite phase-encoding direction | `--subject <subID> --raw --dwi ... --bval ... --bvec ... --opposite-b0 FILE`, no `--mask` |

## Raw data (`--raw`)

```bash
python3 run_ddsurfer_pipeline.py --subject sub-01 --raw \
  --dwi dwi.nii.gz --bval dwi.bval --bvec dwi.bvec --opposite-b0 b0_opposite.nii.gz \
  --checkpoint weights/ddsurfer_plus.pt
```

You must install FSL (`topup`, `eddy`, `flirt`; set `FSLDIR`) and FreeSurfer's SynthStrip (`mri_synthstrip`; set `FREESURFER_HOME`). They are not bundled in this repository.

Steps: `topup` with the first b0 and the opposite b0; `eddy` (or fast `--motion b0`); brain mask of the mean corrected b0 (SynthStrip); then standard DDSurfer++ DTI fitting, FLIRT pose estimation, and surface reconstruction.
The corrected data, mask, rotated b-vectors, logs, and `correction.json` are written to `outputs/<subID>/dwi/`. To reuse those corrected files in a later run, pass them without `--raw`; the recorded correction summary is read from `correction.json` and retained in logs and optional stats tables. Raw input files must not live inside `outputs/<subID>/dwi/`.

**Nothing is replaced silently.** The command stops before long steps if a required binary, phase-encoding direction, or readout time is missing, if the two images do not have opposite phase-encoding directions, or if a step fails.

| Option | Meaning |
| --- | --- |
| `--motion eddy` | Default. |
| `--motion b0` | Fast option, see below. |
| `--pe-dir`, `--readout` | Phase-encoding direction (`i`, `i-`, `j`, `j-`: voxel axis) and total readout time in seconds. Default: `PhaseEncodingDirection` and `TotalReadoutTime` from the matching BIDS `.json` sidecar. |
| `--opposite-pe-dir`, `--opposite-readout` | Same for the opposite b0. If absent from `.json`, the opposite direction and raw readout time are assumed with a recorded note. |
| `--eddy` | Explicit path or executable name for FSL `eddy`. Default: first found among `eddy`, `eddy_cuda*`, `eddy_cpu`, `eddy_openmp` in `$FSLDIR/bin` or `PATH`. |

### `eddy` vs `--motion b0`

| | `--motion eddy` | `--motion b0` |
| --- | --- | --- |
| Head movement | Estimated from all volumes | Estimated from b0 volumes, linearly interpolated between them |
| Eddy currents | Corrected | **Not** corrected |
| Movement step runtime | ~28–92 min on a shared GPU | ~6–13 s |
| Constraints | Each shell needs >= 6 volumes | **Single volumes can differ from eddy by up to ~2 mm; small-region volumes can differ by > 10%. Use one route consistently across a study.** |

The fast option is allowed only when the scan has **at least 6 b0 volumes (`b < 100`) and no gap larger than 25 volumes** (including before the first b0 and after the last b0). For other scans the command refuses `--motion b0` and reports the reason.

### Limits

- Supports one raw run and one opposite b0. If you have two complete runs with opposite phase-encoding directions, correct them with your own preprocessing and run without `--raw`.
- Gradient-coil nonlinearity is not corrected.
- Slice-to-volume motion and signal dropout are not repaired. Do not use `--raw` on newborn scans; it has not been validated on neonates.

## Check of corrected data

Without `--raw`, inputs are assumed to be corrected and surface predictions do not depend on the check. Unless `--skip-correction-check` is set, the pipeline checks:

1. **Residual movement between b0 volumes:** rigid registration to the first b0 (mean brain displacement, up to 12 b0 volumes; limit `0.5 mm`, or `1.5 mm` when brain mask volume < `700 mL`).
2. **Filename/header signs:** `eddy` sidecar files, `desc-preproc` / `desc-eddy` in the filename, or `correction.json` (corrected); unchanged `dcm2niix` header text (raw).

| Outcome | Behavior |
| --- | --- |
| Previously corrected by `--raw` (`correction.json`) | Prior notes and warnings are carried forward; movement above limit still warns. |
| Movement above limit or raw-only sign | Logs a warning; continues. |
| Correction sign and low movement | Recorded in log. |
| Unclear (no sign or mixed signs) | In an interactive terminal: asks once (`y`/`n`/Enter). In non-interactive scripts: warns and continues. Pass `--corrected` to state the data are already corrected (movement warnings still apply). |
