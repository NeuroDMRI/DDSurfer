# Preprocessing (DDSurfer++)

**From diffusion MRI to native DTI maps, lifespan template pose, and 6-channel hemisphere crops.**

[DDSurfer++](../README.md) | [Raw Input](../docs/raw_input.md) | [Brain Masking](#optional-brain-masking) | [Outputs](#outputs) | [中文](README.zh-CN.md)

The main pipeline (`run_ddsurfer_pipeline.py`) runs these steps automatically in Python without requiring 3D Slicer or SlicerDMRI.

---

## Requirements

| Input | Requirement |
| --- | --- |
| DWI | Corrected 4D NIfTI with at least one `b < 100` volume and >= 12 diffusion volumes in `400 <= b <= 1650` s/mm^2 (or use `--raw` with `--opposite-b0`). |
| bval / bvec | FSL gradient table matching the DWI volume count (`3xN` or `Nx3`). |
| Brain mask | Nonempty 3D NIfTI on the DWI native voxel grid (or omit with `--auto-mask` / `--raw`). |

### Workflow

| Step | Module | Operation |
| --- | --- | --- |
| 1 | `inputs.py` | Discover and validate DWI, bval/bvec, and brain mask geometry. |
| 2 | `raw_input.py` / `movement.py` | Optional `--raw` preprocessing: FSL `topup`, `eddy` (or fast `--motion b0`), and SynthStrip mask. |
| 3 | `correction_check.py` | Non-blocking residual b0 motion and header/file sign check for pre-corrected scans. |
| 4 | `diffusion_input.py` | Outlier-robust volume selection, 2-step WLLS DTI fitting (`FA`, `MD`, `L1`, `L2`, `L3`, `Trace`, `s_mid`, `b0`), FSL `flirt` pose estimation to `template/template_40w_md.nii.gz`, and `[6, 112, 224, 176]` hemisphere crop normalization. |

---

## Optional Brain Masking

Automatic masking is **off by default**. In the main pipeline, `--auto-mask` generates a native mask from the mean b0 image (`b <= 50`) using FreeSurfer `mri_synthstrip`:

```bash
python3 run_ddsurfer_pipeline.py --subject <subID> --auto-mask
```

The generated mask is saved as `outputs/<subID>/dti/<subID>-brainmask.nii.gz` with a checksum record in `logs/mask.json`. You can also run it standalone:

```bash
python3 preprocessing/brain_mask.py \
  --dwi ./inputs/<subID>/dwi.nii.gz \
  --bval ./inputs/<subID>/dwi.bval \
  --bvec ./inputs/<subID>/dwi.bvec \
  --output ./outputs/<subID>/dti/<subID>-brainmask.nii.gz \
  --work-dir ./outputs/<subID>/.cache/mask \
  --record ./outputs/<subID>/logs/mask.json
```

---

## Outputs

| Location | Contents |
| --- | --- |
| `outputs/<subID>/dti/` | Native-grid `<subID>-{b0,FA,MD,MaxEigenvalue,MidEigenvalue,MinEigenvalue,Trace,s_mid}.nii.gz` and optional `<subID>-brainmask.nii.gz`. |
| `outputs/<subID>/dwi/` | Written only when `--raw` is used (`data.nii.gz`, `bvals`, `bvecs`, `mask.nii.gz`, `correction.json`). |
| `outputs/<subID>/logs/` | `raw_inputs.json`, `dti.json`, `pose_scanner_to_template.txt`, optional `mask.json`. |
