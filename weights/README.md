# Model Weights (DDSurfer++ Preview)

DDSurfer++ uses a single unified lifespan checkpoint (`ddsurfer_plus.pt`, ~404 MiB, lossless FP32 inference format) covering both hemispheres and white/pial surfaces. Because the checkpoint exceeds GitHub's 100 MB per-file repository limit, it is hosted as a GitHub Release asset and **downloaded automatically on first run** with SHA-256 verification.

## Automatic Download (Default)

Running `run_ddsurfer_pipeline.py` without `--checkpoint` automatically downloads `ddsurfer_plus.pt` into `weights/ddsurfer_plus.pt` from:

- Release: `v2.0-preview`
- URL: https://github.com/NeuroDMRI/DDSurfer/releases/download/v2.0-preview/ddsurfer_plus.pt
- SHA-256: `d70df662cc04c4ade52e1e9e5ac5566b12ea9058eab1a9ec9a1624866ab964bb`

## Manual / Offline Setup

For offline servers, download `ddsurfer_plus.pt` from the URL above, verify its SHA-256 checksum, and either:

- Place it at `weights/ddsurfer_plus.pt`,
- Pass `--checkpoint /path/to/ddsurfer_plus.pt`, or
- Set `export DDSURFER_CHECKPOINT=/path/to/ddsurfer_plus.pt`.

Pass `--no-download` to disable automatic downloading.

## Original DDSurfer v1.0 Weights (*Advanced Science*, 2026)

If you need the original adult-only DDSurfer v1.0 model weights and codebase published in *Advanced Science* (2026), they remain archived at:

- Repository archive: https://github.com/ChengjinLii/DDSurfer-Orig
- Git tag in this repository: `v1.0-advanced-science`
