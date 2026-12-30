<a id="preprocessing"></a>

# 预处理（DDSurfer++）

**从扩散磁共振数据计算原生 DTI 参数图、全生命周期模板姿态与 6 通道半球输入。**

[DDSurfer++](../README.zh-CN.md) | [原始 DWI 校正](../docs/raw_input.md) | [脑掩膜生成](#optional-brain-masking) | [输出](#outputs) | [English](README.md)

主流程（`run_ddsurfer_pipeline.py`）直接在 Python 中自动执行预处理，不再需要 3D Slicer 或 SlicerDMRI。

---

## 输入与步骤

| 输入 | 要求 |
| --- | --- |
| DWI | 已校正的四维 NIfTI，至少包含 1 个 `b < 100` 体积与 12 个 `400 <= b <= 1650` s/mm² 的扩散体积（或配合 `--raw --opposite-b0` 输入原始数据）。 |
| bval / bvec | 与 DWI 体积数一致的 FSL 梯度表（`3×N` 或 `N×3`）。 |
| 脑掩膜 | 与 DWI 处于同一原生体素网格的非空三维 NIfTI（或通过 `--auto-mask` / `--raw` 生成）。 |

| 步骤 | 模块 | 操作 |
| --- | --- | --- |
| 1 | `inputs.py` | 自动发现并校验 DWI、bval/bvec 与脑掩膜几何信息。 |
| 2 | `raw_input.py` / `movement.py` | 可选 `--raw` 流程：FSL `topup`、`eddy`（或快速 `--motion b0`）与 SynthStrip 脑掩膜。 |
| 3 | `correction_check.py` | 对已校正输入执行非阻塞的 b0 残余头动与文件头/附属文件检查。 |
| 4 | `diffusion_input.py` | 异常信号体积过滤、两步 WLLS DTI 拟合（`FA`、`MD`、`L1`、`L2`、`L3`、`Trace`、`s_mid`、`b0`）、FSL `flirt` 到 `template/template_40w_md.nii.gz` 的姿态估计，以及 `[6, 112, 224, 176]` 半球裁切与标准化。 |

---

<a id="optional-brain-masking"></a>

## 可选脑掩膜生成

自动脑掩膜生成**默认关闭**。在主流程中添加 `--auto-mask` 可使用 FreeSurfer `mri_synthstrip` 对平均 b0（`b <= 50`）生成原生脑掩膜：

```bash
python3 run_ddsurfer_pipeline.py --subject <subID> --auto-mask
```

生成结果保存为 `outputs/<subID>/dti/<subID>-brainmask.nii.gz`，校验记录写入 `logs/mask.json`。也可独立运行：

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

<a id="outputs"></a>

## 输出结果

| 位置 | 内容 |
| --- | --- |
| `outputs/<subID>/dti/` | 原生网格 `<subID>-{b0,FA,MD,MaxEigenvalue,MidEigenvalue,MinEigenvalue,Trace,s_mid}.nii.gz` 及可选 `<subID>-brainmask.nii.gz`。 |
| `outputs/<subID>/dwi/` | 仅在使用 `--raw` 时保存（`data.nii.gz`、`bvals`、`bvecs`、`mask.nii.gz`、`correction.json`）。 |
| `outputs/<subID>/logs/` | `raw_inputs.json`、`dti.json`、`pose_scanner_to_template.txt` 与可选 `mask.json`。 |
