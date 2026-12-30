<div align="center">

# DDSurfer（DDSurfer++ 预览版）

**基于扩散磁共振成像的全生命周期皮层表面重建**

[![Python](https://img.shields.io/badge/Language-Python-3776AB?logo=python&logoColor=white)](#key-dependencies)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](#key-dependencies)
[![NumPy](https://img.shields.io/badge/Numerics-NumPy-013243?logo=numpy&logoColor=white)](#key-dependencies)
[![FSL](https://img.shields.io/badge/Pose-FSL_FLIRT-4D7EB3)](#key-dependencies)
[![Postprocessing](https://img.shields.io/badge/Postprocessing-Native_C%2B%2B-6A737D)](#optional-postprocessing)

[预览版说明](#ddsurfer-preview) | [论文与引用](#publication) | [安装](#installation) | [运行 DDSurfer++](#run-ddsurfer) | [后处理](#optional-postprocessing) | [依赖配置](#key-dependencies) | [English](README.md)

</div>

> [!IMPORTANT]
> **本仓库默认分支现已升级为 DDSurfer++（预览版）。**
>
> 相较于原版面向成人的 DDSurfer（*Advanced Science*, 2026），**DDSurfer++** 将皮层表面重建扩展至**全生命周期**（覆盖新生儿至老年人群），采用统一的 6 通道扩散特征网络与三阶段物理毫米表面解码器，以纯 Python 两步加权最小二乘（WLLS）DTI 拟合 + FSL `flirt` 姿态估计取代了 3D Slicer / SlicerDMRI 预处理依赖，并在整体重建精度、跨协议泛化能力及重测稳定性上取得显著提升。
>
> - **原版 DDSurfer（v1.0，*Advanced Science* 2026）：** 完整的原版代码与随附成人模型权重已归档至 **[ChengjinLii/DDSurfer-Orig](https://github.com/ChengjinLii/DDSurfer-Orig)**（同时在本仓库中保留了 `v1.0-advanced-science` 标签与 `legacy-ddsurfer-v1` 分支）。
> - **引用说明：** DDSurfer++ 论文目前处于**准备阶段**。在学术研究中使用本仓库时，请继续引用下方的 ***Advanced Science*（2026）** 原始论文，待新论文发表后再同步更新引用信息。

DDSurfer++ 直接从扩散磁共振成像（dMRI）在原生扫描仪 RAS 毫米空间中重建双侧半球的白质表面（WM）与软脑膜表面（pial）。项目将扩散预处理、统一双侧表面推理与可选后处理整合为一套工作流。

**输入扩散磁共振数据，获得双侧半球的白质与软脑膜表面。**

---

<a id="ddsurfer-preview"></a>

## DDSurfer++（预览版）主要更新

| 维度 | 原版 DDSurfer v1.0（[DDSurfer-Orig](https://github.com/ChengjinLii/DDSurfer-Orig)） | DDSurfer++（预览版，当前 `main`） |
| --- | --- | --- |
| **年龄覆盖** | 成人脑（HCP 风格） | **全生命周期**（新生儿至老年） |
| **模型架构** | 4 个独立模型（`lh`/`rh` × `wm`/`pial` TANet） | **单个统一模型**（`ResEnc-L` 3D UNet + 发育/协议条件器 + 三阶段物理毫米直接形变解码器） |
| **dMRI 预处理** | 3D Slicer + SlicerDMRI（`BRAINSFit`、NHDR 转换） | **纯 Python 两步 WLLS DTI + FSL `flirt`**（不再依赖 3D Slicer） |
| **输入通道** | 5 个配准标量图 | **6 通道原生裁切特征**（`FA`、`s_mid`、`L2`、`L3`、`L1`、`MD`）+ 扫描协议条件向量 |
| **原始 DWI 支持** | 仅支持已校正输入 | 支持已校正输入 + 可选 `--raw`（`topup` + `eddy` 或快速 `--motion b0` + SynthStrip） |
| **输出与后处理** | 原生 RAS `.obj`（`SPACE=RAS`）+ 可选本机 C++/FreeSurfer `postprocessing/` | **完全兼容原输出结构**（`outputs/<subID>/ddsurfer/{lh,rh}.{white,pial}.obj`、`dti/`，以及未改动的 `postprocessing/`） |

---

<a id="publication"></a>

## 论文与引用

**DDSurfer++** 论文目前正在**准备阶段**。在此之前，如在学术研究中使用 DDSurfer 或 DDSurfer++，请引用原版 **Advanced Science** 论文：

> Chengjin Li, Wei Zhang, Xi Zhu, Yuqian Chen, Nir A. Sochen, Jarrett Rushmore,
> Carl-Fredrik Westin, Yogesh Rathi, Lauren J. O'Donnell, Ofer Pasternak, and
> Fan Zhang. ["DDSurfer: A Weakly-Supervised Dual-Stream Deep Learning Framework
> for Cortical Surface Reconstruction From Diffusion MRI."](https://doi.org/10.1002/advs.76596)
> *Advanced Science* **13**(56), e76596 (2026).

机器可读的引用信息见 [CITATION.cff](CITATION.cff)。

<a id="citation-bibtex"></a>

### 引用格式（BibTeX）

```bibtex
@article{Li2026DDSurfer,
  author  = {Li, Chengjin and Zhang, Wei and Zhu, Xi and Chen, Yuqian and
             Sochen, Nir A. and Rushmore, Jarrett and Westin, Carl-Fredrik and
             Rathi, Yogesh and O'Donnell, Lauren J. and Pasternak, Ofer and
             Zhang, Fan},
  title   = {DDSurfer: A Weakly-Supervised Dual-Stream Deep Learning Framework
             for Cortical Surface Reconstruction From Diffusion MRI},
  journal = {Advanced Science},
  year    = {2026},
  volume  = {13},
  number  = {56},
  pages   = {e76596},
  doi     = {10.1002/advs.76596},
  url     = {https://doi.org/10.1002/advs.76596}
}
```

---

<a id="overview"></a>

## 方法概览

![DDSurfer 方法框架概览。](assets/ddsurfer-overview.png)

*上图展示原版 DDSurfer（*Advanced Science*, 2026）框架；DDSurfer++ 全生命周期最新方法架构图将随论文同步更新。*

---

<a id="installation"></a>

## 安装

> **3D Slicer 交互式扩展：** 如需在 3D Slicer 中进行交互式可视化或使用原版流程，详见
> **SlicerDSpace**（[官网](https://neurodmri.github.io/SlicerDSpace/) | [GitHub](https://github.com/NeuroDMRI/SlicerDSpace)）。

命令行使用请克隆仓库并进入项目目录：

```bash
git clone https://github.com/NeuroDMRI/DDSurfer.git
cd DDSurfer
```

全生命周期模板文件（`template/`）已随仓库提供。首次运行主流程时，统一模型预览权重
（`ddsurfer_plus.pt`，约 404 MiB，FP32 无损格式）将从 GitHub Releases（`v2.0-preview`）
**自动下载**至 `weights/ddsurfer_plus.pt` 并完成 SHA-256 校验。离线服务器可手动下载或通过
`--checkpoint` / `DDSURFER_CHECKPOINT` 指定本地权重，详见 [`weights/README.md`](weights/README.md)。

运行前请先配置 [Python 环境](#python-environment) 与 FSL（`flirt`）[外部依赖](#key-dependencies)。

---

<a id="inputs"></a>

## 输入数据

提供已完成畸变与头动校正的四维 DWI、FSL 格式 `bval`/`bvec`，以及与 DWI 处于同一原生体素网格的三维脑掩膜。无需预先计算 DTI 或提供结构 MRI。

```text
inputs/<subID>/
  dwi.nii.gz
  dwi.bval
  dwi.bvec
  mask.nii.gz
```

- 没有脑掩膜时，可启用 [可选脑掩膜生成](#optional-brain-masking)（`--auto-mask`）。
- 若手头是**未校正的原始扫描 DWI** 且包含反向相位编码 `b0` 图像，可启用可选 `--raw` 流程（FSL `topup` + `eddy` 或快速 `--motion b0` + SynthStrip），详见 [`docs/raw_input.md`](docs/raw_input.md)。

---

<a id="run-ddsurfer"></a>

## 运行 DDSurfer++

<a id="quick-start"></a>

### 快速开始

在仓库根目录执行（首次运行会自动下载并校验 `weights/ddsurfer_plus.pt`）：

```bash
python3 run_ddsurfer_pipeline.py --subject <subID>
# 等价的 Shell 入口：
bash run_ddsurfer_pipeline.sh --subject <subID>
```

显式指定文件路径：

```bash
python3 run_ddsurfer_pipeline.py --subject <subID> \
  --dwi ./data/dwi.nii.gz --bval ./data/dwi.bval \
  --bvec ./data/dwi.bvec --mask ./data/mask.nii.gz
```

<a id="workflow"></a>

### 处理流程

`DWI -> 原生两步 WLLS DTI + FSL FLIRT 姿态估计 -> 统一 6 通道全生命周期推理 -> 原生 RAS 表面`

默认目录：

- 输入：`inputs/<subID>/`
- 输出：`outputs/<subID>/`

<a id="common-options"></a>

### 常用选项

| 选项 | 用途 |
| --- | --- |
| `--checkpoint <path>` | 手动指定权重路径（默认 `$DDSURFER_CHECKPOINT` 或自动下载到 `weights/ddsurfer_plus.pt`）。 |
| `--no-download` | 禁用缺失权重时的自动下载（用于离线服务器）。 |
| `--raw-input-root <path>` | 修改默认输入根目录。 |
| `--output-root <path>` | 修改输出根目录。 |
| `--device cuda:0` 或 `--device cpu` | 选择 GPU 或 CPU 推理。 |
| `--precision auto` | 默认：在支持 BF16 的 CUDA GPU 上使用 `bf16`，在 CPU 上使用 `fp32`。 |
| `--precision fp32` / `--precision bf16` | 显式指定 FP32 或 CUDA BF16 精度（不静默降级）。 |
| `--cpu-threads 4` | 推理阶段 CPU 线程预算，默认 4。 |
| `--max-gpu-gib 24` | 推理阶段显存分配预算（GiB），默认 24。 |
| `--flirt <path>` | 显式指定 FSL `flirt` 路径（默认 `$FSLDIR/bin/flirt` 或 `PATH`）。 |
| `--pose <file>` | 传入 4×4 扫描仪 RAS 到模板 RAS 姿态矩阵文本文件并跳过 FLIRT。 |
| `--dilate-mask` | DTI 拟合前将脑掩膜向外膨胀 1 个体素（适用于较紧的 BET 风格掩膜）。 |
| `--auto-mask` | 使用 FreeSurfer SynthStrip 从平均 b0 自动生成缺失的脑掩膜，默认关闭。 |
| `--raw --opposite-b0 <file>` | 对原始 DWI 执行 FSL `topup` + `eddy`（或 `--motion b0`）+ SynthStrip，详见 [`docs/raw_input.md`](docs/raw_input.md)。 |
| `--corrected` | 声明输入数据已完成校正（避免无文件标识时的交互式询问）。 |
| `--post-process` | 使用本机编译组件或已有 FreeSurfer 执行皮层后处理，默认关闭。 |
| `--postprocess-backend` | 选择 `auto`（默认）、`native` 或 `freesurfer`。 |
| `--keep-cache` | 保留中间缓存与详细阶段日志。 |
| `--resume` | 复用已完成且通过校验和验证的结果（即使已清理中间缓存）。 |

主流程启动前会预先校验输入、模板哈希、权重文件、设备精度与 FSL `flirt`（或 `--pose`）。
个体级文件锁可避免并发任务同时写入同一输出目录。

<a id="cache-and-reuse"></a>

### 缓存与结果复用

原生 DTI 参数图与表面会自动保留；流程成功后自动清理中间缓存，失败时保留缓存以便排查。源输入文件不会被修改或删除。

```bash
python3 run_ddsurfer_pipeline.py --subject <subID> --resume
```

---

<a id="optional-brain-masking"></a>

## 可选脑掩膜生成

对已校正 DWI 缺少脑掩膜时，可添加 `--auto-mask`：

```bash
python3 run_ddsurfer_pipeline.py --subject <subID> --auto-mask
```

- **默认关闭：** 未启用 `--auto-mask`（或 `--raw`）时须提供脑掩膜。
- **方法：** 对平均 b0 图像（`b <= 50`）运行 FreeSurfer `mri_synthstrip`。
- **配置：** 设置 `FREESURFER_HOME` 或传入 `--freesurfer-home <path>`。
- **输出：** `dti/<subID>-brainmask.nii.gz`，清理缓存后仍保留。

详见 [脑掩膜生成与验证](preprocessing/README.zh-CN.md#optional-brain-masking)。

---

<a id="outputs"></a>

## 输出结果

每次运行都会保留原生 DTI 参数图、重建表面与简要日志；FreeSurfer 风格分析目录**仅在启用 `--post-process` 时生成**：

```text
outputs/<subID>/
  dti/
    <subID>-b0.nii.gz
    <subID>-FA.nii.gz
    <subID>-MD.nii.gz
    <subID>-MaxEigenvalue.nii.gz
    <subID>-MidEigenvalue.nii.gz
    <subID>-MinEigenvalue.nii.gz
    <subID>-Trace.nii.gz
    <subID>-s_mid.nii.gz
    <subID>-brainmask.nii.gz   仅在使用 --auto-mask 生成时保存
  ddsurfer/
    lh.white.obj
    lh.pial.obj
    rh.white.obj
    rh.pial.obj
  dwi/                         仅在使用 --raw 时保存
    data.nii.gz, bvals, bvecs, mask.nii.gz, correction.json
  surf/                        可选后处理结果（--post-process）
    lh.white, lh.pial, rh.white, rh.pial
    lh.curv, lh.sulc, lh.thickness, lh.area
    lh.inflated, lh.sphere, lh.sphere.reg
  label/                       可选皮层标签与分区
    lh.cortex.label, rh.cortex.label
    lh.aparc.annot, rh.aparc.annot
    lh.aparc.a2009s.annot, rh.aparc.a2009s.annot
  stats/                       可选脑区表面统计
    lh.aparc.stats, rh.aparc.stats
    lh.aparc.a2009s.stats, rh.aparc.a2009s.stats
  fsaverage/                   可选标准表面标量数据
    lh.thickness.mgh, rh.thickness.mgh, ...
  mri/                         可选参考体积
    brain.mgz, orig.mgz
  logs/                        运行摘要、DTI/推理元数据、姿态矩阵与日志
```

---

<a id="optional-postprocessing"></a>

## 可选后处理

**即插即用的皮层表面分析流程，默认关闭。** 支持本机源码编译的 C++ 组件或已有 FreeSurfer 安装。

本机源码编译路径只需编译一次（先[准备构建工具](postprocessing/core/README.zh-CN.md#首次编译)）：

```bash
python -m postprocessing.core.build --jobs 4
export FS_LICENSE=/path/to/license.txt
python3 run_ddsurfer_pipeline.py --subject <subID> --post-process \
  --postprocess-backend native
```

若本机已安装 FreeSurfer，也可直接使用：

```bash
python3 run_ddsurfer_pipeline.py --subject <subID> --post-process \
  --postprocess-backend freesurfer --freesurfer-home /path/to/freesurfer
```

详见 **[后处理使用指南](postprocessing/README.zh-CN.md)**。

---

<a id="key-dependencies"></a>

## 依赖配置

| 组件 | 用途 | 要求 |
| --- | --- | --- |
| Python 3.9+ | 主流程与辅助工具 | 必需 |
| PyTorch >= 2.1 | 统一全生命周期皮层表面推理 | 必需；推荐使用 CUDA GPU（支持 BF16/FP32） |
| NumPy、SciPy、nibabel、trimesh、SimpleITK | DTI 拟合、表面 I/O、头动检查与后处理 | 必需 |
| FSL（`flirt`） | 到全生命周期模板的姿态估计 | 必需，除非通过 `--pose` 指定矩阵（设置 `FSLDIR` 或加入 `PATH`） |
| FSL（`topup`、`eddy`）与 FreeSurfer SynthStrip | 可选 `--raw` 原始校正或 `--auto-mask` | 仅在使用 `--raw` 或 `--auto-mask` 时需要 |
| 本机 C++ 皮层组件或 FreeSurfer | 可选 `--post-process` | 本机编译或已有 FreeSurfer 安装 + 有效许可证 |

<a id="python-environment"></a>

### Python 环境

可通过根目录 [`environment.yml`](environment.yml) 或 [`requirements.txt`](requirements.txt) 安装：

```bash
conda env create -f environment.yml
conda activate ddsurfer
```

或安装到已有 Python 3.9+ 环境：

```bash
python -m pip install -r requirements.txt
```

<a id="environment-check"></a>

### 环境检查

运行前检查 Python 环境、模板文件、FSL、GPU 与可选组件：

```bash
python tests/check_environment.py
# 同时检查 CUDA GPU 与可选组件：
python tests/check_environment.py --device cuda:0 --post-process --auto-mask
```

---

<a id="slicer-extension"></a>

## Slicer 扩展与表面坐标系

输出的 `.obj` 表面文件头包含 `SPACE=RAS` 声明，可在 3D Slicer 与 **SlicerDSpace**
（[官网](https://neurodmri.github.io/SlicerDSpace/) | [GitHub](https://github.com/NeuroDMRI/SlicerDSpace)）
中自动按 RAS 坐标系加载。

---

<a id="license"></a>

## 许可证

DDSurfer 使用 [MIT 许可证](LICENSE)。第三方组件与外部工具仍遵循各自许可证；复用的原生源码及图谱保留 [FreeSurfer 许可证](postprocessing/assets/LICENSE.txt) 及相关第三方声明。

---

<a id="support"></a>

## 问题与反馈

如有使用问题、缺陷报告或功能建议，请提交 [GitHub issue](https://github.com/NeuroDMRI/DDSurfer/issues)。

---

<a id="acknowledgments"></a>

## 致谢

本研究部分受国家重点研发计划（项目编号：2023YFE0118600）和国家自然科学基金（项目编号：62371107）资助。
