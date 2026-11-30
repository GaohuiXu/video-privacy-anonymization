<div align="center">

# Human-Preserving Video Privacy Anonymization (`video-privacy-anonymization`)

**A 4-step video human anonymization pipeline built on [`Wan2.1-VACE-14B-LightX2V`](https://arxiv.org/abs/2503.07598) with bypass `bf16` LoRA, face-free 65-point WholeBody pose control, a 150-identity reference bank, and a Fail-Closed face guardrail — breaking cross-video appearance re-identification while preserving action utility for downstream model training.**

**English** | [简体中文](README_ZH.md)

[![Python](https://img.shields.io/badge/Python-3.10-3776ab.svg)](src/requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-ee4c2c.svg)](src/requirements.txt)
[![Backbone](https://img.shields.io/badge/Backbone-Apache_2.0-blue.svg)](#license--compliance)

</div>

---

![Four-column anonymization pipeline input-output anatomy](figures/v3_cond_anatomy.jpg)
*End-to-end conditioning and generation on a single indoor video frame (left to right): Original RGB Frame · Coarse-Mask Blackout + 65-Point Face-Free WholeBody Skeleton + Preserved Background · Pure-White Standing Virtual Identity Reference · 4-Step Anonymized Output.*

---

## Highlights

- **4-Step `Wan2.1-VACE-14B-LightX2V` with Bypass `bf16` LoRA & Timestep Gating ([`src/pipeline/engine_14b.py`](src/pipeline/engine_14b.py), [`src/train/train_selfref_lora.py`](src/train/train_selfref_lora.py))**: Trained via cross-frame self-supervised conditioning on `913` indoor single-person clips from `open-sora-pexels-45k` (`rank=32`, `30.67M` parameters, `6.9 h` on `2×RTX 4090`, zero overlap with evaluation datasets). Because 14B per-element LoRA deltas (`~7e-5`) are far smaller than the FP8 `e4m3fn` quantization step (`~2.5e-3`), merging before quantization discards nearly 100% of the adaptation (`cos = 0.0029`); keeping the frozen FP8 backbone with bypass `bf16` LoRA preserves full quality at `+30 MB` overhead. Applying timestep gating (LoRA active on steps 1–2, zeroed on steps 3–4: `[0.75, 0.75, 0, 0]` front / `[0.85, 0.85, 0, 0]` 3/4 back / `[1.0, 1.0, 0, 0]` full back) prevents foreground softening (`Laplacian sharpness 575–677` vs `551` original) and runs in **`28.8–30.4 s` per 49-frame window (`6.1 s`)** at **`21.2 GiB`** peak VRAM on a single RTX 4090 (`480p` area cap + VAE tiling/slicing).
- **Face-Free Structural Conditioning, Body-Build Matching & Fail-Closed Guardrail ([`src/pipeline/wholebody_pose.py`](src/pipeline/wholebody_pose.py), [`src/pipeline/asset_bank.py`](src/pipeline/asset_bank.py), [`src/pipeline/multiperson_failclosed.py`](src/pipeline/multiperson_failclosed.py))**:
  - **Zero Facial Geometry Input**: Uses 65-point [DWPose](https://arxiv.org/abs/2307.15880) WholeBody keypoints (`17` body + `6` feet + `42` hands) while hard-zeroing and runtime-asserting all `68` face contour points (`indices 23–90`), paired with appearance-free scene/action captions (`--auto-caption` via `Qwen3-VL-8B`) and 3-tier back-view orientation prompts.
  - **150-Identity Reference Bank**: Matches virtual identities by bend-invariant shoulder-to-torso ratio (`sh/torso`) to avoid coarse-mask silhouette mismatch while sampling gender independently at `50/50` within each build bucket.
  - **Fail-Closed Zero-Leak Defense**: Combines multi-object track interpolation, low-confidence suspect masking, full-frame original face blurring (`SCRFD-10G`, covering mirrors, screens, and photo walls), adaptive monochrome grayscale matching for fisheye cameras, and post-generation `ArcFace` verification — achieving **`0.00%` leaked original faces** across `180` indoor runs (`8,289` original faces detected, `1,080` uncovered faces and `466` post-generation alerts intercepted) and `6` quadruped robot (`HARPER`) sequences.
- **Verified Cross-Video Anonymity & Downstream Training Utility**:
  - **Appearance Re-Identification Below Skeleton Gait Bound**: Across `60` indoor clips (`20` subjects × `3` seeds), all `5` pretrained RGB and cloth-changing ReID models drop to **`0.519–0.566` AUC** on generated galleries (`PersonViT` drops from `0.817` / Top-1 `50.0%` to **`0.519`** `[0.491, 0.546]` / Top-1 `5.0%`), below the **zero-pixel pure-skeleton gait lower bound (`0.607–0.612`)**; 1:1 face false-accept rate (`ArcFace@0.278`) is **`0.58%`**.
  - **Real Downstream Supervision (`1,145` windows, `9.66 GPU-h`)**: Training `YOLO26n-Pose` from scratch on `1,043` anonymized windows reaches **`91.6%` Home Box (`0.634`) / `78.2%` Home Pose (`0.370`)** and **`97.5%` COCO Box (`0.133`) / `86.5%` COCO Pose (`0.063`)** of matched real video (whereas heavy blur and gray-mask skeletons collapse to **`0.000`** pose mAP). On the [`V-JEPA 2`](https://arxiv.org/abs/2506.09985) frozen action probe (`583` unseen real clips), anonymized data reaches **`96.1%`** of real video (`0.266` vs `0.276` on 12 human-centric classes), recovering **`78.7%`** of the background-only gap (`+0.0395`, 95% CI `[+0.0241, +0.0546]`).

---

## Visual Comparison

![Five indoor scenes visual comparison](figures/v3_home_5subjects.jpg)
*Five indoor home scenes (left to right: Seated Bag Opening · Close-Up Holding Plates · Standing by Mirror · Side-View Standing · Low-Light Pillow Hold). Top row: Original real video · Middle row: Earlier 1.3B asset-driven baseline · Bottom row: Primary 14B 4-step pipeline. The 14B model markedly improves hand-object contact, clothing texture, and back-view realism; the rightmost column candidly illustrates the remaining low-light foreground brightness mismatch.*

---

## Deployment Profiles & Benchmarks

### Model Profiles

| Profile | Backbone & Self-Supervised LoRA | Training Footprint (`open-sora-pexels-45k`, 913 clips) | Inference Speed & Peak VRAM (RTX 4090) | Status & Target Use |
|---|---|---|---|---|
| **Primary 14B (Recommended)** | `Wan2.1-VACE-14B-LightX2V` (FP8 frozen) + bypass `bf16` LoRA (`30.67M`) | `2×RTX 4090` (NF4+FP8), 1,000 steps, `6.9 h`, `21.05 GiB` | **4 steps · `28.8–30.4 s` / 49-frame window**<br>Peak **`21.2 GiB`** (sharpness `575–677`) | **Production CLI (`src/cli_anonymize.py`)**, full privacy + 9-attacker + dual-downstream verified |
| **Lightweight 1.3B (Low-VRAM)** | `Wan2.1-VACE-1.3B` + same-source LoRA (`21.87M`) | `1×RTX 4090` (`bf16`), 3,000 steps, `9.2 h`, `9.69 GiB` | **15–18 steps · `~28.3–33.5 s` / window**<br>Peak **`9.4–12.3 GiB`** (fits 12 GB GPUs) | Trained & 3-scene validated (`pose_AP 0.699`, `ArcFace 0.042`); CLI routing planned |

### Core Evaluation Summary

*Privacy and detection/pose metrics are evaluated on `60` indoor Charades clips (`20` subjects × `3` seeds) with subject-clustered `10,000`-resample bootstrap (`AUC` random = `0.500`, cross-clip `Top-1` random = `3.39%`). Baseline 14B and Multi-Person + Fail-Closed Hardened 14B are reported separately without mixing scopes.*

| Evaluation Dimension | Metric | Primary 14B Baseline | Multi-Person & Fail-Closed 14B | Reference & Scope Notes |
|---|---|---:|---:|---|
| **Standard Cross-Video ReID** | `body_in` / `body_fg` Cross-Gen AUC ↓ | **`0.513` / `0.534`** | `0.542` / `0.570` | Random `0.500`; both versions significant on `body_fg` vs earlier 1.3B (`Holm p = 0.0004` / `0.0194`), Hardened `body_fg Top-1 = 6.1%` |
| **9 Pretrained Attackers** | 5 RGB / Cloth-Changing Models (Gen AUC) ↓ | **`0.519–0.566`** | `PersonViT 0.530` | All below zero-pixel skeleton gait bound (**`0.607–0.612`**); Hardened lowers `DeepGaitV2_GREW` to **`0.577`** |
| **Face & Fail-Closed Safety** | 1:1 False Accept / Uncovered Face Leak ↓ | `0.58%` (`ArcFace@0.278`) | **`0.00%` leaked faces** | `0` leaks across `180` Charades runs (`8,289` faces) + `6` `HARPER` robot sequences |
| **Demographic Fairness** | `Qwen3-VL` Skin-Tone Cross-Gen Gap / Gender Residual ↓ | **`0.006`** / `44.0%` | `0.008` / **`39.1%`** | Baseline det/pose/privacy skin-tone gaps all `< 0.015`, top-color residual `8.0%` (random `9.1%`), adherence `84.4% / 80.0%` (Hardened `82.2% / 73.3%`) |
| **Structural Fidelity** | `det_AP` / `pose_AP` ↑ | **`0.892` / `0.623`** | `0.891` / `0.608`* | Within-clip consistency `97.8%` (Baseline); `kd_dino` `0.733` (Baseline) / `0.757` (Hardened) reflects clothing swap & low-light brightness |
| **Downstream Pose (`YOLO26n-Pose`)** | From-Scratch Home Box / Pose · COCO Box / Pose ↑ | **`0.634 / 0.370` · `0.133 / 0.063`** | — | **`78.2%–97.5%`** of matched real video (`1,043` windows); blur & skeleton baselines = `0.000`† |
| **Downstream Action (`V-JEPA 2`)** | 12-Class Frozen Action Probe mAP ↑ | **`0.266`** (`96.1%` of real) | — | Recovers **`78.7%`** of background-only gap (`+0.0395`); statistically indistinguishable from heavy blur on frozen features |

*\*Scope boundary for zero-training multi-person rendering: the hardened pipeline recovers all 5 worst non-overlapping baseline clips (covering spatially separated multi-person/mirror and extreme bending/back-view scenes, e.g., `MYQZJ 0.000→0.640`, `C83CH 0.027→0.445`, `0HR01 0.333→0.634`), whereas tightly overlapping two-person clips experience coarse-mask overwrite (`pose_AP 0.608`, `body_fg same 0.828`) and require multi-reference joint fine-tuning. Default production deployment keeps 3-tier back-view prompts + `sh/torso` build matching + Fail-Closed enabled, restricting sequential two-pass to spatially separated targets.*
*†Pretrained `YOLO26n-Pose` Fine-Tune on synthetic-only clips (`0.608` Home Pose) still trails matched real video (`0.766`) by ~20% due to 5–20 px boundary shift from reused pre-anonymization keypoints; automatic post-anonymization re-labeling plus public-data replay is the planned fix.*

---

## Quick Start

```bash
git clone https://github.com/GaohuiXu/video-privacy-anonymization.git
cd video-privacy-anonymization

# 1) Install PyTorch 2.7.1 (cu126), SageAttention 2.2.0 (sm_89 on RTX 4090), and dependencies
#    See the exact 3-step install header inside src/requirements.txt
grep -vE '^(torch|torchvision|torchaudio|sageattention)==' src/requirements.txt | pip install -r /dev/stdin

# 2) Mount shared read-only weights/assets and isolate caches on a large data disk
#    (never write HuggingFace / Torch / Triton caches to /home or /tmp on shared GPU servers)
export PIPELINE_SHARED=/path/to/shared/video_privacy_anonymization
export CACHE_DIR=/path/to/data_disk/$USER/.cache/video_privacy_anonymization
source src/setup_env.sh
```

Run end-to-end video anonymization (outputs a silent `H.264/yuv420p` anonymized MP4, 3-column visual comparison, extracted pose labels, and structured `qc_report.json`):

```bash
CUDA_VISIBLE_DEVICES=0 python src/cli_anonymize.py \
  --input /path/to/input.mp4 \
  --output /path/to/output_dir \
  --ethnicity-preset chinese \
  --match-mode body_build \
  --auto-caption \
  --prompt-cache "$CACHE_DIR/prompt_cache.pt"
```

Run the one-command single-window GPU smoke verification (automatically asserts `post_audit_leaked_faces == 0`, `peak_vram_gib <= 21.5`, `audio_policy == stripped_silent`, and `h264/yuv420p` encoding):

```bash
CUDA_VISIBLE_DEVICES=0 bash src/smoke_test.sh /path/to/sample.mp4
```

*Server-verified on RTX 4090 (`24 GB`): `[SMOKE PASS] status=PASS | leaks=0 | det_ret=1.0 | vram=21.10 GiB | codec=h264,yuv420p | caption_mode=auto_qwen3vl` (`30 s` 4-step diffusion).*

For full environment layout, self-supervised LoRA retraining (`src/train/train_selfref_lora.py`), asset-bank expansion (`src/pipeline/asset_bank.py`), and evaluation suite commands (`src/eval/`), see the [Code & Pipeline Handover Manual](reports/2026-11-30_隐私数据管线_服务器代码与产线交接手册.md).

---

## Documentation Index

| Need | Entry Point |
|---|---|
| Chinese overview & quick start | [README_ZH.md](README_ZH.md) |
| Server setup, single-command CLI, retraining & operational runbook | [Code & Pipeline Handover Manual (ZH)](reports/2026-11-30_隐私数据管线_服务器代码与产线交接手册.md) |
| Environment variable layout, weight inventory & shared storage specification | [PATHS.md](PATHS.md) |
| Engineering red lines, repository boundaries & AI coding assistant rules | [AGENTS.md](AGENTS.md) · [CLAUDE.md](CLAUDE.md) |
| Full technical & acceptance report, interactive HTML deck, verified ledger & protocols | [Technical & Acceptance Report (ZH)](reports/2026-11-30_隐私数据管线_技术与验收报告.md) · [Interactive HTML Deck (ZH)](reports/2026-11-30_隐私数据管线_结项汇报.html) · [STATUS.md](STATUS.md) · [METRICS.md](METRICS.md) · [DECISIONS.md](DECISIONS.md) · [RELATED.md](RELATED.md) |
| Detailed per-stage experiment logs & ablations | [experiments/README.md](experiments/README.md) |

---

## License & Compliance

- **Core Generative & Structural Components (Apache-2.0)**: `Wan2.1-VACE-14B-LightX2V`, `Wan2.1-VACE-1.3B`, `DWPose` (whole-body skeleton), and `SAM 2.1` (person segmentation).
- **Pre-Commercial Remediation Checklist**: Before closed-source commercial deployment, replace `YOLO11x` (`AGPL-3.0`) with an Apache-2.0 person detector (e.g., `RT-DETR`, `D-FINE`, or `YOLOX`), audit or replace/license `SCRFD / ArcFace` (most public InsightFace checkpoints are non-commercial) and `Qwen3-VL-8B`, and obtain legal sign-off on `Pexels License` training clips and `SDXL` (`Open RAIL++-M`) synthetic reference assets. See [Technical & Acceptance Report §9.2](reports/2026-11-30_隐私数据管线_技术与验收报告.md) for the full compliance checklist.
- **Dataset & Figure Isolation**: Self-supervised LoRA checkpoints are trained exclusively on `open-sora-pexels-45k` indoor clips. `Charades`, `HARPER`, and `COCO` are used strictly for offline non-commercial evaluation; sample frames in `figures/` are included solely for non-commercial technical comparison and remain the property of their respective dataset authors.

---

## References

- **Wan2.1** — Wan Team. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [[arXiv:2503.20314](https://arxiv.org/abs/2503.20314)]
- **VACE** — Z. Jiang et al. *VACE: All-in-One Video Creation and Editing*. ICCV 2025. [[arXiv:2503.07598](https://arxiv.org/abs/2503.07598)] [[Official Code](https://github.com/ali-vilab/VACE)]
- **DWPose** — Z. Yang, A. Zeng, C. Yuan, Y. Li. *Effective Whole-body Pose Estimation with Two-stages Distillation*. ICCVW 2023. [[arXiv:2307.15880](https://arxiv.org/abs/2307.15880)]
- **SAM 2** — N. Ravi et al. *SAM 2: Segment Anything in Images and Videos*. ICLR 2025. [[arXiv:2408.00714](https://arxiv.org/abs/2408.00714)]
- **SageAttention2** — J. Zhang et al. *SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Precision Quantization*. 2024. [[arXiv:2411.10958](https://arxiv.org/abs/2411.10958)] [[Official Code](https://github.com/thu-ml/SageAttention)]
- **V-JEPA 2** — M. Assran, A. Bardes, D. Fan et al. *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*. 2025. [[arXiv:2506.09985](https://arxiv.org/abs/2506.09985)] [[Official Code](https://github.com/facebookresearch/vjepa2)]
- **In-Repo Literature & Technical Notes** — [RELATED.md](RELATED.md)
