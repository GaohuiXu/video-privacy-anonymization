<div align="center">

# 视频人物隐私匿名化管线（`video-privacy-anonymization`）

**基于 [`Wan2.1-VACE-14B-LightX2V`](https://arxiv.org/abs/2503.07598) 的 4 步视频人物匿名化管线，结合冻结 FP8 旁路 `bf16` LoRA、65 点去人脸全身骨架、150 人虚拟参考图库与漏检强制模糊机制，切断跨视频视觉外观身份关联，同时保留人物动作结构与下游模型训练效用。**

[English](README.md) | **简体中文**

[![Python](https://img.shields.io/badge/Python-3.10-3776ab.svg)](src/requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-ee4c2c.svg)](src/requirements.txt)
[![Backbone](https://img.shields.io/badge/Backbone-Apache_2.0-blue.svg)](#许可与合规提示)

</div>

---

![单帧匿名化四列输入输出原理示意](figures/v3_cond_anatomy.jpg)
*室内视频单帧端到端条件构造与重绘示意（从左至右）：原始 RGB 帧 · 粗掩码涂黑 + 65 点去人脸全身骨架 + 保留背景 · 150 人图库纯白底站立虚拟参考图 · 4 步匿名化输出。*

---

## 系统概览

管线围绕“切断身份外观通道、保留时空动作结构、杜绝漏检原脸透传”三条主线构建：

1. **4 步 `Wan2.1-VACE-14B-LightX2V` 旁路 `bf16` LoRA 与时间步门控（[`src/pipeline/engine_14b.py`](src/pipeline/engine_14b.py)、[`src/train/train_selfref_lora.py`](src/train/train_selfref_lora.py)）**：基于 `open-sora-pexels-45k` 公开室内实拍视频集筛选的 `913` 段单人片段开展跨帧自监督微调（`rank=32`，`3,067 万` 参数，`2×RTX 4090` 训练 `6.9 小时`，与全部评测集零重叠）。由于 14B 权重单元素 LoRA 增量（约 `7e-5`）远小于 FP8 `e4m3fn` 量化步长（约 `2.5e-3`），先合并再量化会损失近 100% 增量（余弦相似度仅 `0.0029`），因此采用冻结 FP8 基座 + 旁路 `bf16` LoRA（仅增 `+30 MB` 显存）。推理采用 4 步去噪与时间步门控（前 2 步启用 LoRA、后 2 步权重归零以保持前景清晰度：正面 `[0.75, 0.75, 0, 0]`、侧背 `[0.85, 0.85, 0, 0]`、纯背影 `[1.0, 1.0, 0, 0]`），配合 `480p` 面积上限与 VAE 分块，在单张 RTX 4090 上稳态耗时 **`28.8–30.4 s / 窗`**（49 帧 / 6.1 s），峰值显存 **`21.2 GiB`**，前景锐度 `575–677`（原片 `551`）。
2. **去人脸骨架控制、体型匹配图库与 Fail-Closed 漏检防护（[`src/pipeline/wholebody_pose.py`](src/pipeline/wholebody_pose.py)、[`src/pipeline/asset_bank.py`](src/pipeline/asset_bank.py)、[`src/pipeline/multiperson_failclosed.py`](src/pipeline/multiperson_failclosed.py)）**：
   - **输入端零人脸几何**：使用 [DWPose](https://arxiv.org/abs/2307.15880)（全身 2D 关键点估计模型）提取 `65` 点骨架（躯干 `17` + 双脚 `6` + 双手 `42`），在代码层对 `23–90` 号共 `68` 点人脸轮廓强制清零并做运行时断言；辅以 `Qwen3-VL-8B`（多模态视觉语言模型）自动生成无外貌动作描述（`--auto-caption`）及三档背影朝向提示。
   - **150 人站立参考图库**：按抗弯腰校准肩宽/躯干比（`sh/torso`）匹配体型桶，消除宽轮廓与纤瘦参考图的几何错位，并在桶内按 `50/50` 独立随机采样性别。
   - **漏检强制防护（Fail-Closed）**：结合多目标轨迹时序插值、低置信度疑似区域遮蔽、全画面原片人脸强模糊（`SCRFD-10G` 人脸检测，覆盖镜面、屏幕与照片墙）、黑白鱼眼相机自适应灰度匹配及生成后 `ArcFace` 人脸比对复核，在 `180` 段室内视频（`8,289` 张原脸，拦截 `1,080` 张未覆盖人脸与 `466` 次生成后复核告警）及 `6` 段 `HARPER` 四足机器人序列上达成 **`0.00%` 原脸透传**。
3. **跨视频外观匿名与双下游训练效用实证**：
   - **外观重识别压至纯骨架步态下界以下**：在 `60` 段 `Charades` 家庭视频（`20` 位受试者 × `3` 随机种子）上，全部 `5` 个预训练 RGB 与换衣重识别模型在生成库互查下均压至 **`0.519–0.566` AUC**（原片最强的 `PersonViT` 由 `0.817` / Top-1 `50.0%` 降至 **`0.519`** `[0.491, 0.546]` / Top-1 `5.0%`），全面低于**零像素纯骨架步态物理下界（`0.607–0.612`）**；人脸 1:1 误认率（`ArcFace@0.278`）为 **`0.58%`**。
   - **真实下游模型训练有效（`1,145` 窗，耗时 `9.66 GPU-h`）**：在 `1,043` 窗匿名数据上从零训练 `YOLO26n-Pose`（轻量级人体检测与姿态模型），在 `17` 位未见受试者与 `COCO val2017` 人工真值上分别达到同量真实视频的 **家庭 Box `91.6%`（`0.634`）/ Pose `78.2%`（`0.370`）** 与 **COCO Box `97.5%`（`0.133`）/ Pose `86.5%`（`0.063`）**（全身重度模糊与涂灰骨架基线姿态均为 **`0.000`**）。在 [`V-JEPA 2`](https://arxiv.org/abs/2506.09985)（视频自监督表征模型）冻结动作探针评测中（`583` 段未见真实视频），12 类聚焦人体动作 mAP 达 **`0.266`**（真实视频 `0.276` 的 **`96.1%`**），填回纯背景缺口的 **`78.7%`**（`+0.0395`，95% CI `[+0.0241, +0.0546]`）。

---

## 实拍重建效果对比

![五类家庭室内场景实拍重建对比](figures/v3_home_5subjects.jpg)
*五类家庭室内场景对比（从左至右：坐姿开袋 · 近景端盘 · 镜前站立背影 · 侧身站立 · 暗光抱枕）。上排：原始真实视频 · 中排：早期 1.3B 资产驱动基线 · 下排：14B 4 步主力管线。14B 版本在手物接触、衣褶纹理与背影自然度上提升明显；最右列暗光抱枕客观呈现了暗室环境下前景亮度略偏高的现存光照差异。*

---

## 推荐部署配置与实测指标

### 模型配置对照

| 部署配置 | 基础模型与自监督 LoRA | 训练配置（`open-sora-pexels-45k`，913 段） | RTX 4090 推理速度与峰值显存 | 当前状态与适用定位 |
|---|---|---|---|---|
| **14B 主力版（推荐）** | `Wan2.1-VACE-14B-LightX2V`（冻结 FP8）+ 旁路 `bf16` LoRA（`3,067 万`） | `2×RTX 4090`（NF4+FP8），1,000 步，`6.9 h`，`21.05 GiB` | **4 步 · `28.8–30.4 s` / 49 帧窗**<br>峰值 **`21.2 GiB`**（前景锐度 `575–677`） | **已集成 CLI（`src/cli_anonymize.py`）**，完成全量隐私、9 模型强重识别与双下游验收 |
| **1.3B 轻量版（低显存备选）** | `Wan2.1-VACE-1.3B` + 同源 LoRA（`2,187 万`） | `1×RTX 4090`（`bf16`），3,000 步，`9.2 h`，`9.69 GiB` | **15–18 步 · 约 `28.3–33.5 s` / 窗**<br>峰值 **`9.4–12.3 GiB`**（12 GB 显卡可用） | 已完成训练与 3 场景验证（`pose_AP 0.699`，`ArcFace 0.042`）；CLI 分级路由待接入 |

### 核心验收指标汇总

*隐私与检测/姿态主指标均在 `60` 段 `Charades` 室内视频（`20` 人 × `3` 种子）上以按人聚类 `10,000` 次 bootstrap 统计（`AUC` 随机基线 `0.500`，跨段 `Top-1` 随机基线 `3.39%`）。14B 主力基线版与多人分轨 + Fail-Closed 加固版严格分列呈现，不混口径引用。*

| 评估维度 | 关键指标 | 14B 主力基线版 | 多人分轨 + Fail-Closed 加固版 | 参照与适用边界说明 |
|---|---|---:|---:|---|
| **常规跨视频重识别** | `body_in` / `body_fg` 跨段生成库 AUC ↓ | **`0.513` / `0.534`** | `0.542` / `0.570` | 随机水平 `0.500`；两版在 `body_fg` 上均显著优于旧 1.3B（`Holm p = 0.0004` / `0.0194`），加固版 `body_fg Top-1 = 6.1%` |
| **9 模型预训练强重识别** | 5 路 RGB / 换衣模型（生成库 AUC）↓ | **`0.519–0.566`** | `PersonViT 0.530` | 全部低于零像素纯骨架步态下界（**`0.607–0.612`**）；加固版将 `DeepGaitV2_GREW` 进一步压至 **`0.577`** |
| **人脸与漏检防护底线** | 1:1 误认率 / 漏检原脸透传率 ↓ | `0.58%`（`ArcFace@0.278`） | **`0.00%` 原脸透传** | `180` 段 Charades（`8,289` 张原脸）+ `6` 段 `HARPER` 机器人序列零泄露 |
| **人群属性与公平性** | `Qwen3-VL` 肤色子群跨段隐私极差 / 性别残余 ↓ | **`0.006`** / `44.0%` | `0.008` / **`39.1%`** | 基线版检测/姿态/隐私肤色极差均 `< 0.015`，上衣残余 `8.0%`（随机 `9.1%`），遵循率 `84.4% / 80.0%`（加固版 `82.2% / 73.3%`） |
| **人体结构与一致性** | `det_AP` / `pose_AP` ↑ | **`0.892` / `0.623`** | `0.891` / `0.608`* | 同段前后一致性 `97.8%`（基线版）；`kd_dino` `0.733`（基线版）/ `0.757`（加固版）主因换装与暗室前景亮度差异 |
| **下游姿态（`YOLO26n-Pose`）** | 从零训练 家庭 Box / Pose · COCO Box / Pose ↑ | **`0.634 / 0.370` · `0.133 / 0.063`** | — | 达同量真实视频的 **`78.2%–97.5%`**（`1,043` 窗）；模糊与涂灰骨架基线均为 `0.000`† |
| **下游动作（`V-JEPA 2`）** | 12 类聚焦人体动作冻结探针 mAP ↑ | **`0.266`**（真实 `96.1%`） | — | 填回纯背景缺口的 **`78.7%`**（`+0.0395`）；在冻结粗粒度运动特征上与重度模糊统计相当 |

*\*零训练多人分轨适用边界：加固版修复了原基线姿态最差的 5 个非重叠片段（涵盖空间分离多人/镜面及极端弯腰/背影场景，如 `MYQZJ 0.000→0.640`、`C83CH 0.027→0.445`、`0HR01 0.333→0.634`），但在紧密交互重叠双人画面中第 2 遍粗膨胀掩码会覆写第 1 遍肢体（整体 `pose_AP 0.608`、`body_fg same 0.828`），需后续补充多人实拍数据做多参考图联合微调。生产默认保持“三档背影提示 + `sh/torso` 体型匹配 + Fail-Closed”开启，顺序双 pass 仅用于空间分离目标。*
*†`YOLO26n-Pose` 纯匿名预训练微调（家庭 Pose `0.608`）仍较同量真实视频（`0.766`）低约 20%，源于直接沿用匿名化前原片关键点坐标带来的 5–20 px 轮廓偏移；后续对匿名视频用高精度教师自动重标并混入公开数据回放即可缓解。*

---

## 快速安装与冒烟验证

```bash
git clone https://github.com/GaohuiXu/video-privacy-anonymization.git
cd video-privacy-anonymization

# 1) 按 src/requirements.txt 顶部说明依次安装 PyTorch 2.7.1 (cu126)、SageAttention 2.2.0 (RTX 4090 sm_89) 及剩余依赖
grep -vE '^(torch|torchvision|torchaudio|sageattention)==' src/requirements.txt | pip install -r /dev/stdin

# 2) 配置共享只读权重目录与大容量数据盘缓存目录
#    （在多用户 GPU 服务器上请勿向系统盘 /home 或 /tmp 写入模型缓存与编译临时文件）
export PIPELINE_SHARED=/path/to/shared/video_privacy_anonymization
export CACHE_DIR=/path/to/data_disk/$USER/.cache/video_privacy_anonymization
source src/setup_env.sh
```

运行单命令端到端视频匿名化（输出标准 `H.264/yuv420p` 静音 MP4、三栏对比图、姿态标签与结构化 `qc_report.json`）：

```bash
CUDA_VISIBLE_DEVICES=0 python src/cli_anonymize.py \
  --input /path/to/input.mp4 \
  --output /path/to/output_dir \
  --ethnicity-preset chinese \
  --match-mode body_build \
  --auto-caption \
  --prompt-cache "$CACHE_DIR/prompt_cache.pt"
```

运行一键单窗 GPU 冒烟验证脚本（自动校验 `post_audit_leaked_faces == 0`、`peak_vram_gib <= 21.5`、`audio_policy == stripped_silent` 及 `h264/yuv420p` 封装）：

```bash
CUDA_VISIBLE_DEVICES=0 bash src/smoke_test.sh /path/to/sample.mp4
```

*RTX 4090（`24 GB`）实机实测输出：`[SMOKE PASS] status=PASS | leaks=0 | det_ret=1.0 | vram=21.10 GiB | codec=h264,yuv420p | caption_mode=auto_qwen3vl`（4 步扩散耗时 `30 s`）。*

完整的服务器环境配置、自监督 LoRA 重训命令（`src/train/train_selfref_lora.py`）、参考图库扩容（`src/pipeline/asset_bank.py`）与全套评测脚本说明，见[服务器代码与产线交接手册](reports/2026-11-30_隐私数据管线_服务器代码与产线交接手册.md)。

---

## 文档导航

| 需求 | 入口文档 |
|---|---|
| 英文概览与快速上手 | [README.md](README.md) |
| 服务器部署、单命令推理、模型重训与产线运维规范 | [服务器代码与产线交接手册](reports/2026-11-30_隐私数据管线_服务器代码与产线交接手册.md) |
| 环境变量目录约定、模型权重清单与共享存储规范 | [PATHS.md](PATHS.md) |
| 工程约束、仓库入库边界与 AI 编程助手协作规范 | [AGENTS.md](AGENTS.md)（Claude Code 同步入口：[CLAUDE.md](CLAUDE.md)） |
| 完整技术与验收报告、交互式演示 HTML、指标底账与设计决策 | [技术与验收报告](reports/2026-11-30_隐私数据管线_技术与验收报告.md) · [交互式汇报 HTML](reports/2026-11-30_隐私数据管线_结项汇报.html) · [STATUS.md](STATUS.md) · [METRICS.md](METRICS.md) · [DECISIONS.md](DECISIONS.md) · [RELATED.md](RELATED.md) |
| 各阶段完整实验记录与消融原表 | [experiments/README.md](experiments/README.md) |

---

## 许可与合规提示

- **核心生成与结构模块（Apache-2.0）**：`Wan2.1-VACE-14B-LightX2V`、`Wan2.1-VACE-1.3B`、`DWPose`（全身骨架提取）与 `SAM 2.1`（人体实例分割）。
- **闭源商业上线前整改项**：投产前须将前置检测器 `YOLO11x`（`AGPL-3.0`）替换为 Apache-2.0 检测器（如 `RT-DETR`、`D-FINE` 或 `YOLOX`）；核查并替换或获取授权 `SCRFD / ArcFace`（InsightFace 多数公开权重限非商用）与 `Qwen3-VL-8B`；由法务确认 `Pexels License` 训练视频及 `SDXL`（`Open RAIL++-M`）合成参考图的商用条款。完整清单见[技术与验收报告 §9.2](reports/2026-11-30_隐私数据管线_技术与验收报告.md)。
- **数据隔离与配图归属**：自研 LoRA 权重仅使用 `open-sora-pexels-45k` 室内实拍视频训练；`Charades`、`HARPER` 与 `COCO` 仅用于离线非商用研究评测，未进入任何生成权重训练。`figures/` 中的对比样例帧来自公开学术评测集，仅作非商用技术对比展示，原始版权归对应数据集作者所有。

---

## 参考文献与技术说明

- **Wan2.1** — Wan Team. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [[arXiv:2503.20314](https://arxiv.org/abs/2503.20314)]
- **VACE** — Z. Jiang et al. *VACE: All-in-One Video Creation and Editing*. ICCV 2025. [[arXiv:2503.07598](https://arxiv.org/abs/2503.07598)] [[官方仓库 ali-vilab/VACE](https://github.com/ali-vilab/VACE)]
- **DWPose** — Z. Yang, A. Zeng, C. Yuan, Y. Li. *Effective Whole-body Pose Estimation with Two-stages Distillation*. ICCVW 2023. [[arXiv:2307.15880](https://arxiv.org/abs/2307.15880)]
- **SAM 2** — N. Ravi et al. *SAM 2: Segment Anything in Images and Videos*. ICLR 2025. [[arXiv:2408.00714](https://arxiv.org/abs/2408.00714)]
- **SageAttention2** — J. Zhang et al. *SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Precision Quantization*. 2024. [[arXiv:2411.10958](https://arxiv.org/abs/2411.10958)] [[官方仓库 thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)]
- **V-JEPA 2** — M. Assran, A. Bardes, D. Fan et al. *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*. 2025. [[arXiv:2506.09985](https://arxiv.org/abs/2506.09985)] [[官方仓库 facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)]
- **仓内文献核验记录** — [RELATED.md](RELATED.md)
