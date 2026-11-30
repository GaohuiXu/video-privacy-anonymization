# AGENTS.md

本仓库是**视频人物隐私匿名化管线（`video-privacy-anonymization`）**的一体化决策、实验与源码交付主仓。
接手研发人员及其 AI 工具（Claude Code / Cursor / Codex / Antigravity 等）开展工作前，**先完整阅读本文件**，再按下方阅读顺序切入。

> **当前代码落地状态**：文档、指标、交接规范与核心源码均已落地在 `src/`（目录布局与环境变量约定见 [PATHS.md](PATHS.md)；后续开发直接在 `src/` 下迭代）。大体积模型权重、参考图图片与视频数据集**永不进 Git**，统一由环境变量 `$PIPELINE_SHARED` / `$WEIGHTS_DIR` / `$ASSET_BANK_DIR` / `$DATA_ROOT` / `$CACHE_DIR` 挂载。

---

## 一、主力工作点一句话锚定（切勿被早期 1.3B 历史基线误导）

- **当前主力交付（14B）**：`Wan2.1-VACE-14B-LightX2V`（Apache-2.0，FP8 冻结基座 + 旁路 `bf16` LoRA `weights/lora/wan21_vace_14b_lora.pt`，913 段 Pexels-45k 零 Charades 重叠跨帧自监督训练）+ 4 步推理（`CFG=1.0`，前 2 步时间步门控 `[0.75, 0.75, 0, 0]`）+ 65 点去人脸 WholeBody 骨架 + 150 人纯白底站立参考图库（`$ASSET_BANK_DIR`，按校准 `sh/torso` 匹配体型、桶内性别 50/50 独立随机）+ `--auto-caption`（`Qwen3-VL-8B` 无外貌动作描述）+ `Fail-Closed` 兜底。入口 `src/cli_anonymize.py`，单张 RTX 4090 稳态 **`28.8–30.4 s/窗`（49 帧 / 6.1 s）**，峰值 **`21.2 GiB`**。
- **低显存备选（1.3B）**：`Wan2.1-VACE-1.3B` + 同源 913 段商用 LoRA `weights/lora/wan21_vace_13b_lora.pt`（峰值 `9.4–12.3 GiB`，12 GB 显卡可部署，尚未合入 `src/cli_anonymize.py`）。
- **历史参照基线（严禁作为当前开发起点）**：早期 `Wan2.1-VACE-1.3B` Charades `step_10000.pt`（30 步 / 50 步，即 `R0`）仅保留在 `STATUS.md` 文末与 `E2C`/`E5`/`E6` 作历史对照，旧数字不改，引用时必须标明口径。

---

## 二、不可违背的 7 条工程与仓库红线（改代码 / 跑任务前必看）

1. **缓存与临时目录隔离（防止根分区满载）**：在多用户共享 GPU 服务器上，严禁向系统根分区 `/home` 或 `/tmp` 写模型缓存或编译产物。任何脚本启动前**必须显式导入 `src/setup_env.sh` 指向大容量数据盘的自有目录 `$CACHE_DIR`**：
   ```bash
   export PIPELINE_SHARED=${PIPELINE_SHARED:-/path/to/shared/video_privacy_anonymization}
   export CACHE_DIR=${CACHE_DIR:-/path/to/data_disk/$USER/.cache/video_privacy_anonymization}
   source src/setup_env.sh
   ```
   跑任务前必须先执行 `nvidia-smi` 只占空闲卡，长任务进 `tmux`，单张 24 GB RTX 4090 仅允许运行 **1 个** 14B 进程。
2. **严禁把 14B LoRA 合并进权重后再转 FP8**：14B 单元素 LoRA 增量（约 `7e-5`）远小于 FP8 `e4m3fn` 步长（约 `2.5e-3`），合并再量化会导致近 100% 增量因量化舍入丢失（`cos=0.0029`）。必须保持“冻结 FP8 基座 + 旁路挂载 `bf16 LoRA`”（见 `src/pipeline/engine_14b.py`）。
3. **严禁破坏时间步门控与显存防 OOM 组合配置**：
   - 保持前 2 步开 LoRA、后 2 步权重归零交还纯 `LightX2V` 恢复锐度（正面 `[0.75,0.75,0,0]`、3/4 侧背 `[0.85,0.85,0,0]`、纯背影 `[1.0,1.0,0,0]`），全开会导致前景发糊（锐度 `796→230`）；
   - 保持 `gen_size_480p(max_area=480*832)` + `AutoencoderKLWan` `enable_tiling() + enable_slicing()` + 逐窗 `torch.cuda.empty_cache()`，不可退回“只限长边 `832`”。
4. **严禁放松隐私输入硬约束**：
   - `src/pipeline/wholebody_pose.py` 中对 DWPose 23–90 号共 68 点人脸轮廓的硬清零与运行时断言（`scores[:, FACE_CONTOUR_SLICE].max() == 0.0`）不可移除；
   - 不可将 `src/pipeline/multiperson_failclosed.py` 中的 `Fail-Closed`（低置信疑似人形 + 全画面原片人脸 8× 像素化强模糊 + 生成后 ArcFace 复检归零）改回漏检透传（Fail-Open）；
   - 生产质检仅拦截 `det_retention < 0.50` 极端崩坏，切勿按整帧锐度阈值（如 `< 120`）统一剔除暗光/运动模糊难样本（实测会拉低 `YOLO26n-Pose` 下游精度）。
5. **零训练顺序双 pass 多人渲染的实证适用边界**：`三档背影朝向 + sh/torso 校正 + Fail-Closed` 保持默认开启；但**零训练顺序双 pass 仅适用于空间分离的多人/镜面（如 `C83CH`/`2CJC9`）**。紧密交互重叠多人（如 `2NXFV`/`SH6MU`）不能靠顺序贴回强行适配（会造成粗掩码互覆与边缘残色），必须通过 `P0-1b` 多参考图联合微调解决。
6. **Git 仓库入库边界与脱敏红线**：
   - **允许进仓库**：文档、汇报、关键配图、`src/` 下的核心源码/评测脚本/配置模板/依赖清单，以及 `src/metadata/asset_bank/` 下的轻量 JSON 元数据；
   - **严禁进仓库**：模型权重（`.pt/.pth/.safetensors/.onnx/.gguf/.bin`）、原始/生成视频、数据集与潜空间缓存、运行日志、个人临时草稿与会议记录；
   - **严禁写入个人/内网硬编码信息**：所有外部路径统一通过 `src/pipeline/paths.py` 读取环境变量（`PIPELINE_SHARED` / `WEIGHTS_DIR` / `ASSET_BANK_DIR` / `DATA_ROOT` / `RUNS_DIR` / `CACHE_DIR`），严禁出现内网 IP、个人用户名或绝对本机路径。
7. **隐私与指标结论必须带口径、守唯一来源**：
   - 严禁用 30 段旧口径（随机水平同源 `0.033` / 跨段 `0.069`）与 60 段扩展集（`0.017` / `0.034`）直接比 Top-1；
   - 明确区分 Stage 3B 主力基线（`V2_14B`）与 Stage 3C Track B 多人+Fail-Closed 加固版（`V2_14B_P0`），不可混表引用；
   - 历史 1.3B 30 步（同源 `0.322` / 跨段 `0.256`，紧贴容差上限且已超旧判据）与 50 步数字原样保留、引用必标口径；
   - **数字唯一来源**：
     - 当前主力汇总与待办：`STATUS.md`（正文顶部）与 `reports/2026-11-30_隐私数据管线_技术与验收报告.md`
     - 14B/1.3B 商用自监督训练与时间步门控：`experiments/E10_第三阶段双底座商用训练与验收.md`
     - 60 段基线基准评测、1,145 窗双下游（`YOLO26n-Pose` + `V-JEPA 2`）：`experiments/E11_第三阶段下游效用与终局验收.md`
     - Prompt 消融、60 段 Qwen3-VL 审计、9 模型正式 W5、多人+Fail-Closed 180 段 0 泄露与重叠多人边界：`experiments/E12_第三阶段P0生产化攻关与正式W5审计.md`
     - 历史 1.3B 30/50 步、噪声底与 W2 统计基准：`experiments/E2C_条件一致重训.md`、`experiments/E5_工程优化.md`、`experiments/E6_第三阶段门禁.md`

---

## 三、接手阅读顺序（10 分钟快速上手）

1. [STATUS.md](STATUS.md) — 当前主力 14B/1.3B 工作点、核心验收总表与商业化待办
2. [reports/2026-11-30_隐私数据管线_服务器代码与产线交接手册.md](reports/2026-11-30_隐私数据管线_服务器代码与产线交接手册.md) — 多用户 GPU 服务器部署、环境变量配置、一键运行 `src/cli_anonymize.py`、7 条核心工程约束
3. [PATHS.md](PATHS.md) — 目录布局、共享只读资产清单与多环境说明
4. [DECISIONS.md](DECISIONS.md) — 全周期设计决策史与明确“不主张”的隐私/效用边界
5. [METRICS.md](METRICS.md) — 常规 ReID、9 模型 W5、Fail-Closed、人群公平性与双下游评估口径
6. 按需查阅 `experiments/E10–E12`（核心验收实验原表）、`design/2026-11-27_第三阶段P0生产化攻关清单.md`、`RELATED.md`

---

## 四、后续开发任务地图（可直接派给 AI 开展）

| 优先级 | 任务编号 | 状态 / 具体目标与验收要点 | 关键参考 |
|---|---|---|---|
| **P0-0** | 仓库代码落地与路径解耦 | **已完成**：核心推理/训练/评测套件已以无版本号命名落地 `src/`，全环境变量路径解耦，含 `requirements.txt`、`setup_env.sh` 与 `smoke_test.sh` | `src/`、`交接手册 §2–4`、`PATHS.md` |
| **P0-1** | `P0-4a` 商用开源协议清零 | 替换 `YOLO11x`（`AGPL-3.0`）为 Apache-2.0 检测器（优先 `RT-DETR` / `D-FINE` / `YOLOX`），在 60 段 + HARPER 验证召回差 `≥ −0.5 pts`；核查/替换 `SCRFD / ArcFace`（InsightFace 非商用权重）与 `Qwen3-VL`；法务确认 `Pexels` 与 `SDXL` 条款 | `design/2026-11-27_第三阶段P0生产化攻关清单.md`（P0-4） |
| **P0-2** | `P0-1b` 紧密重叠多人联合微调 | 从 `pexels_45k/stage3_mp4/` 补采 20–30% 双人/多人室内片段，多参考图/分轨条件联合微调 14B LoRA，解决 `2NXFV` / `SH6MU` 等重叠多人姿态退化并压低 `body_fg same` | `E12 §3.4(e)`、`design/2026-11-27`（P0-1） |
| **P0-3** | `P0-4b` 资产库扩容至千人级 | 使用 `src/pipeline/asset_bank.py` 将参考图库从 150 张扩至 `≥ 1,000` 张（沿用 DWPose 双脚踝硬质检 + 几何扫描），并预留正/侧/背多视角接口 | `E9`、`design/2026-11-27`（P0-4） |
| **P1** | 效用与体验演进 | ① 匿名视频用强教师自动重标 + 混入公开数据回放，消除 `YOLO26n-Pose` Fine-tune ~20% 偏移差距；② 暗光/逆光融合压低 `kd_dino`；③ 接入语音脱敏替代默认静音；④ 末帧自回归长视频续写；⑤ 将 1.3B 轻量版合入 `src/cli_anonymize.py` 做简单/难例分级路由 | `技术与验收报告 §9.2`、`E11` |

---

## 五、文件索引与更新规则

### 索引

| 想知道 | 去看 |
|---|---|
| 30 秒仓库导航与快速上手（中/英双语） | `README.md` · `README_ZH.md` |
| 主力工作点、核心验收指标、待办与历史归档 | `STATUS.md` |
| 架构演化理由、14B 门控、体型匹配与不主张边界 | `DECISIONS.md` |
| 常规 ReID / 9 模型 W5 / Fail-Closed / 下游口径 | `METRICS.md` |
| 通用目录布局、共享盘资产清单与多环境说明 | `PATHS.md` |
| ReGenHuman / 骨架步态 / 加速工具调研事实 | `RELATED.md` |
| 生产推理 CLI、核心运行包、训练器与评测套件 | `src/`（入口 `src/cli_anonymize.py`） |
| E0–E12 实验记录（重点 E10 / E11 / E12） | `experiments/`（索引在 `experiments/README.md`） |
| 阶段设计稿与 P0 生产化清单 | `design/` |
| 结项汇报交互 HTML（9 页投屏，需随仓库 `figures/` 本地打开） | `reports/2026-11-30_隐私数据管线_结项汇报.html` |
| 正式技术与验收书面报告 | `reports/2026-11-30_隐私数据管线_技术与验收报告.md` |
| GPU 服务器部署与产线交接手册 | `reports/2026-11-30_隐私数据管线_服务器代码与产线交接手册.md` |
| 历史阶段报告 | `reports/` |
| 关键实验与汇报配图 | `figures/` |

### 更新规则（本文件不是日志）

| 变化 | 改哪 |
|---|---|
| 新实验 / 新指标 / 新工作点 | `STATUS.md` + 对应 `experiments/E?.md`（从 `E13` 起顺延） |
| 设计决策或边界变化 | `DECISIONS.md`（append，不删旧理由） |
| 指标定义或评测协议变化 | `METRICS.md` |
| 目录约定、权重或环境变化 | `PATHS.md` + `服务器代码与产线交接手册.md` |
| 仓库结构或硬红线变化 | 本文件（`AGENTS.md`）+ `README.md` |
| 新的对外报告 | `reports/`，并在本文件索引里加一行 |
