# Video Human Privacy Anonymization Pipeline（视频人物隐私匿名化管线）

> **项目状态**：预研、终局验收与工程交接收口已完成（2026-11-30）。主力交付为 **14B 4 步商用向微调引擎（`Wan2.1-VACE-14B-LightX2V`）** + **1.3B 低显存备选权重** + **150 人纯白底站立参考图库** + **Fail-Closed 漏检原脸零透传兜底**。
>
> **仓库定位（一体化交付仓）**：本仓库收录了全周期架构决策、评估口径、完整实验记录（`E0–E12`）、终局交付三件套，以及脱敏解耦后的完整核心源码 `src/`（含推理 CLI、训练器、官方统计门禁/人群审计/9 模型 W5 强攻击者评测套件、依赖清单与图库 JSON 元数据）。大体积模型权重、图库图片与视频数据集**不进 Git**，统一通过环境变量 `$PIPELINE_SHARED` / `$WEIGHTS_DIR` / `$ASSET_BANK_DIR` / `$DATA_ROOT` / `$CACHE_DIR` 挂载（见 [PATHS.md](PATHS.md)）。

---

## 最小入口（按角色 30 秒定位）

| 目标 / 角色 | 第一步去哪 |
|---|---|
| **使用 AI 编程工具（Claude Code / Cursor / Codex / Antigravity）接手开发** | 先让 AI 完整阅读 **[AGENTS.md](AGENTS.md)**（含主力工作点、7 条工程/仓库硬红线与下一棒任务地图；Claude Code 自动识别 [CLAUDE.md](CLAUDE.md)） |
| **工程部署、推理运行与训练复现** | 先读 **[服务器部署与产线交接手册](reports/2026-11-30_隐私数据管线_服务器代码与产线交接手册.md)** 与 **[PATHS.md](PATHS.md)**，再用 `source src/setup_env.sh` + `bash src/smoke_test.sh <sample.mp4>` 跑通首段验证 |
| **10 分钟看懂技术方案、图表与验收结论** | 克隆后本地打开 **[终局汇报交互 HTML](reports/2026-11-30_隐私数据管线_终局汇报报告.html)**（需随仓库内 `figures/` 目录浏览）或读 **[正式技术与验收报告](reports/2026-11-30_隐私数据管线_技术与验收报告.md)** |
| **查看当前最新指标与商业上线前待办** | 读 **[STATUS.md](STATUS.md)** |
| **查阅设计决策、明确边界与完整评估协议** | 读 **[DECISIONS.md](DECISIONS.md)** 与 **[METRICS.md](METRICS.md)** |
| **追溯具体某轮实验的原表与消融细节** | 见 **[experiments/README.md](experiments/README.md)**（终局核心见 `E10`、`E11`、`E12`） |

---

## 快速上手（单命令端到端匿名化）

```bash
# 1) 配置共享只读资产目录与大容量数据盘缓存（严禁写满系统盘 /home 或 /tmp）
export PIPELINE_SHARED=/path/to/shared/video_privacy_anonymization
export CACHE_DIR=/path/to/data_disk/$USER/.cache/video_privacy_anonymization
source src/setup_env.sh

# 2) 运行端到端 CLI（输出 H.264 静音匿名视频 + 三栏对比 + 姿态标签 + 质检报告）
CUDA_VISIBLE_DEVICES=0 python src/cli_anonymize.py \
  --input /path/to/input.mp4 \
  --output /path/to/output_dir \
  --ethnicity-preset chinese \
  --match-mode body_build \
  --auto-caption \
  --prompt-cache "$CACHE_DIR/prompt_cache.pt"

# 或运行一键单窗 GPU 冒烟验收脚本（自动核验 0 泄露、H.264 编码与显存红线）
CUDA_VISIBLE_DEVICES=0 bash src/smoke_test.sh /path/to/input.mp4 /path/to/smoke_out
```

---

## 核心终局指标速览（14B 主力版，训练与测试域零重叠）

| 评估维度 | 实测结果 | 参照与边界口径 |
|---|---|---|
| **单卡推理速度（RTX 4090）** | **28.8–30.4 s / 窗**（49 帧 / 6.1 s），峰值 **21.2 GiB** | 较早期 1.3B（115.1 s）提速约 **4×**；1,145 窗批量生产共 **9.66 GPU-h** |
| **常规跨视频外观隐私**（60 段 × 3 种子） | `body_in` AUC **0.513** / `body_fg` AUC **0.534** | 随机水平 `0.500`；ArcFace 1:1 误认 **0.58%**；同段前后一致 **97.8%** |
| **9 模型预训练强攻击者 W5**（60 段 × 3 种子） | 5 路 RGB/换衣模型压至 **0.519–0.566**（生成库） | 全部低于零像素纯骨架步态下界（**0.607–0.612**）；`PersonViT` 由 `0.817` 降至 **0.519** |
| **漏检兜底隐私底线（Fail-Closed）** | 180 段 Charades + HARPER 6 序列 **0% 原脸透传** | 拦截 `1,080` 未覆盖人脸 + `466` 生成后紧急复检；顺序双 pass 限空间分离多人 |
| **下游从零训练（`YOLO26n-Pose`，1,043 窗）** | 家庭 Box **0.634** / Pose **0.370**；COCO Box **0.133** / Pose **0.063** | 达同量真实视频的 **78.2%–97.5%**（模糊与涂灰基线均为 **0.000**）；纯合成微调仍较真实低 ~20% |
| **下游动作表征（`V-JEPA 2` 探针，1,145 窗）** | 12 类动作 mAP **0.266**（真实视频 `0.276` 的 **96.1%**） | 填回纯背景缺口的 **78.7%**（`+0.0395`，显著过检）；主指标与重度模糊统计打平 |

---

## 仓库目录结构

```text
.
├── README.md                  # 本文件（最小导航与快速上手）
├── AGENTS.md                  # AI 工具接手规范、硬红线、索引与下一棒任务地图
├── CLAUDE.md                  # Claude Code 自动加载软入口（指向 AGENTS.md）
├── STATUS.md                  # 当前主力 14B/1.3B 工作点、终局指标与商业化待办
├── DECISIONS.md               # 全周期架构决策史与明确边界
├── METRICS.md                 # 评估指标定义（常规 ReID / W5 / Fail-Closed / 下游）
├── PATHS.md                   # 通用环境变量布局、模型/数据清单与 GPU 服务器规范
├── RELATED.md                 # 影响决策的关键外部论文与工程事实
├── design/                    # 各阶段设计方案与 P0 生产化攻关清单
├── experiments/               # E0–E12 完整实验记录（重点看 E10 / E11 / E12）
├── reports/                   # 终局汇报 HTML、正式技术与验收报告、交接运维手册及历史阶段报告
├── figures/                   # 关键实验与汇报配图（51 张）
└── src/                       # 核心交付源码（全环境变量路径解耦，零硬编码）
    ├── cli_anonymize.py       # 主力 14B 单命令端到端 CLI
    ├── setup_env.sh           # 环境变量与缓存盘隔离脚本
    ├── smoke_test.sh          # 单窗端到端 GPU 冒烟与 QC 断言脚本
    ├── requirements.txt       # 生产环境冻结依赖清单
    ├── metadata/asset_bank/   # 150 人参考图库轻量 JSON 元数据与缺陷剔除清单
    ├── pipeline/              # 核心运行包（14B 引擎、多人 Fail-Closed、去人脸骨架、图库、模型与路径解析）
    ├── train/                 # Pexels 商用筛片、共享潜空间缓存构建、14B/1.3B 自监督 LoRA 训练器
    └── eval/                  # 官方 60 段门禁（含 gate/）、HARPER 压测、Qwen3-VL 审计、9 模型 W5 与双下游评测
```

---

## 数据集与可视化声明

- **训练数据与评测隔离**：14B / 1.3B 商用向 LoRA 权重仅使用 `open-sora-pexels-45k` 室内单人实拍视频训练；`Charades` 与 `HARPER` 仅用于离线非商用研究评测，未进入任何生成模型权重训练。
- **配图归属说明**：`figures/` 中用于方法对比的局部样例帧来自公开学术评测集（Charades、HARPER、COCO），仅用于非商用技术对比展示，原始数据版权归对应数据集作者所有。
- **商用合规提示**：闭源商业化投产前请按 [STATUS.md](STATUS.md) 与 [技术与验收报告 §9.2](reports/2026-11-30_隐私数据管线_技术与验收报告.md) 完成前置检测器（替换 `AGPL-3.0 YOLO11x`）、人脸模型（InsightFace 权重授权）及素材条款核查。
