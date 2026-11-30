# 目录布局、共享资产清单与 GPU 服务器环境指南

> **使用说明（通用环境变量约定）**：
> 本仓库采用**一体化交付布局**：核心源码、依赖清单与图库轻量元数据位于本仓 `src/`；大体积模型权重、参考图图片与视频数据集**不进 Git**，统一由 `src/pipeline/paths.py` 通过环境变量 `$PIPELINE_SHARED`（只读共享资产目录）、`$WEIGHTS_DIR`、`$ASSET_BANK_DIR`、`$DATA_ROOT`、`$RUNS_DIR` 与 `$CACHE_DIR`（当前用户大容量数据盘可写目录）挂载，适配任意多用户 Linux GPU 服务器或工作站。

---

## 一、GPU 服务器环境与操作规范

- **推荐硬件**：RTX 4090（24 GB 显存）及以上 CUDA GPU（参考实测平台为 4×RTX 4090 24 GB，驱动支持 CUDA 12.6+）。多用户共享服务器跑任务前请先执行 `nvidia-smi` 只占空闲卡，通过 `CUDA_VISIBLE_DEVICES=<id>` 绑定，长任务一律进 `tmux`。
- **缓存与临时目录隔离（防系统盘满载）**：切勿将 HuggingFace / Triton / TorchInductor / Ultralytics 缓存写入空间紧张的系统根分区 `/home` 或 `/tmp`。任何推理、训练与评测启动前请先执行：
  ```bash
  export PIPELINE_SHARED=${PIPELINE_SHARED:-/path/to/shared/video_privacy_anonymization}
  export CACHE_DIR=${CACHE_DIR:-/path/to/data_disk/$USER/.cache/video_privacy_anonymization}
  source src/setup_env.sh
  ```
- **显存并发红线**：14B 推理峰值 `21.16–21.24 GiB`（单张 24 GB 卡一次仅运行 **1 个** 14B 进程）；14B 混合 QLoRA 双卡 DDP 训练峰值 `21.05 GiB`；1.3B 推理 `9.4–12.3 GiB` / 训练 `9.69 GiB`。
- **Python / Conda 环境清单**：

| 环境用途 | 复建方式 / 说明 | 关键依赖 | 适用任务 |
|---|---|---|---|
| **主力推理与训练环境** | 基于 Python 3.10 按 `src/requirements.txt` 安装（先装 PyTorch 2.7.1+cu126，RTX 4090 另需编译 `SageAttention 2.2.0` `sm_89`） | PyTorch 2.7.1+cu126、`diffusers 0.41.0`、`SageAttention 2.2.0`、`bitsandbytes 0.50.2`、`onnxruntime-gpu`、`rtmlib`、`ffmpeg` (`libx264`) | **14B/1.3B 推理、`cli_anonymize.py`、训练、多人兜底、9 模型 W5 与 Qwen3-VL 审计** |
| **统计基准评测环境** | conda `pipeline`（含 `scikit-learn 1.7.2`、`pycocotools`） | 通过 `EVAL_PYTHON` 指定给 `src/eval/run_gate60.sh` | 60 段隐私与姿态统计基准及 `V-JEPA 2` 动作探针评测 |
| **下游姿态环境** | conda `mtd` | `ultralytics 8.4.182` | 下游 `YOLO26n-Pose` 检测与姿态训练/评测 |

> **Conda 迁移注意事项**：Conda 环境 `bin/` 下入口脚本的 shebang 硬编码了安装绝对路径，**切勿直接 `cp -a` Conda 目录到新路径跨机/跨目录迁移**；建议新账号按 `src/requirements.txt` 复建，或直接使用同一原路径下具备只读权限的共享环境。

---

## 二、共享只读目录 `$PIPELINE_SHARED` 资产清单

推荐部署为只读共享根目录（如 `/path/to/shared/video_privacy_anonymization`，统一 `chmod -R a+rX`）：

| 类别 | 交付项 | 推荐挂载路径 | 体积参考 | 说明 |
|---|---|---|---:|---|
| **① 源码与元数据** | `src/` 核心源码 + `requirements.txt` + `metadata/asset_bank/*.json` | 本 Git 仓库 `src/` | `< 1 MB` | **必交**，全环境变量解耦 |
| **② 自研 LoRA 权重** | 14B 主力 `wan21_vace_14b_lora.pt` + 1.3B 轻量 `wan21_vace_13b_lora.pt` | `$PIPELINE_SHARED/weights/lora/` | `202 MB` | **必交**（913 段 Pexels-45k 跨帧自监督训练成果） |
| **② 参考图库图片** | 150 张清洁站立纯白底人像 + `manifest.json` + `anatomy_denylist.json` | `$PIPELINE_SHARED/asset_bank/` | `207 MB` | **必交**（DWPose 双脚踝质检与人工复核净池） |
| **③ 推理必用权重** | `wan2.1-vace-14b-lightx2v-gguf`（内含 Diffusers FP8）、`wan2.1-vace-1.3b`（含共享 VAE/UMT5，同时作为 1.3B 备选底座）、`dwpose/dw-ll_ucoco_384.onnx`、`qwen3-vl-8b-instruct`、`yolo11x.pt`、`sam2.1-hiera-small/`、`insightface/`、`osnet/` | `$PIPELINE_SHARED/weights/` | `~53 GB` | 运行 `src/cli_anonymize.py` 全部必需权重（`engine_14b.py` 优先读 `14b` 目录，若其内部缺少有效 `vae`/`text_encoder` 软链则自动回退 `1.3b` 目录） |
| **③ 评测与扩库权重** | `vitpose-base-simple/`、`dinov2-base/`、`sdxl-base-1.0/`、`yolo26/`、`w5_attackers/`、`vjepa2-vitl-fpc64-256/` | `$PIPELINE_SHARED/weights/` | `~10 GB` | 用于资产库扩容、60 段统计基准、9 模型 W5 强重识别与双下游评测 |
| **③ 商用训练数据与缓存** | 913 段共享潜空间缓存（`selfref_latents/`，16 GB）+ `pexels_45k/`（105 GB） | `$PIPELINE_SHARED/training_data/` | `121 GB` | 商用向训练与 `P0-1b` 多人续训 |
| **③ 离线评测集（非商用）** | `charades/`（15 GB）、`harper/`（24 GB）、`coco/`（20 GB） | `$PIPELINE_SHARED/eval_data/` | `59 GB` | **仅限离线非商用研究评测**，严禁进入商用训练 |

> - `$PIPELINE_SHARED/weights/w5_attackers/` 包含 9 模型强攻击者权重与代码：`OpenGait/`、`opengait_ckpts/`（5 个步态/BigGait 权重）、`solider_base_224/`、`hap_transreid_pretrain_vit_base_patch16_256_128/`、`personvit-reid-msmt17-vit-s/`。
> - **离线评测/下游复现前置说明**：`src/eval/{eval_gate60.py,run_gate60.sh,audit_qwen60.py,eval_w5_attackers.py}` 额外读取 `$RUNS_DIR` 下的预构建基准清单与原片特征（`subsets/charades_e2r.json`、`bench/w1_prep/`、`E2R/`、`bench/w2/`）；`src/eval/eval_downstream_vjepa.py` 负责提取 V-JEPA 2 特征（线性探针 `e4b_probe.py` 与 1,145 窗批量生成脚本属阶段离线基准工具，未纳入主力交付 `src/`）。

---

## 三、`src/` 核心代码模块索引

```text
src/
├── cli_anonymize.py                # 主力 14B 单命令端到端 CLI（支持 --input/--video 与 --output/--out-dir）
├── setup_env.sh                    # 环境变量与缓存隔离脚本
├── smoke_test.sh                   # 单窗端到端 GPU 冒烟与 QC 断言脚本
├── requirements.txt                # 生产环境冻结依赖清单
├── metadata/asset_bank/
│   ├── manifest.json               # 160 条生成元数据（含 150 条 anatomy_ok==True 净池）
│   └── anatomy_denylist.json       # 10 条人工/几何终审剔除清单
├── pipeline/
│   ├── paths.py                    # 全仓唯一环境变量路径解析中心
│   ├── engine_14b.py               # Wan2.1-VACE-14B-LightX2V FP8 + 旁路 bf16 LoRA + 时间步门控引擎
│   ├── multiperson_failclosed.py   # ByteTrack + SAM 2.1 分轨、三档朝向、Fail-Closed 模糊与 ArcFace 复核
│   ├── wholebody_pose.py           # GPU ORT DWPose 133 点提取（68 点人脸硬清零与断言）
│   ├── asset_bank.py               # 150 人图库加载、扩容生成、几何扫描与抗弯腰体型采样器
│   ├── models.py                   # YOLO11x / SAM 2.1 / SCRFD+ArcFace / ViTPose / OSNet / DINOv2 封装
│   ├── lora.py                     # 旁路 LoRA 注入、加载与缩放工具
│   ├── skeleton.py                 # 身体/脚部/手部骨架绘制
│   ├── anonymize.py                # 粗掩码膨胀与区域模糊/马赛克原语
│   ├── video_io.py                 # 480p 面积封顶、视频窗读取、帧格式转换
│   ├── metrics.py & metrics_video.py # 检测/姿态 AP、KD-DINOv2、视频 ReID 指标
│   └── third_party/osnet.py        # OSNet-x1.0 骨干网络
├── train/
│   ├── filter_pexels.py            # Pexels-45k 流式解压与室内单人筛选
│   ├── cache_selfref.py            # Self-Reference 跨帧 SAM 纯白抠图与共享潜空间缓存
│   └── train_selfref_lora.py       # 14B NF4+FP8 混合 / 1.3B bf16 多卡 DDP LoRA 训练器
└── eval/
    ├── gate/                       # 60 段×3 种子聚类 bootstrap 统计评测包
    ├── predict.py & score_run_metrics.py # 冻结评测模型特征提取与单 run 指标聚合
    ├── eval_gate60.py & run_gate60.sh    # 60 段×3 种子生成、Fail-Closed 汇总与基准打分
    ├── eval_harper.py              # HARPER 四足机器人 6 序列压测
    ├── audit_qwen60.py             # 60 段×3 种子 Qwen3-VL 人群属性与公平性审计
    ├── eval_w5_attackers.py        # 9 模型预训练换衣/步态 W5 强重识别套件
    ├── eval_downstream_pose.py     # 下游 YOLO26n-Pose 微调/从零训练评测
    ├── eval_downstream_vjepa.py & features_vjepa.py # 下游 V-JEPA 2 动作探针特征提取
    └── prompt_ablation.py          # Prompt 消融评测脚本
```

---

## 四、研发阶段实验分支与历史产物溯源

如需对照 `experiments/E0–E12` 追溯历史数据，原开发阶段的核心分支与逻辑产物对应关系如下（仅供实验复核，新开发请直接基于本仓 `src/`）：

- **交付发布基线**：由 Stage 1–3B 冻结基线（`proto_v2 @ 70d53f7`）合并 Track A/B 多人与 Fail-Closed 加固（`p0_prod @ 785a5f7`）及 Track C 60 段人群审计与 9 模型 W5（`p0_w5_audit @ 47d3bc6`）后脱敏重构进入本仓 `src/`；
- **历史实验阶段**：E0–E6 早期 1.3B 基线（`main @ afa3ab2`、`w1_prep`、`w2_gen`、`w3_e4b`）、E7 早期原型阶段（`proto_v1 @ 00ec4f8`）与 E8–E12 阶段实验记录均完整归档于 `experiments/`。
