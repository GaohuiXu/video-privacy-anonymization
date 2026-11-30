# 目录布局、资产清单与 GPU 服务器环境指南

> **使用说明（通用环境变量约定）**：
> 本仓库按**方案 A（一体化交付仓）**组织：核心源码、依赖清单与轻量元数据进 Git `src/`；大体积模型权重、参考图图片与视频数据集**不进 Git**，统一通过环境变量 `$PIPELINE_SHARED`（只读共享资产目录）、`$DATA_ROOT`（大容量数据盘）与 `$CACHE_DIR`（当前用户可写缓存目录）挂载，适配任意多用户 Linux GPU 服务器或工作站。

---

## 一、GPU 服务器环境与操作规范（当前主力 14B / 1.3B）

- **推荐硬件**：RTX 4090（24 GB 显存）及以上 CUDA GPU（参考实测平台为 4×RTX 4090 24 GB，驱动支持 CUDA 12.6+）。多用户共享服务器跑任务前请先执行 `nvidia-smi` 只占空闲卡，通过 `CUDA_VISIBLE_DEVICES=<id>` 绑定，长任务一律进 `tmux`。
- **缓存与临时目录隔离（防系统盘满载）**：切勿将 HuggingFace / Triton / TorchInductor 缓存写入空间紧张的系统根分区 `/home` 或 `/tmp`。任何推理、训练与评测启动前请先导出环境变量指向大容量数据盘的自有目录：
  ```bash
  export PIPELINE_SHARED=${PIPELINE_SHARED:-/path/to/shared/privacy_pipeline_v2}
  export CACHE_DIR=${CACHE_DIR:-/path/to/data_disk/$USER/.cache}
  export HF_HOME="$CACHE_DIR/hf"
  export PIP_CACHE_DIR="$CACHE_DIR/pip"
  export TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/inductor"
  export TRITON_CACHE_DIR="$CACHE_DIR/triton"
  export TMPDIR="$CACHE_DIR/tmp"
  mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR"
  ```
- **显存并发红线**：14B 推理峰值 `21.16–21.24 GiB`（单张 24 GB 卡一次仅运行 **1 个** 14B 进程）；14B 混合 QLoRA 双卡 DDP 训练峰值 `21.05 GiB`；1.3B 推理 `9.4–12.3 GiB` / 训练 `9.69 GiB`。
- **Conda 环境清单**：

| 环境用途 | 推荐路径 / 名称 | 关键依赖 | 适用任务 |
|---|---|---|---|
| **主力环境（14B/1.3B）** | `$PIPELINE_SHARED/envs/proto_v2`（或按 `requirements_proto_v2.txt` 复建） | Python 3.10、PyTorch 2.7.1+cu126、`diffusers 0.41.0`、`SageAttention 2.2.0`（RTX 4090 `sm_89`）、`bitsandbytes 0.50.2`、`onnxruntime-gpu` | **14B/1.3B 推理、CLI v2、训练、多人兜底、9 模型 W5 与 Qwen3-VL 审计** |
| **门禁评测环境** | conda `pipeline`（含 `scikit-learn 1.7.2`） | 官方门禁与 V-JEPA 2 依赖 | 官方 60 段门禁指标与 `V-JEPA 2` 动作探针评测 |
| **下游姿态环境** | conda `mtd` | `ultralytics 8.4.182` | 下游 `YOLO26n-Pose` 检测与姿态训练/评测 |

---

## 二、方案 A 交付资产分类清单

| 类别 | 交付项 | 推荐挂载路径 | 必要性与说明 |
|---|---|---|---|
| **① 源码与配置** | `release/v2-14b-p0` 核心源码 + `requirements_proto_v2.txt` + `asset_bank_v3/{manifest.json,anatomy_denylist.json}` | 本 Git 仓库 `src/` | **必交**（代码统一通过环境变量读取路径） |
| **② 自研 LoRA 权重** | 14B 主力 `v2_14b_step_01000.pt` + 1.3B 轻量 `v2_13b_step_03000.pt` | `$PIPELINE_SHARED/weights/lora/` | **必交**（913 段 Pexels-45k 跨帧自监督训练成果，不可替代） |
| **② 资产库 v3 图片** | 150 张清洁站立纯白底人像 + 元数据 | `$PIPELINE_SHARED/asset_bank_v3/` | **必交**（经 DWPose 双脚踝质检与人工复核） |
| **③ 公开底座与审计权重** | `wan2.1-vace-14b-lightx2v-gguf`（内含 Diffusers FP8）、`wan2.1-vace-1.3b`、`dwpose/dw-ll_ucoco_384.onnx`、`qwen3-vl-8b-instruct`、`w5_attackers/`、`vjepa2-vitl-fpc64-256` | `$PIPELINE_SHARED/weights/` | 公开开源权重，共享只读盘可免重复下载 |
| **③ 商用训练数据与缓存** | 913 段共享潜空间缓存（16 GB）+ `pexels_45k/`（80 GB 源视频 + 5,432 段室内 MP4） | `$PIPELINE_SHARED/training_data/` | 用于复现训练或 `P0-1b` 多人续训 |
| **③ 离线评测集（非商用）** | `charades/`（60 段门禁 + E4 test 1,863 段）、`harper/`（四足机器人 6 序列）、`coco/` | `$PIPELINE_SHARED/eval_data/` | 仅用于离线非商用研究评测，严禁用于商用训练 |

> 具体合并与只读目录部署命令见 [服务器代码与产线交接手册 §2](reports/2026-11-30_隐私数据管线_服务器代码与产线交接手册.md)。

---

## 三、开发分支与逻辑产物目录树（供实验溯源）

### 3.1 最新主力与 P0 攻关分支（11-24 至 11-30）

- **Stage 1–3B 冻结基线**：分支 `proto_v2 @ 70d53f7`（基于 `proto_v1`）。
- **Track A/B 最新交付分支**：分支 `p0_prod @ 785a5f7`（基于 `proto_v2 @ 70d53f7`），含 `multiperson_failclosed.py`、`step40_prompt_ablation.py`、`step41_{smoke_p0,gate60_p0,harper_p0}.py`、`step41_eval_gate60_p0.sh`，及升级版 `wholebody_pose.py`、`asset_bank_v3.py`、`vace14b_engine.py`、`cli_anonymize_v2.py`。
- **Track C 审计分支**：分支 `p0_w5_audit @ 47d3bc6`（基于 `proto_v2 @ 70d53f7`），含 `step42_qwen_audit60.py`、`step43_w5_formal.py`。
- **预训练 W5 攻击者权重**（`$PIPELINE_SHARED/weights/w5_attackers/`）：`OpenGait/`、`opengait_ckpts/`（5 个步态/BigGait 权重）、`solider_base_224/`、`hap_transreid_pretrain_vit_base_patch16_256_128/`、`personvit-reid-msmt17-vit-s/`。
- **核心产物结构（`$RUNS_DIR/proto_v2/`）**：
  - Stage 1–3A：`bench_13b_accel/`、`bench_vace_14b_lightx2v/`、`step21_wholebody/`、`dwpose_cache/` & `dwpose_cache_new30/`、`asset_bank_v3/`（150 净池）、`selfref_cache_v3/latents/`（913 段 16 GB）、`selfref_lora/{smoke_13b,smoke_14b_nf4,stage3_14b_v3_early,stage3_13b_v3}/`、`step30_14b_gating/`、`step33_stage3_eval/`、`step34_eval30_14b/`、`step34_backview_fix/`；
  - Stage 3B 终局：`cli_v2_demo_O8T6G/`、`step36_harper_v2/`、`stage3b_gate60/`（180 段 + `gate_out/` + `arcface_60clip_3seed.json`）、`step38_strong_attacker/`、`stage3b_e4_gen/`（1,145 窗 2.2 GB + `qc_manifest_1145.json` + `results_e4b_v2_14b.json`）、`stage3b_pose/`（8 组 `yolo26n-pose` 权重与 `stage3b_pose_results_both.json`）、`stage3b_figs/`；
  - Stage 3C P0 闭环：`p0_sprint/`（`run_weekend_queue.sh`、`logs/`、`p05_prompt_ablation/`、`smoke_p0/`、`p03_qwen_audit60/`、`p03_w5_formal/`、`p01_p02_gate60/`、`p01_p02_harper/`；全量 4 阶段已于 11-27 21:19 `EXIT_CODE=0` 完成）。

### 3.2 历史分支与早期产物（仅供实验复核，不再开发）

- **原主分支（E0–E6 1.3B 基线）**：`main @ afa3ab2`（含 `gen_e2r.py`、`train_e2r.py`、`predict.py`、`evaluate_e2.py`、`bench.py`、`probe_metrics.py`、`prepare_e4.py`、`features_e4.py`、`probe_e4.py`）。
- **一周原型冲刺分支（E7）**：`proto_v1 @ 00ec4f8`，产物位于 `$RUNS_DIR/proto_v1/`（`asset_bank_v2/`、`day1/`、`day3_speed/`、`day3_dual/`、`day4_pose/`、`day6_privacy/`、`day6_harper/`、`day6_bodybuild_ab/`、`cli_demo_cn/`）。
- **早期运行产物（`$RUNS_DIR/`）**：`E2R/{images,masks,preds,cache_nc,lora/nc/step_01000..14000.pt,results.md,profile_c0}`、`bench/{repro_wp50,noise_s1s2,a2_st30,probe_metrics,pilot_knobs,annot_color,w0}`、`E4/{split.json,train_meta,test_meta,features,results_main.json,results_ref157.json,per_class_ap.csv}`。
