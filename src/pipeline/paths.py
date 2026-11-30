"""Unified environment-variable path resolution for Video Human Privacy Anonymization Pipeline.

All external asset, weight, dataset, cache, and output paths are injected through environment
variables so the codebase contains zero machine-specific or user-specific paths.

Key environment variables:
  PIPELINE_SHARED   : Read-only shared assets root (weights/, asset_bank/, training_data/, eval_data/)
  WEIGHTS_DIR       : Model weights root (default: $PIPELINE_SHARED/weights)
  ASSET_BANK_DIR    : Reference identity bank root (default: $PIPELINE_SHARED/asset_bank)
  DATA_ROOT         : Base root for datasets (default: $PIPELINE_SHARED)
  TRAINING_DATA_DIR : Commercial training data root (default: $DATA_ROOT/training_data)
  EVAL_DATA_DIR     : Offline non-commercial eval datasets root (default: $DATA_ROOT/eval_data)
  RUNS_DIR          : Writable outputs & benchmark runs directory (default: ./runs)
  CACHE_DIR         : Writable cache directory on large data disk (default: ./cache)
  LORA_14B_PATH     : Override flagship 14B LoRA checkpoint path
  LORA_13B_PATH     : Override lightweight 1.3B LoRA checkpoint path
"""
import json
import os

PIPELINE_SHARED = os.environ.get("PIPELINE_SHARED", "/path/to/shared/video_privacy_anonymization")
WEIGHTS = os.environ.get("WEIGHTS_DIR", os.path.join(PIPELINE_SHARED, "weights"))
ASSET_BANK_DIR = os.environ.get("ASSET_BANK_DIR", os.path.join(PIPELINE_SHARED, "asset_bank"))
DATA_ROOT = os.environ.get("DATA_ROOT", PIPELINE_SHARED)
TRAINING_DATA = os.environ.get("TRAINING_DATA_DIR", os.path.join(DATA_ROOT, "training_data"))
EVAL_DATA = os.environ.get("EVAL_DATA_DIR", os.path.join(DATA_ROOT, "eval_data"))
RUNS = os.environ.get("RUNS_DIR", os.path.abspath("runs"))
CACHE_DIR = os.environ.get("CACHE_DIR", os.path.abspath("cache"))
TMP_DIR = os.environ.get("TMPDIR", os.path.join(CACHE_DIR, "tmp"))

# ---- Model & LoRA weights ----
VACE_14B_DIR = os.path.join(WEIGHTS, "wan2.1-vace-14b-lightx2v-gguf")
VACE_14B_FP8 = os.path.join(
    VACE_14B_DIR, "Wan2.1_T2V_14B_LightX2V_StepCfgDistill_VACE-FP8_e4m3fn.safetensors"
)
VACE_13B_DIR = os.path.join(WEIGHTS, "wan2.1-vace-1.3b")
DEFAULT_14B_LORA = os.environ.get(
    "LORA_14B_PATH", os.path.join(WEIGHTS, "lora", "wan21_vace_14b_lora.pt")
)
DEFAULT_13B_LORA = os.environ.get(
    "LORA_13B_PATH", os.path.join(WEIGHTS, "lora", "wan21_vace_13b_lora.pt")
)
DWPOSE_ONNX = os.path.join(WEIGHTS, "dwpose", "dw-ll_ucoco_384.onnx")
QWEN_VL_DIR = os.path.join(WEIGHTS, "qwen3-vl-8b-instruct")
SDXL_DIR = os.path.join(WEIGHTS, "sdxl-base-1.0")
VJEPA2_DIR = os.path.join(WEIGHTS, "vjepa2-vitl-fpc64-256")
W5_ATTACKERS_DIR = os.path.join(WEIGHTS, "w5_attackers")
YOLO11X_PT = os.path.join(WEIGHTS, "yolo11x.pt")
YOLO26_DIR = os.path.join(WEIGHTS, "yolo26")

# ---- Commercial training data & offline non-commercial eval datasets ----
PEXELS_DIR = os.path.join(TRAINING_DATA, "pexels_45k")
SELFREF_LATENTS_DIR = os.path.join(TRAINING_DATA, "selfref_latents")

COCO_ROOT = os.path.join(EVAL_DATA, "coco")
COCO_VAL_IMG = os.path.join(COCO_ROOT, "val2017")
COCO_VAL_KPT = os.path.join(COCO_ROOT, "annotations", "person_keypoints_val2017.json")
CHARADES_ROOT = os.path.join(EVAL_DATA, "charades")
CHARADES_VIDEOS = os.path.join(CHARADES_ROOT, "videos")
CHARADES_TEST_VIDEOS = os.path.join(CHARADES_ROOT, "videos_test")
CHARADES_SUBSET = os.path.join(CHARADES_ROOT, "subset_E2.csv")
HARPER_ROOT = os.path.join(EVAL_DATA, "harper")
HARPER_TEST_IMAGES = os.path.join(HARPER_ROOT, "harper", "test", "images")

# ---- Benchmark / evaluation workspace subdirectories (under $RUNS_DIR) ----
SUBSET_E0 = os.path.join(RUNS, "subsets", "coco_val_e0.json")
SUBSET_E2 = os.path.join(RUNS, "subsets", "charades_e2.json")
SUBSET_E2R = os.path.join(RUNS, "subsets", "charades_e2r.json")
E0_DIR = os.path.join(RUNS, "E0")
E0_MASKS = os.path.join(E0_DIR, "masks")
E1_DIR = os.path.join(RUNS, "E1")
E2_DIR = os.path.join(RUNS, "E2")
E2_MASKS = os.path.join(E2_DIR, "masks")
E2R_DIR = os.path.join(RUNS, "E2R")
E2R_MASKS = os.path.join(E2R_DIR, "masks")
BENCH_DIR = os.path.join(RUNS, "bench")
E4_DIR = os.path.join(RUNS, "E4")

METHODS = [
    "raw", "face_blur_l", "face_blur_h", "body_blur_l", "body_blur_h",
    "pixelate_l", "pixelate_h", "black", "gray_skeleton",
]
E2_BASELINES = ["e2_raw", "e2_body_blur_h", "e2_gray_skeleton"]
E2_METHODS = E2_BASELINES + ["e2_vace_full"]
E2R_BASELINES = ["e2r_raw", "e2r_body_blur_h", "e2r_gray_skeleton"]
E2R_METHODS = E2R_BASELINES + ["e2r_nc_s10000"]

DATA = {
    "coco": dict(subset=SUBSET_E0, raw="raw", masks=E0_MASKS),
    "charades": dict(
        subset=SUBSET_E2, raw="e2_raw", masks=E2_MASKS, out=E2_DIR,
        baselines=E2_BASELINES, methods=E2_METHODS,
    ),
    "charades_e2r": dict(
        subset=SUBSET_E2R, raw="e2r_raw", masks=E2R_MASKS, out=E2R_DIR,
        baselines=E2R_BASELINES, methods=E2R_METHODS,
    ),
}

# ---- Optional per-run image/prediction root overrides (used by eval/predict.py) ----
IMAGE_ROOT = None
PREDS_ROOT = None


def set_roots(images_root=None, preds_root=None):
    global IMAGE_ROOT, PREDS_ROOT
    if images_root:
        IMAGE_ROOT = images_root
    if preds_root:
        PREDS_ROOT = preds_root


def exp_dir(method: str) -> str:
    if method.startswith("e2r_"):
        return E2R_DIR
    if method.startswith("e2_"):
        return E2_DIR
    if method.startswith("e1_"):
        return E1_DIR
    return E0_DIR


def base_method(method: str) -> str:
    for prefix in ("e2r_", "e2_", "e1_"):
        if method.startswith(prefix):
            return method[len(prefix):]
    return method


def image_path(method: str, file_name: str) -> str:
    if method == "raw":
        return os.path.join(COCO_VAL_IMG, file_name)
    stem = os.path.splitext(file_name)[0] + ".png"
    if IMAGE_ROOT:
        return os.path.join(IMAGE_ROOT, method, stem)
    return os.path.join(exp_dir(method), "images", method, stem)


def preds_dir(method: str) -> str:
    if PREDS_ROOT:
        return os.path.join(PREDS_ROOT, method)
    return preds_dir_prod(method)


def preds_dir_prod(method: str) -> str:
    return os.path.join(exp_dir(method), "preds", method)


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
