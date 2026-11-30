#!/usr/bin/env bash
# Official 60-Clip (20-Subject) x 3-Seed Statistical Gate Runner.
#
# Usage:
#   source src/setup_env.sh
#   EVAL_PYTHON=/path/to/pipeline_env/bin/python \
#   RUNS_DIR=/path/to/eval_runs \
#   bash src/eval/run_gate60.sh --gpu 0 --out-root "$RUNS_DIR/gate60_eval"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

GPU_ID=""
GATE_ROOT=""
N_BOOT=10000
RUN_PREFIX="flagship_14b"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      GPU_ID="$2"
      shift 2
      ;;
    --out-root)
      GATE_ROOT="$2"
      shift 2
      ;;
    --n-boot)
      N_BOOT="$2"
      shift 2
      ;;
    --run-prefix)
      RUN_PREFIX="$2"
      shift 2
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

if [ -z "$GPU_ID" ]; then
  echo "Usage: $0 --gpu <id> [--out-root <dir>] [--n-boot 10000] [--run-prefix flagship_14b]" >&2
  exit 1
fi

source "$SRC_ROOT/setup_env.sh"

GATE_ROOT="${GATE_ROOT:-$RUNS_DIR/gate60_eval}"

PY="${EVAL_PYTHON:-python}"
SUB_OLD="${SUB_OLD:-$RUNS_DIR/subsets/charades_e2r.json}"
SUB_NEW="${SUB_NEW:-$RUNS_DIR/bench/w1_prep/subset_30_59.json}"
OLD_RAW_IMAGES="${OLD_RAW_IMAGES:-$RUNS_DIR/E2R/images/e2r_raw}"
NEW_RAW_IMAGES="${NEW_RAW_IMAGES:-$RUNS_DIR/bench/w1_prep/frames}"
OLD_RAW_PREDS="${OLD_RAW_PREDS:-$RUNS_DIR/E2R/preds/e2r_raw}"
NEW_RAW_ROOT="${NEW_RAW_ROOT:-$RUNS_DIR/bench/w1_prep/preds_orig}"

run_one() {
  local run=$1
  local kind=$2
  local rdir="$GATE_ROOT/$run"
  if [ -f "$rdir/emb/dino.npy" ] && [ -f "$rdir/metrics.json" ]; then
    echo "[SKIP] $run already predicted & metered"
    return 0
  fi
  if [ ! -d "$rdir/images/$run" ]; then
    echo "[ERROR] Missing generated images dir: $rdir/images/$run (run src/eval/eval_gate60.py first)" >&2
    return 1
  fi
  local sub="$SUB_OLD"
  local raw_img_src="$OLD_RAW_IMAGES"
  local -a extra=()
  if [ "$kind" = "new30" ]; then
    sub="$SUB_NEW"
    raw_img_src="$NEW_RAW_IMAGES"
    extra=(--raw-preds-root "$NEW_RAW_ROOT")
  fi
  mkdir -p "$rdir/preds"
  local raw_link="$rdir/images/e2r_raw"
  local created_link=0
  if [ -L "$raw_link" ] && [ ! -e "$raw_link" ]; then
    rm -f "$raw_link"
  fi
  if [ ! -e "$raw_link" ]; then
    ln -s "$raw_img_src" "$raw_link"
    created_link=1
  fi
  echo "[GPU $GPU_ID] predict.py -> $run ($kind)"
  PYTHONPATH="$SRC_ROOT${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES=$GPU_ID "$PY" -u "$SCRIPT_DIR/predict.py" \
    --data charades_e2r --tasks det,pose,face,body,body_in,dino \
    --methods "$run" --subset "$sub" \
    --images-root "$rdir/images" --preds-root "$rdir/preds" \
    > "$rdir/predict.log" 2>&1 || {
      if [ "$created_link" = "1" ] && [ -L "$raw_link" ]; then rm -f "$raw_link"; fi
      return 1
    }
  if [ "$created_link" = "1" ] && [ -L "$raw_link" ]; then
    rm -f "$raw_link"
  fi

  echo "[GPU $GPU_ID] score_run_metrics.py -> $run ($kind)"
  PYTHONPATH="$SRC_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -u "$SCRIPT_DIR/score_run_metrics.py" \
    --run "$run" --preds-root "$rdir/preds" --out "$rdir" --subset "$sub" "${extra[@]}" \
    > "$rdir/metrics.log" 2>&1
  cat "$rdir/metrics.log"
}

for s in 0 1000 2000; do
  run_one "${RUN_PREFIX}_s${s}_old30" "old30"
  run_one "${RUN_PREFIX}_s${s}_new30" "new30"
done

CFG="$GATE_ROOT/gate60_config.json"
cat <<JSON > "$CFG"
{
  "name": "flagship_14b_gate60_vs_r0",
  "old_subset": "$SUB_OLD",
  "new_subset": "$SUB_NEW",
  "old_raw": "$OLD_RAW_PREDS",
  "new_raw": "$NEW_RAW_ROOT/e2r_raw",
  "require_new": true,
  "recipes": {
    "R0": [
      {"seed": 0,    "old": "$RUNS_DIR/bench/w2/e2r_nc_s10000_st30",    "new": "$RUNS_DIR/bench/w2/e2r_nc_w2_r0_s0_n30"},
      {"seed": 1000, "old": "$RUNS_DIR/bench/w2/e2r_nc_s10000_st30_s1", "new": "$RUNS_DIR/bench/w2/e2r_nc_w2_r0_s1_n30"},
      {"seed": 2000, "old": "$RUNS_DIR/bench/w2/e2r_nc_s10000_st30_s2", "new": "$RUNS_DIR/bench/w2/e2r_nc_w2_r0_s2_n30"}
    ],
    "R3": [
      {"seed": 0,    "old": "$RUNS_DIR/bench/w2/e2r_nc_w2_r3_s0", "new": "$RUNS_DIR/bench/w2/e2r_nc_w2_r3_s0_n30"},
      {"seed": 1000, "old": "$RUNS_DIR/bench/w2/e2r_nc_w2_r3_s1", "new": "$RUNS_DIR/bench/w2/e2r_nc_w2_r3_s1_n30"},
      {"seed": 2000, "old": "$RUNS_DIR/bench/w2/e2r_nc_w2_r3_s2", "new": "$RUNS_DIR/bench/w2/e2r_nc_w2_r3_s2_n30"}
    ],
    "Flagship_14B": [
      {"seed": 0,    "old": "$GATE_ROOT/${RUN_PREFIX}_s0_old30",    "new": "$GATE_ROOT/${RUN_PREFIX}_s0_new30"},
      {"seed": 1000, "old": "$GATE_ROOT/${RUN_PREFIX}_s1000_old30", "new": "$GATE_ROOT/${RUN_PREFIX}_s1000_new30"},
      {"seed": 2000, "old": "$GATE_ROOT/${RUN_PREFIX}_s2000_old30", "new": "$GATE_ROOT/${RUN_PREFIX}_s2000_new30"}
    ]
  },
  "thresholds": {
    "privacy_delta": 0.02,
    "pose_margin": -0.02,
    "det_margin": -0.01,
    "kd_margin": 0.03
  }
}
JSON

echo "=== Running Official 60-Clip 20-Subject ${N_BOOT}-Bootstrap Gate ==="
OUT_GATE="$GATE_ROOT/gate_out"
mkdir -p "$OUT_GATE"
PYTHONPATH="$SRC_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m eval.gate.run_gate \
  --config "$CFG" --out "$OUT_GATE" --n-boot "$N_BOOT" \
  2>&1 | tee "$OUT_GATE/gate60.log"

echo "=== Aggregating 180-Clip Privacy Audit Summary ==="
"$PY" - "$GATE_ROOT" "$RUN_PREFIX" <<'PY'
import glob, json, os, sys
from collections import Counter

gate_root, run_prefix = sys.argv[1], sys.argv[2]
meta_paths = sorted(glob.glob(os.path.join(gate_root, f"{run_prefix}_s*", "clip_meta", "*.json")))
summary = {
    "n_clip_metas": len(meta_paths),
    "total_orig_faces_detected": 0,
    "total_uncovered_faces_blurred": 0,
    "total_blur_only_frames": 0,
    "total_suspect_boxes_blurred": 0,
    "total_pre_emergency_leaked_faces": 0,
    "total_emergency_blurs_applied": 0,
    "total_post_audit_leaked_faces": 0,
    "max_peak_vram_gib": 0.0,
    "multi_track_clip_count": 0,
    "view_mode_counts_primary": Counter(),
    "view_mode_counts_all_tracks": Counter(),
    "by_run": {},
}
for mp in meta_paths:
    m = json.load(open(mp, encoding="utf-8"))
    run_name = os.path.basename(os.path.dirname(os.path.dirname(mp)))
    pa = m.get("privacy_audit", {})
    summary["total_orig_faces_detected"] += int(pa.get("n_orig_faces_detected", 0))
    summary["total_uncovered_faces_blurred"] += int(pa.get("n_uncovered_faces_blurred", 0))
    summary["total_blur_only_frames"] += int(pa.get("n_blur_only_frames", 0))
    summary["total_suspect_boxes_blurred"] += int(pa.get("n_suspect_boxes_blurred", 0))
    summary["total_pre_emergency_leaked_faces"] += int(pa.get("pre_emergency_leaked_faces", 0))
    summary["total_emergency_blurs_applied"] += int(pa.get("emergency_blurs_applied", 0))
    summary["total_post_audit_leaked_faces"] += int(pa.get("post_audit_leaked_faces", 0))
    summary["max_peak_vram_gib"] = max(summary["max_peak_vram_gib"], float(m.get("peak_vram_gib", 0.0)))
    if int(m.get("n_tracks", 0)) >= 2:
        summary["multi_track_clip_count"] += 1
    vm_p = m.get("view_mode") or ("full_back" if m.get("is_back") else "front")
    summary["view_mode_counts_primary"][vm_p] += 1
    for ta in m.get("track_assets", []):
        vm_t = ta.get("view_mode") or ("full_back" if ta.get("is_back") else "front")
        summary["view_mode_counts_all_tracks"][vm_t] += 1
    rb = summary["by_run"].setdefault(run_name, {"n_clips": 0, "post_audit_leaked_faces": 0, "multi_track_clips": 0})
    rb["n_clips"] += 1
    rb["post_audit_leaked_faces"] += int(pa.get("post_audit_leaked_faces", 0))
    if int(m.get("n_tracks", 0)) >= 2:
        rb["multi_track_clips"] += 1

summary["view_mode_counts_primary"] = dict(summary["view_mode_counts_primary"])
summary["view_mode_counts_all_tracks"] = dict(summary["view_mode_counts_all_tracks"])
out_p = os.path.join(gate_root, "privacy_audit_180clip_summary.json")
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("WROTE ->", out_p)
PY
