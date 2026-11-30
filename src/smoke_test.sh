#!/usr/bin/env bash
# End-to-end single-window GPU smoke test for cli_anonymize.py.
#
# Usage:
#   PIPELINE_SHARED=/path/to/shared/video_privacy_anonymization \
#   CACHE_DIR=/path/to/data_disk/$USER/.cache \
#   CUDA_VISIBLE_DEVICES=0 \
#   bash src/smoke_test.sh /path/to/sample.mp4 [output_dir]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT_VIDEO="${1:?Usage: bash src/smoke_test.sh <input.mp4> [out_dir]}"
OUT_DIR="${2:-${TMPDIR:-/tmp}/privacy_smoke_out}"

source "$SCRIPT_DIR/setup_env.sh"

echo "=== [Smoke Test] Running 1-window GPU CLI anonymization ==="
python -u "$SCRIPT_DIR/cli_anonymize.py" \
  --input "$INPUT_VIDEO" \
  --output "$OUT_DIR" \
  --max-windows 1 \
  --ethnicity-preset chinese \
  --match-mode body_build \
  --auto-caption \
  --prompt-cache "$CACHE_DIR/smoke_prompt_cache.pt"

echo "=== [Smoke Test] Verifying QC invariants ==="
python - "$OUT_DIR" <<'PY'
import json
import os
import subprocess
import sys

out_dir = sys.argv[1]
qc_path = os.path.join(out_dir, "qc_report.json")
mp4_path = os.path.join(out_dir, "anonymized.mp4")
pose_path = os.path.join(out_dir, "pose_labels.json")

assert os.path.isfile(qc_path), f"Missing {qc_path}"
assert os.path.isfile(mp4_path) and os.path.getsize(mp4_path) > 1024, f"Missing/empty {mp4_path}"
assert os.path.isfile(pose_path), f"Missing {pose_path}"

qc = json.load(open(qc_path, encoding="utf-8"))
leaks = qc["privacy_audit"]["post_audit_leaked_faces"]
vram = qc["peak_vram_gib"]
assert leaks == 0, f"Privacy leak detected: post_audit_leaked_faces={leaks}"
assert vram <= 21.5, f"Peak VRAM exceeded guardrail: {vram:.2f} GiB > 21.5 GiB"
assert qc["audio_policy"] == "stripped_silent", f"Unexpected audio policy: {qc['audio_policy']}"

codec = subprocess.check_output(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt", "-of", "csv=p=0", mp4_path],
    text=True,
).strip()
assert "h264" in codec and "yuv420p" in codec, f"Unexpected codec/pix_fmt: {codec}"

print(
    f"[SMOKE PASS] status={qc['status']} | leaks={leaks} | det_ret={qc['det_retention']} "
    f"| vram={vram:.2f} GiB | codec={codec} | caption_mode={qc['caption_mode']}"
)
PY
