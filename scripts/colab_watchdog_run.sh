#!/usr/bin/env bash
# Watchdog runner for TC-Lite on Google Colab CLI:
#   1. Ensures results are written to Google Drive (/content/drive/MyDrive/tc_lite_experiments)
#   2. Downloads summary JSON/CSV back to local temp (optional) or pushes lightweight summary
#   3. ALWAYS stops the Colab session on exit (success, error, or interrupt) to save compute units.

set -euo pipefail

SESSION="${1:-tc-lite}"
MODEL_ID="${2:-Qwen/Qwen2.5-1.5B-Instruct}"
NUM_CASES="${3:-12}"
NUM_DISTRACTORS="${4:-160}"
RUN_TAG="${5:-$(date +%Y%m%d_%H%M%S)}"
DRIVE_DIR="/content/drive/MyDrive/tc_lite_experiments/run_${RUN_TAG}"
LOCAL_OUT="${6:-/tmp/tc_lite_run_${RUN_TAG}}"

cleanup() {
  local exit_code=$?
  echo "[watchdog] Releasing Colab session '${SESSION}' (exit_code=${exit_code})..."
  colab stop "${SESSION}" || true
  echo "[watchdog] Session '${SESSION}' stopped."
  exit "${exit_code}"
}
trap cleanup EXIT INT TERM

echo "[watchdog] Running TC-Lite on session=${SESSION}, model=${MODEL_ID}, run_tag=${RUN_TAG}"

# 1. Mount Google Drive (best-effort; falls back to /content/results if Drive mount needs interactive auth)
colab drivemount --session "${SESSION}" /content/drive 2>&1 || echo "[watchdog] drivemount skipped/failed, will download results directly via colab download"

# 2. Setup repo, run unit tests, and run 4-way ablation benchmark on Colab GPU
colab exec --session "${SESSION}" "
import os, subprocess, sys, torch

os.environ['HF_HOME'] = '/content/hf_cache'
os.makedirs('/content/hf_cache', exist_ok=True)

out_dir = '${DRIVE_DIR}' if os.path.isdir('/content/drive/MyDrive') else '/content/tc_lite_results/run_${RUN_TAG}'
os.makedirs(out_dir, exist_ok=True)
with open('/content/.tc_lite_last_outdir', 'w') as f:
    f.write(out_dir)

print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('Output dir:', out_dir)

if os.path.isdir('/content/tc-lite'):
    subprocess.run(['git', '-C', '/content/tc-lite', 'pull'], check=True)
else:
    subprocess.run(['git', 'clone', 'https://github.com/Kurimean/tc-lite.git', '/content/tc-lite'], check=True)

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.48.0', 'accelerate'], check=True)

env = os.environ.copy()
env['PYTHONPATH'] = '/content/tc-lite'

print('=== Running Unit Tests ===')
subprocess.run([sys.executable, '-m', 'unittest', '-v', 'tests/test_tc_lite.py'], cwd='/content/tc-lite', env=env, check=True)

print('=== Running 4-Way Multi-Hop Benchmark ===')
subprocess.run([
    sys.executable, 'benchmarks/multihop_distractor.py',
    '--model', '${MODEL_ID}',
    '--output-dir', out_dir,
    '--num-cases', '${NUM_CASES}',
    '--num-distractors', '${NUM_DISTRACTORS}',
], cwd='/content/tc-lite', env=env, check=True)
"

# 3. Also pull the tiny JSON summary (< 5KB) to local /tmp so we can inspect immediately
mkdir -p "${LOCAL_OUT}"
REMOTE_OUT_DIR=$(colab exec --session "${SESSION}" "print(open('/content/.tc_lite_last_outdir').read().strip())" | tail -n 1 | tr -d '\r')
echo "[watchdog] Remote output directory: ${REMOTE_OUT_DIR}"
colab download --session "${SESSION}" "${REMOTE_OUT_DIR}/multihop_summary.json" "${LOCAL_OUT}/multihop_summary.json" || true
colab download --session "${SESSION}" "${REMOTE_OUT_DIR}/multihop_results.csv" "${LOCAL_OUT}/multihop_results.csv" || true

echo "[watchdog] Results ready at Drive (${REMOTE_OUT_DIR}) and ${LOCAL_OUT}"
# trap cleanup EXIT will now automatically run: colab stop "${SESSION}"
