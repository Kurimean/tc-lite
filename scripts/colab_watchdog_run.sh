#!/usr/bin/env bash
# Watchdog runner for TC-Lite on Google Colab CLI:
#   1. Executes unit tests + 4-way benchmark on the remote Colab GPU (weights in /content/hf_cache)
#   2. Downloads tiny JSON/CSV results (< 15KB) from the VM
#   3. ALWAYS stops the Colab session on exit (success, error, or interrupt) to prevent billing.

set -euo pipefail

SESSION="${1:-tc-lite}"
MODEL_ID="${2:-Qwen/Qwen2.5-1.5B-Instruct}"
NUM_CASES="${3:-10}"
NUM_DISTRACTORS="${4:-140}"
RUN_TAG="${5:-$(date +%Y%m%d_%H%M%S)}"
LOCAL_OUT="${6:-/tmp/tc_lite_run_${RUN_TAG}}"
REMOTE_OUT="/content/tc_lite_results/run_${RUN_TAG}"
JOB_SCRIPT="/tmp/tc_lite_remote_job_${RUN_TAG}.py"

cleanup() {
  local exit_code=$?
  rm -f "${JOB_SCRIPT}" || true
  echo "[watchdog] Releasing Colab session '${SESSION}' (exit_code=${exit_code})..."
  colab stop --session "${SESSION}" || true
  echo "[watchdog] Session '${SESSION}' stopped."
  exit "${exit_code}"
}
trap cleanup EXIT INT TERM

cat > "${JOB_SCRIPT}" <<PYEOF
import os, subprocess, sys, torch

os.environ["HF_HOME"] = "/content/hf_cache"
os.makedirs("/content/hf_cache", exist_ok=True)
out_dir = "${REMOTE_OUT}"
os.makedirs(out_dir, exist_ok=True)

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
print("Output dir:", out_dir, flush=True)

if os.path.isdir("/content/tc-lite"):
    subprocess.run(["git", "-C", "/content/tc-lite", "pull"], check=True)
else:
    subprocess.run(["git", "clone", "https://github.com/Kurimean/tc-lite.git", "/content/tc-lite"], check=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.48.0", "accelerate"], check=True)

env = os.environ.copy()
env["PYTHONPATH"] = "/content/tc-lite"
env["HF_HOME"] = "/content/hf_cache"

print("=== 1. Running Unit Tests ===", flush=True)
subprocess.run([sys.executable, "-m", "unittest", "-v", "tests/test_tc_lite.py"], cwd="/content/tc-lite", env=env, check=True)

print("=== 2. Running 4-Way Multi-Hop Benchmark ===", flush=True)
subprocess.run([
    sys.executable, "benchmarks/multihop_distractor.py",
    "--model", "${MODEL_ID}",
    "--output-dir", out_dir,
    "--num-cases", "${NUM_CASES}",
    "--num-distractors", "${NUM_DISTRACTORS}",
], cwd="/content/tc-lite", env=env, check=True)
PYEOF

echo "[watchdog] Launching remote job on session=${SESSION}, model=${MODEL_ID}, run_tag=${RUN_TAG}"
colab exec --session "${SESSION}" --file "${JOB_SCRIPT}" --timeout 600 --env "HF_HOME=/content/hf_cache"

mkdir -p "${LOCAL_OUT}"
echo "[watchdog] Downloading lightweight results (< 15KB) to ${LOCAL_OUT}..."
colab download --session "${SESSION}" "${REMOTE_OUT}/multihop_summary.json" "${LOCAL_OUT}/multihop_summary.json"
colab download --session "${SESSION}" "${REMOTE_OUT}/multihop_results.csv" "${LOCAL_OUT}/multihop_results.csv"

echo "[watchdog] Done! Summary saved to ${LOCAL_OUT}/multihop_summary.json"
# trap cleanup EXIT now automatically executes: colab stop --session "${SESSION}"
