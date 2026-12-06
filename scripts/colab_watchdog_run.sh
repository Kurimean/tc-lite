#!/usr/bin/env bash
# End-to-end Watchdog runner for TC-Lite on Google Colab CLI:
#   1. Creates the Colab GPU session automatically
#   2. Streams unit tests + 4-way benchmark output in real time (weights cached in /content/hf_cache)
#   3. Downloads tiny JSON/CSV results (< 15KB) from the VM
#   4. ALWAYS stops the Colab session on exit (success, error, or interrupt) to prevent billing.

set -euo pipefail

SESSION="${1:-tc-lite}"
GPU_TYPE="${2:-T4}"
MODEL_ID="${3:-Qwen/Qwen2.5-1.5B-Instruct}"
NUM_CASES="${4:-10}"
NUM_DISTRACTORS="${5:-140}"
RUN_TAG="${6:-$(date +%Y%m%d_%H%M%S)}"
LOCAL_OUT="${7:-/tmp/tc_lite_run_${RUN_TAG}}"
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

echo "[watchdog] Creating Colab ${GPU_TYPE} session '${SESSION}'..."
colab new --session "${SESSION}" --gpu "${GPU_TYPE}"

cat > "${JOB_SCRIPT}" <<PYEOF
import os, subprocess, sys, torch

def run_stream(cmd, cwd=None, env=None):
    print(f">>> {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed with exit code {ret}: {cmd}")

os.environ["HF_HOME"] = "/content/hf_cache"
os.makedirs("/content/hf_cache", exist_ok=True)
out_dir = "${REMOTE_OUT}"
os.makedirs(out_dir, exist_ok=True)

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
print("Output dir:", out_dir, flush=True)

if os.path.isdir("/content/tc-lite"):
    run_stream(["git", "-C", "/content/tc-lite", "pull"])
else:
    run_stream(["git", "clone", "https://github.com/Kurimean/tc-lite.git", "/content/tc-lite"])

run_stream([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.48.0", "accelerate"])

env = os.environ.copy()
env["PYTHONPATH"] = "/content/tc-lite"
env["HF_HOME"] = "/content/hf_cache"

print("=== 1. Running Unit Tests ===", flush=True)
run_stream([sys.executable, "-m", "unittest", "-v", "tests/test_tc_lite.py"], cwd="/content/tc-lite", env=env)

print("=== 2. Running 4-Way Multi-Hop Benchmark ===", flush=True)
run_stream([
    sys.executable, "benchmarks/multihop_distractor.py",
    "--model", "${MODEL_ID}",
    "--output-dir", out_dir,
    "--num-cases", "${NUM_CASES}",
    "--num-distractors", "${NUM_DISTRACTORS}",
], cwd="/content/tc-lite", env=env)
PYEOF

echo "[watchdog] Launching remote job on session=${SESSION}, model=${MODEL_ID}, run_tag=${RUN_TAG}"
colab exec --session "${SESSION}" --file "${JOB_SCRIPT}" --timeout 600 --env "HF_HOME=/content/hf_cache"

mkdir -p "${LOCAL_OUT}"
echo "[watchdog] Downloading lightweight results (< 15KB) to ${LOCAL_OUT}..."
colab download --session "${SESSION}" "${REMOTE_OUT}/multihop_summary.json" "${LOCAL_OUT}/multihop_summary.json"
colab download --session "${SESSION}" "${REMOTE_OUT}/multihop_results.csv" "${LOCAL_OUT}/multihop_results.csv"

echo "[watchdog] Done! Summary saved to ${LOCAL_OUT}/multihop_summary.json"
# trap cleanup EXIT now automatically executes: colab stop --session "${SESSION}"
