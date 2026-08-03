#!/bin/bash
#SBATCH --job-name=g31_pr10k_b500
#SBATCH --output=job4336825_%j.out
#SBATCH --error=job4336825_%j.err
#SBATCH --partition=gpu.A100
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=4-00:00:00
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PATHS_FILE="$ROOT/config/paths.env"

if [[ ! -f "$PATHS_FILE" ]]; then
  echo "Missing $PATHS_FILE. Copy config/paths.example.env and edit it." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$PATHS_FILE"

for variable in SGLANG_PY ACE_PY MODEL_PATH TRAIN_CSV VAL_CSV HF_HOME; do
  if [[ -z "${!variable:-}" ]]; then
    echo "Missing $variable in $PATHS_FILE" >&2
    exit 1
  fi
done

module purge
module load cuda/12.6.2

DATA_DIR="$ROOT/data/processed"
RESULTS="$ROOT/results/job_${SLURM_JOB_ID}"
LOG_DIR="$ROOT/logs"
CONFIG="$DATA_DIR/task_config.json"
PORT="${PORT:-30000}"
CONTEXT_LENGTH=32768
PLAYBOOK_TOKEN_BUDGET=10000
API_BASE="http://127.0.0.1:${PORT}/v1"

mkdir -p "$DATA_DIR" "$RESULTS" "$LOG_DIR"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME
export TRANSFORMERS_CACHE="$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export OPENAI_API_KEY=EMPTY

"$ACE_PY" -m medec_full_official.prepare_data \
  --ms-train "$TRAIN_CSV" \
  --ms-val "$VAL_CSV" \
  --output-dir "$DATA_DIR" \
  --expected-train-rows 2189 \
  --expected-val-rows 574

"$ACE_PY" "$ROOT/scripts/preflight.py" \
  --repo-root "$ROOT" \
  --model-path "$MODEL_PATH" \
  --task-config "$CONFIG" \
  --context-length "$CONTEXT_LENGTH" \
  --token-budget "$PLAYBOOK_TOKEN_BUDGET"

TORCH_LIBS=$("$SGLANG_PY" - <<'PY'
from pathlib import Path
import torch
print(Path(torch.__file__).resolve().parent / "lib")
PY
)
export LD_LIBRARY_PATH="$TORCH_LIBS:${CUDA_HOME:+$CUDA_HOME/lib64:}${LD_LIBRARY_PATH:-}"

SERVER_LOG="$LOG_DIR/sglang_${SLURM_JOB_ID}.log"
SERVER_ARGS=(
  -m sglang.launch_server
  --model-path "$MODEL_PATH"
  --host 127.0.0.1
  --port "$PORT"
  --tp 2
  --context-length "$CONTEXT_LENGTH"
  --mem-fraction-static 0.70
  --disable-cuda-graph
)

if "$SGLANG_PY" -m sglang.launch_server --help 2>&1 | grep -q -- '--chat-template-kwargs'; then
  SERVER_ARGS+=(--chat-template-kwargs '{"enable_thinking": false}')
fi

"$SGLANG_PY" "${SERVER_ARGS[@]}" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

for attempt in $(seq 1 180); do
  if curl -fsS "$API_BASE/models" >/dev/null 2>&1; then
    echo "SGLang is ready after $attempt checks"
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "SGLang exited before readiness" >&2
    tail -200 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  sleep 5
  if [[ "$attempt" -eq 180 ]]; then
    echo "Timed out waiting for SGLang" >&2
    tail -200 "$SERVER_LOG" >&2 || true
    exit 1
  fi
done

"$ACE_PY" -m medec_full_official.run \
  --task-name medec_full_official \
  --config-path "$CONFIG" \
  --save-path "$RESULTS" \
  --api-base "$API_BASE" \
  --model "$MODEL_PATH" \
  --max-tokens 4096 \
  --num-epochs 5 \
  --max-num-rounds 5 \
  --curator-frequency 1 \
  --eval-steps 500 \
  --save-steps 50 \
  --playbook-token-budget "$PLAYBOOK_TOKEN_BUDGET" \
  --test-workers 20 \
  --bulletpoint-analyzer-threshold 0.90
