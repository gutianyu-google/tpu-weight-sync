#!/usr/bin/env bash
# Invoke once per physical host on dedicated TPU pods. Host index is local to role.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${RUN_ENV:-}" ]]; then source "$RUN_ENV"; fi
export MILES_ROLE="${1:?trainer or rollout}" MILES_HOST_INDEX="${2:?host index 0..3}"
[[ "$MILES_ROLE" =~ ^(trainer|rollout)$ && "$MILES_HOST_INDEX" =~ ^[0-3]$ ]] || exit 2
export MILES_COORD_HOST="${3:-${MILES_COORD_HOST:-}}"
export PYTHON="${PYTHON:-python3}" MILES_ROOT="${MILES_ROOT:-/root/miles}"
export SGLANG_ROOT="${SGLANG_ROOT:-/sgl-workspace/sglang}"
export MILES_MODEL_SRC_DIR="${MILES_MODEL_SRC_DIR:-/data/models/Qwen3.5-122B-A10B}"
export MILES_PROMPT_DATA="${MILES_PROMPT_DATA:-${MILES_DATA_SRC_DIR:-/data/datasets}/dapo-math-17k/dapo-math-17k.jsonl}"
export MILES_OUTPUT_DIR="${MILES_OUTPUT_DIR:-/tmp/rl122}"
export PYTHONPATH="$MILES_ROOT:$SGLANG_ROOT:$SGLANG_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export MILES_ACCELERATOR=tpu MILES_MODEL=122b MILES_TRAINER_HOSTS=4 MILES_ROLLOUT_HOSTS=4
export MILES_TPU_TOPOLOGY=2x2x4 MILES_ROLLOUT_TPU_TOPOLOGY=2x2x2 MILES_ROLLOUT_TP=16 MILES_EP_SIZE=16
export MILES_FULLY_ASYNC=1 MILES_LR=1e-6 MILES_ROUTING_REPLAY=0 MILES_SGLANG_QUANT=bf16
export MILES_DK_TRAINER_LIBTPU_EXTRA="" MILES_ENABLE_THINKING="${MILES_ENABLE_THINKING:-1}"
export MILES_NUM_ROLLOUT="${MILES_NUM_ROLLOUT:-14}" MILES_ROLLOUT_BS="${MILES_ROLLOUT_BS:-8}" MILES_N_SAMPLES="${MILES_N_SAMPLES:-4}"
export MILES_SEQ_LEN="${MILES_SEQ_LEN:-2048}" MILES_MAX_PROMPT_LEN="${MILES_MAX_PROMPT_LEN:-1024}" MILES_MAX_RESP_LEN="${MILES_MAX_RESP_LEN:-1024}"
export MILES_MAX_REQS="${MILES_MAX_REQS:-32}" MILES_MEM_FRACTION_STATIC="${MILES_MEM_FRACTION_STATIC:-0.60}"
export MILES_ROLLOUT_HEALTH_TIMEOUT_S="${MILES_ROLLOUT_HEALTH_TIMEOUT_S:-5400}" MILES_WEIGHT_SYNC_TIMEOUT_S="${MILES_WEIGHT_SYNC_TIMEOUT_S:-1800}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export TPU_DELTA_PROF="${TPU_DELTA_PROF:-1}" TPU_DELTA_ENCODE_WORKERS="${TPU_DELTA_ENCODE_WORKERS:-16}"
export TPU_SKIP_MDS_QUERY=true SGLANG_PLATFORM="${SGLANG_PLATFORM:-tpu_oot}"
unset TORCH_TPU_SLICEBUILDER_ADDRESSES TORCH_TPU_TOPOLOGY SGLANG_TPU_SHARED_SLICE MILES_RAY_NODE_RANK
if [[ -n "${TRAINER_IPS:-}" || -n "${ROLLOUT_IPS:-}" ]]; then
    IFS=, read -ra trainers <<<"${TRAINER_IPS:?four physical trainer host IPs in order}"
    IFS=, read -ra engines <<<"${ROLLOUT_IPS:?engine0 hosts then engine1 hosts}"
    [[ "${#trainers[@]}" == 4 && "${#engines[@]}" == 4 ]] || exit 2
    if [[ "$MILES_ROLE" == trainer ]]; then this="${trainers[MILES_HOST_INDEX]}"; else this="${engines[MILES_HOST_INDEX]}"; fi
    [[ -z "${POD_IP:-}" || "$POD_IP" == "$this" ]] || { echo "POD_IP differs from rank order" >&2; exit 2; }
    [[ -z "$MILES_COORD_HOST" || "$MILES_COORD_HOST" == "${trainers[0]}" ]] || exit 2
    export POD_IP="$this" MILES_COORD_HOST="${trainers[0]}"
fi
: "${MILES_COORD_HOST:?trainer head IP}" "${POD_IP:?local IP or fixed TRAINER_IPS and ROLLOUT_IPS lists}"
if [[ "$MILES_ROLE" == rollout ]]; then
    source "${SGLANG_COMMON_ENV:-$SGLANG_ROOT/benchmark/tpu/common_env.sh}"
    export TPU_WORKER_ID=$((MILES_HOST_INDEX % 2)) TPU_CHIPS_PER_HOST_BOUNDS=2,2,1 TPU_HOST_BOUNDS=1,1,2
    export TORCH_TPU_BASE_PORT=8070 TORCH_TPU_DEVICES_PER_HOST=8
    export SGLANG_RETURN_ORIGINAL_LOGPROB=0 SGLANG_TIMEOUT_KEEP_ALIVE=60 SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=false
    export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false
fi
cd "$MILES_ROOT"
exec "$PYTHON" "$here/launch.py"
