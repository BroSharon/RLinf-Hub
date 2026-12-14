#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash envs/tau2_bench/reproduce/run_acceptance.sh [empty_output_dir]'
    echo 'Set RETAIL_MODEL_PATH and TAU2_DATA_DIR in an active RLinf environment.'
    exit 0
fi
if (( $# > 1 )); then
    echo 'Expected at most one output directory; see --help.' >&2
    exit 2
fi
: "${RETAIL_MODEL_PATH:?Set RETAIL_MODEL_PATH to a local Llama Instruct checkpoint}"
: "${TAU2_DATA_DIR:?Set TAU2_DATA_DIR to the tau2-bench data directory}"
[[ -f "$RETAIL_MODEL_PATH/config.json" ]] || { echo 'Checkpoint config.json not found.' >&2; exit 2; }
[[ -d "$TAU2_DATA_DIR" ]] || { echo 'TAU2_DATA_DIR does not exist.' >&2; exit 2; }

repro=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(cd -- "$repro/.." && pwd)
if (( $# )); then
    mkdir -p -- "$1"
    out=$(cd -- "$1" && pwd)
else
    out=$(mktemp -d)
fi
[[ -z $(ls -A -- "$out") ]] || { echo 'Output directory must be empty.' >&2; exit 2; }

export RETAIL_MODEL_PATH="$(realpath "$RETAIL_MODEL_PATH")" TAU2_DATA_DIR="$(realpath "$TAU2_DATA_DIR")"
export PYTHONPATH="$project:$repro${PYTHONPATH:+:$PYTHONPATH}"
export RETAIL_ACCEPTANCE_OUT="$out" RLINF_EXT_MODULE=tau2_retail TAU2_USER_MODEL=openai/test
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export OMP_NUM_THREADS=4 RAY_TMPDIR="$(mktemp -d /tmp/rta-XXXXXX)"
export TRITON_CACHE_DIR="$out/triton-cache" FLASHINFER_WORKSPACE_BASE="$out/flashinfer-work"
visible=${CUDA_VISIBLE_DEVICES-0}
export CUDA_VISIBLE_DEVICES="${visible%%,*}"
mkdir -p -- "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"

printf 'Acceptance output: %s\n' "$out"
CUDA_VISIBLE_DEVICES='' python -m pytest -q "$project/tests" | tee "$out/cpu.log"
timeout --signal=TERM --kill-after=30s 900s python -u -c 'from acceptance import main; main()' | tee "$out/gpu.log"
printf 'PASS: %s/acceptance.json\n' "$out"
