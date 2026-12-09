#!/usr/bin/env bash
# Stage 1: sample one answer per prompt and store every step's top-k logits.
#
#   MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3 EXP_NAME=runs/mistral ./generate.sh
#   DATASET=longfact_objects ./generate.sh --num_samples 100
#
# Writes <EXP_NAME>_<DATASET>_generations.pkl (the input of uq.sh). Anything on the
# command line is forwarded to generate_answers.py and overrides the settings below.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# utils/subsequences.py turns on deterministic algorithms at import; cuBLAS needs this.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false

MODEL_ID="${MODEL_ID:-mistralai/Mistral-7B-Instruct-v0.3}"
DATASET="${DATASET:-factscore_bio}"          # factscore_bio | longfact_objects | longfact_concepts | trivia_qa
TASK_TYPE="${TASK_TYPE:-bio}"                # bio for the long-form datasets, qa for trivia_qa
EXP_NAME="${EXP_NAME:-runs/$(basename "$MODEL_ID" | tr '[:upper:]' '[:lower:]')}"
NUM_SAMPLES="${NUM_SAMPLES:-200}"
STORE_TOP_K="${STORE_TOP_K:-100}"            # alternatives kept per step (>= every later --n)
PYTHON="${PYTHON:-python3}"

mkdir -p "$(dirname "$EXP_NAME")"
"$PYTHON" generate_answers.py \
    --model_id "$MODEL_ID" --dataset "$DATASET" --task_type "$TASK_TYPE" \
    --exp_name "$EXP_NAME" --num_samples "$NUM_SAMPLES" --store_top_k "$STORE_TOP_K" \
    "$@"
