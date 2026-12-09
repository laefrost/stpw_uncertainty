#!/usr/bin/env bash
# Decode answers under the attribute-conditional strategies and the baselines
# (decode_answers.py), one <EXP_NAME>_<DATASET>_<strategy>_generations.pkl per strategy.
#
# The defaults are the kernels reported in the paper: meaning kernel RBF(gamma=1),
# attribute / attribute kernel RBF(gamma=7) (MBR_GAMMA / MBR_GAMMA_ATTRIBUTE), i.e. the same
# K_M and K_C the post-hoc score vne_rbf1_attribute-rbf7_soft_targeted-low_embedding is
# built from.
#
#   EMB_MEANING=<meaning encoder> EMB_ATTRIBUTE=<attribute encoder> \
#   MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3 EXP_NAME=runs/mistral ./decode.sh
#   STRATEGIES="mbr greedy" ./decode.sh
#   KERNEL_MASKS=low ./decode.sh                    # the post-hoc token-type masks on K_M / K_C
#   ./decode.sh --keep_alternatives                 # anything extra is forwarded
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false

MODEL_ID="${MODEL_ID:-mistralai/Mistral-7B-Instruct-v0.3}"
DATASET="${DATASET:-factscore_bio}"
TASK_TYPE="${TASK_TYPE:-bio}"
EXP_NAME="${EXP_NAME:-runs/$(basename "$MODEL_ID" | tr '[:upper:]' '[:lower:]')}"
NUM_SAMPLES="${NUM_SAMPLES:-200}"
TOP_N="${TOP_N:-20}"                          # alternatives per decoding step
EMB_MEANING="${EMB_MEANING:?set EMB_MEANING to the meaning encoder}"
EMB_ATTRIBUTE="${EMB_ATTRIBUTE:?set EMB_ATTRIBUTE to the attribute encoder}"
# Kernel widths: K_M from MBR_GAMMA, K_C from MBR_GAMMA_ATTRIBUTE ('cos' for the cosine kernel).
MBR_GAMMA="${MBR_GAMMA:-1}"
MBR_GAMMA_ATTRIBUTE="${MBR_GAMMA_ATTRIBUTE:-7}"
# Token-type kernel masks: empty = raw encoder kernels; low | equidistant switch them on.
KERNEL_MASKS="${KERNEL_MASKS:-}"
KERNEL_TYPE_GATE="${KERNEL_TYPE_GATE:-}"      # cross-low, needs KERNEL_MASKS
KERNEL_NAME_MASK="${KERNEL_NAME_MASK:-}"      # hard, needs KERNEL_MASKS
NUM_BEAMS="${NUM_BEAMS:-4}"                   # beam, cond_beam, cond_beam_attr, sem_beam
LENGTH_PENALTY="${LENGTH_PENALTY:-1.0}"
COND_BEAM_VNE_THRESHOLD="${COND_BEAM_VNE_THRESHOLD:-}"   # empty = the default in decoding/mbr_decoding.py
MBR_ENTROPY_THRESHOLD="${MBR_ENTROPY_THRESHOLD:-}"       # empty = the parser default
STRATEGIES="${STRATEGIES:-mbr mbr_original mbr_attr cond_beam cond_beam_attr greedy sampling beam dola contrastive}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$(dirname "$EXP_NAME")"
for strategy in $STRATEGIES; do
  out="${EXP_NAME}_${DATASET}_${strategy}_generations.pkl"
  if [[ -f "$out" ]]; then echo "== skip $strategy ($out exists)"; continue; fi
  args=(
    --model_id "$MODEL_ID" --dataset "$DATASET" --task_type "$TASK_TYPE" --exp_name "$EXP_NAME"
    --num_samples "$NUM_SAMPLES" --top_n "$TOP_N"
    --emb_model_id "$EMB_MEANING" --emb_model_id_deltas "$EMB_ATTRIBUTE"
    --decoding_strategy "$strategy"
    --mbr_gamma "$MBR_GAMMA" --mbr_gamma_attribute "$MBR_GAMMA_ATTRIBUTE"
  )
  if [[ -n "$KERNEL_MASKS" ]]; then args+=(--kernel_masks "$KERNEL_MASKS"); fi
  if [[ -n "$KERNEL_TYPE_GATE" ]]; then args+=(--kernel_type_gate "$KERNEL_TYPE_GATE"); fi
  if [[ -n "$KERNEL_NAME_MASK" ]]; then args+=(--kernel_name_mask "$KERNEL_NAME_MASK"); fi
  if [[ -n "$MBR_ENTROPY_THRESHOLD" ]]; then args+=(--mbr_entropy_threshold "$MBR_ENTROPY_THRESHOLD"); fi
  if [[ "$strategy" == "beam" || "$strategy" == "sem_beam" || "$strategy" == cond_beam* ]]; then
    args+=(--num_beams "$NUM_BEAMS" --length_penalty "$LENGTH_PENALTY")
  fi
  if [[ "$strategy" == cond_beam* && -n "$COND_BEAM_VNE_THRESHOLD" ]]; then
    args+=(--cond_beam_vne_threshold "$COND_BEAM_VNE_THRESHOLD")
  fi
  echo "== $strategy -> $out"
  "$PYTHON" decode_answers.py "${args[@]}" "$@"
done
echo "== all strategies done: $STRATEGIES"
