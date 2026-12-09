#!/usr/bin/env bash
# Stage 2: token-level uncertainty over a generations file (compute_uncertainty.py).
#
# The defaults score the configuration reported in the paper -- meaning kernel
# RBF(gamma=1), attribute kernel RBF(gamma=7), function words 'low' -- whose record key is
#
#   vne_rbf1_attribute-rbf7_soft_targeted-low_embedding        (metric_stage_name)
#   name: vne_attribute_info: embedding_gamma: 1_combination: soft_gamma_diff_meaning: None_
#   gamma_diff_attribute: None_targeted: low_gamma_attribute: 7      (metrics_results[..]['metric'])
#
# together with its type-gate / name-mask variants, semantic entropy and the baselines
# CCP, Semantic Density, KLE and TokenSAR (BASELINES). SE and the baselines are scored as
# published unless FUNCTION_MASKING gives them the method's function-word treatment.
# SE is built as in the stored results: all pairs, relation chains closed first
# (SE_TRANSITIVE_CLOSURE=1), over microsoft/deberta-large-mnli (ELLM_MODEL_ID).
#
#   EMB_MEANING=<meaning encoder> EMB_ATTRIBUTE=<attribute encoder> \
#   MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3 EXP_NAME=runs/mistral ./uq.sh
#   GAMMAS=0.1,1,5 ATTRIBUTE_GAMMAS=1,7 ./uq.sh       # a wider grid
#   BASELINES=none ./uq.sh                            # the method and SE alone
#   FUNCTION_MASKING=low ./uq.sh                      # function words masked in every method
#   FUNCTION_MASKING="none low" ./uq.sh               # every method unmasked and masked, one run
#   EMB_BASELINES=all ./uq.sh                         # + CCP / SD / KLE over the encoders' kernels
#   ELLM_MODEL_ID=<finetuned NLI model> CCP_STOPWORDS=nltk ./uq.sh    # the finetuned-NLI run
#   ./uq.sh --use_uniform                             # anything extra is forwarded
#
# Reads <EXP_NAME>_<DATASET>_generations.pkl, writes <EXP_NAME>_<DATASET>_uqs.pkl
# (_uqs_fw-low.pkl / _uqs_fw-none-low.pkl under FUNCTION_MASKING), _nli_clusters.pkl and
# _timings.csv next to it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false

MODEL_ID="${MODEL_ID:-mistralai/Mistral-7B-Instruct-v0.3}"   # the model that produced the generations
DATASET="${DATASET:-factscore_bio}"
TASK_TYPE="${TASK_TYPE:-bio}"
EXP_NAME="${EXP_NAME:-runs/$(basename "$MODEL_ID" | tr '[:upper:]' '[:lower:]')}"
N="${N:-10}"                                  # alternatives per step
# Meaning- and attribute-space encoders (SentenceTransformer ids or directories).
EMB_MEANING="${EMB_MEANING:?set EMB_MEANING to the meaning encoder}"
EMB_ATTRIBUTE="${EMB_ATTRIBUTE:?set EMB_ATTRIBUTE to the attribute encoder}"
ELLM_MODEL_ID="${ELLM_MODEL_ID:-microsoft/deberta-large-mnli}"
# 1 -> --se_transitive_closure, the SE construction of the stored results; 0 -> plain all_pairs.
SE_TRANSITIVE_CLOSURE="${SE_TRANSITIVE_CLOSURE:-1}"
# Which steps CCP skips as function words (vne | nltk | reference | normalized). Unset: the
# python default 'vne'; the finetuned-NLI run of the stored results used 'nltk'.
CCP_STOPWORDS="${CCP_STOPWORDS:-}"
# The VNE grid: meaning kernel(s) x attribute kernel(s), 'cos' or an RBF gamma.
GAMMAS="${GAMMAS:-1}"
ATTRIBUTE_GAMMAS="${ATTRIBUTE_GAMMAS:-7}"
# One function-word treatment for every method: none | low | "none low" (both in one run).
# Unset: SE and the baselines as published, the method in 'low'.
FUNCTION_MASKING="${FUNCTION_MASKING:-}"
# Function-word treatment of the method alone (low | equidistant | none, or several).
# Unset: FUNCTION_MASKING when that is set, else low.
TARGETED="${TARGETED:-}"
# Published estimators scored alongside: any of ccp semantic_density kle token_sar, all, none.
BASELINES="${BASELINES:-all}"
# The same from the encoders' kernels: any of kle semantic_density ccp, all, none.
EMB_BASELINES="${EMB_BASELINES:-none}"
EMB_FP16="${EMB_FP16:-1}"
NLI_FP16="${NLI_FP16:-1}"
EMB_BATCH="${EMB_BATCH:-512}"
NLI_BATCH="${NLI_BATCH:-256}"
# auto -> reuse <EXP_NAME>_<DATASET>_nli_clusters.pkl when it exists; 1 -> always; 0 -> never.
REUSE_NLI="${REUSE_NLI:-auto}"
PYTHON="${PYTHON:-python3}"

gens="${EXP_NAME}_${DATASET}_generations.pkl"
[[ -f "$gens" ]] || { echo "!! no $gens -- run generate.sh first" >&2; exit 1; }

args=(
  --model_id "$MODEL_ID" --exp_name "$EXP_NAME" --dataset "$DATASET" --task_type "$TASK_TYPE"
  --n "$N" --emb_model_id "$EMB_MEANING" --emb_model_id_deltas "$EMB_ATTRIBUTE"
  --ellm_model_id "$ELLM_MODEL_ID"
  --vne_grid_gammas "$GAMMAS" --vne_grid_attribute_gammas "$ATTRIBUTE_GAMMAS"
  --emb_batch_size "$EMB_BATCH" --nli_batch_size "$NLI_BATCH"
)
# Word-split on purpose: all four take a list.
# shellcheck disable=SC2206
args+=(--baselines $BASELINES --emb_baselines $EMB_BASELINES)
# shellcheck disable=SC2206
if [[ -n "$FUNCTION_MASKING" ]]; then args+=(--function_masking $FUNCTION_MASKING); fi
# shellcheck disable=SC2206
if [[ -n "$TARGETED" ]]; then args+=(--vne_grid_targeted $TARGETED); fi
if [[ "$SE_TRANSITIVE_CLOSURE" == 1 ]]; then args+=(--se_transitive_closure); fi
if [[ -n "$CCP_STOPWORDS" ]]; then args+=(--ccp_stopwords "$CCP_STOPWORDS"); fi
if [[ "$EMB_FP16" == 1 ]]; then args+=(--emb_fp16); fi
if [[ "$NLI_FP16" == 1 ]]; then args+=(--nli_fp16); fi
cache="${EXP_NAME}_${DATASET}_nli_clusters.pkl"
case "$REUSE_NLI" in
  1) args+=(--reuse_nli_clusters) ;;
  auto) if [[ -f "$cache" ]]; then args+=(--reuse_nli_clusters); echo "== reusing $cache"; fi ;;
  0) ;;
  *) echo "!! REUSE_NLI must be auto, 1 or 0" >&2; exit 1 ;;
esac

echo "== ${EXP_NAME}_${DATASET}: gammas $GAMMAS x attribute gammas $ATTRIBUTE_GAMMAS, function masking ${FUNCTION_MASKING:-unset}, targeted ${TARGETED:-default}, n=$N, baselines $BASELINES, embedding baselines $EMB_BASELINES"
"$PYTHON" compute_uncertainty.py "${args[@]}" "$@"
