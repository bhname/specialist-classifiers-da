#!/usr/bin/env bash
# Equal-strength capability agents vs. seed ensemble (MRDA + AMI).
#   Each agent = RoBERTa-large, Stage-1 recipe, + one auxiliary capability loss (TM / CF / DS).
#   Comparison = 3 agents vs 3 Stage-1-recipe seeds (MRDA), 2 vs 2 on AMI (no adjacency pairs -> no DS).
# Needs in this folder: experiment_{mrda,ami}_roberta_cascades.py, experiment_mrda_oracle_gap_diagnostics.py,
#   experiment_mrda_soft_fusion.py, experiment_mrda_soft_fusion_frontier.py, experiment_capability_finetune.py
#
# DESIGN=same_seed  (default) all agents use seed 42      -> diversity from the auxiliary task only
# DESIGN=mixed_seed TM=42, CF=44, DS=46                     -> task + seed diversity (vs seeds 42/44/46)
# PARTS="1 2" (default) | 1 (MRDA) | 2 (AMI)
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
DESIGN="${DESIGN:-same_seed}"
PARTS="${PARTS:-1 2}"
DIAG=experiment_mrda_oracle_gap_diagnostics.py
FRONT=experiment_mrda_soft_fusion_frontier.py
TRAIN=experiment_capability_finetune.py
declare -A SEED_OF=([tm]=42 [cf]=42 [ds]=42)
if [[ "${DESIGN}" == "mixed_seed" ]]; then SEED_OF=([tm]=42 [cf]=44 [ds]=46); fi

files_for() {  # $1=candidates dir, $2..=tasks  -> comma-separated predictions.npz list
  local dir=$1; shift; local out=""
  for t in "$@"; do out+="${dir}/cap_${t}_h45/seed_${SEED_OF[$t]}/predictions.npz,"; done
  echo "${out%,}"
}

# =============================== MRDA ===============================================
if [[ " ${PARTS} " == *" 1 "* ]]; then
  OUT=results/mrda_oracle_gap; CANDS=${OUT}/candidates
  S1=results/mrda_consensus_macro_f1_rescore_seed42/stage1_inference_cache/inference_efbedcb9b9b3.npz
  CAP_CACHE=results/mrda_consensus_fully_crossfit_seed42/fully_crossfit_cache_v1
  for t in tm cf ds; do
    python ${TRAIN} --data-path data/meetings_ICSI --output-dir ${OUT} --aux-task ${t} --seeds ${SEED_OF[$t]}
  done
  AGENTS=$(files_for ${CANDS} tm cf ds)

  # Oracle / error-correlation diagnostics: large seeds (first 3 = 42/44/46) vs capability agents
  python ${DIAG} analyze --data-path data/meetings_ICSI --output-dir ${OUT}/analysis_caplarge_${DESIGN} \
    --stage1-npz "${S1}" --capability-cache-dir "${CAP_CACHE}" --capability-seed 42 \
    --candidate-set large=${CANDS}/large_h45 --candidate-set caplarge="${AGENTS}" --max-members 3 \
    --bootstrap-samples 1000 --bootstrap-seed 1729

  # Frontier: PRIMARY = capability agents instead of seeds, accuracy without macro-F1 loss, LOMO-DEV
  python ${FRONT} --data-path data/meetings_ICSI --output-dir results/mrda_frontier_caplarge_${DESIGN} \
    --stage1-npz "${S1}" --capability-cache-dir "${CAP_CACHE}" --capability-seed 42 \
    --component large=${CANDS}/large_h45 --component caplarge="${AGENTS}" --max-members 3 \
    --primary-treatment stage1+caplarge+adj --primary-control stage1+large+adj --primary-objective acc_at_mf1_0 \
    --bootstrap-samples 1000 --bootstrap-seed 1729
fi

# =============================== AMI ================================================
if [[ " ${PARTS} " == *" 2 "* ]]; then
  AMI=(--base-module experiment_ami_roberta_cascades --data-path data/meetings_all)
  OUT=results/ami_oracle_gap; CANDS=${OUT}/candidates
  AMI_STAGE1_CKPT="${AMI_STAGE1_CKPT:-results/roberta_large_history_ablation_512/context45/best_model}"
  # Stage-1 AMI logits: reuse the cache written by run_next_experiments.sh (from AMI_STAGE1_CKPT);
  # if it is missing, create it once from the checkpoint.
  if ! ls ${OUT}/analysis/stage1_inference/stage1_*.npz >/dev/null 2>&1; then
    python ${DIAG} analyze "${AMI[@]}" --output-dir ${OUT}/analysis \
      --stage1-checkpoint "${AMI_STAGE1_CKPT}" --stage1-history-size 45 --stage1-max-length 512 \
      --candidate-set large=${CANDS}/large_h45 --bootstrap-samples 1000 --bootstrap-seed 1729
  fi
  S1=$(ls -t ${OUT}/analysis/stage1_inference/stage1_*.npz | head -n 1)
  echo "AMI Stage-1 logits: ${S1} (checkpoint ${AMI_STAGE1_CKPT})"
  # CF mapping for AMI: default is DAMSL-style; to use your AMI scripts' mapping add
  #   --cf-map-json ami_cf_map.json   ({"Forward": [...], "Backward": [...], "Other": [...]})
  for t in tm cf; do
    python ${TRAIN} "${AMI[@]}" --output-dir ${OUT} --aux-task ${t} --seeds ${SEED_OF[$t]}
  done
  AGENTS=$(files_for ${CANDS} tm cf)

  python ${DIAG} analyze "${AMI[@]}" --output-dir ${OUT}/analysis_caplarge_${DESIGN} --stage1-npz "${S1}" \
    --candidate-set large=${CANDS}/large_h45 --candidate-set caplarge="${AGENTS}" --max-members 2 \
    --bootstrap-samples 1000 --bootstrap-seed 1729

  python ${FRONT} "${AMI[@]}" --output-dir results/ami_frontier_caplarge_${DESIGN} --stage1-npz "${S1}" \
    --component large=${CANDS}/large_h45 --component caplarge="${AGENTS}" --max-members 2 \
    --primary-treatment stage1+caplarge+adj --primary-control stage1+large+adj --primary-objective acc_at_mf1_0 \
    --bootstrap-samples 1000 --bootstrap-seed 1729
fi

# Share: <out>/analysis_caplarge_<design>/{oracle_summary,oracle_members,ensemble_baseline}.csv,
#        results/{mrda,ami}_frontier_caplarge_<design>/{frontier_selected,frontier_contrasts}.csv,
#        and the complete.json of each cap_* run (aux accuracy, best epoch).
