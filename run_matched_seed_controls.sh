#!/usr/bin/env bash
# Matched-seed controls for the capability agents (TM / CF auxiliary tasks).
#
# Question: does the auxiliary task help beyond (a) the capability code path and (b) a seed change?
# Grid, every cell at seeds 42/44/46 with the Stage-1 recipe (RoBERTa-large, h45/512, lr 2e-5, 5 ep):
#   large   = plain AutoModelForSequenceClassification (existing large_h45 candidates)
#   mtplain = capability code path, --aux-task none   (same code, no auxiliary loss)
#   tm, cf  = capability code path, --aux-task tm/cf  (aux weight 0.25)
# Contrasts (compare, seed-averaged with one shared meeting bootstrap):
#   code    = mtplain_s vs large_s     -> effect of the code path alone
#   aux_tm  = tm_s vs mtplain_s        -> effect of the TM auxiliary task
#   aux_cf  = cf_s vs mtplain_s        -> effect of the CF auxiliary task
#   seed_noise = plain seed vs plain seed (reference spread; errJ = seed-change diversity)
# Set level (count-matched, every seed used once in each set):
#   plain3 = mtplain42, mtplain44, mtplain46
#   mix3   = mtplain42, tm44, cf46        (same seeds, task diversity added)
#   large3 = large42, large44, large46
#
# Run from dialogue_act_memory/ with the updated experiment_mrda_oracle_gap_diagnostics.py
# (adds --pair-group to `compare`), experiment_capability_finetune.py and
# experiment_mrda_soft_fusion_frontier.py in the folder.
#   DATASETS="ami" (default) | "mrda" | "ami mrda"
#   STAGE=all (default) | train | analyze
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
DATASETS="${DATASETS:-ami}"
STAGE="${STAGE:-all}"
SEEDS=(42 44 46)
DIAG=experiment_mrda_oracle_gap_diagnostics.py
TRAIN=experiment_capability_finetune.py
FRONT=experiment_mrda_soft_fusion_frontier.py
LARGE_RECIPE=(--model-name FacebookAI/roberta-large --history-size 45 --max-length 512 --future-size 0
              --epochs 5 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0
              --batch-size 8 --grad-accum 1 --select-metric macro_f1)
BOOT=(--bootstrap-samples 1000 --bootstrap-seed 1729)

run_dataset () {
  local ds=$1
  local -a D
  local OUT S1 OBJ
  if [[ ${ds} == ami ]]; then
    D=(--base-module experiment_ami_roberta_cascades --data-path data/meetings_all)
    OUT=results/ami_oracle_gap
    S1="${AMI_S1:-results/ami_oracle_gap/analysis/stage1_inference/stage1_77fb4a31245c.npz}"
    OBJ="${AMI_PRIMARY_OBJ:-acc_at_mf1_0}"      # AMI: no acc/mF1 trade-off, select on accuracy
  else
    D=(--data-path data/meetings_ICSI)
    OUT=results/mrda_oracle_gap
    S1="${MRDA_S1:-results/mrda_consensus_macro_f1_rescore_seed42/stage1_inference_cache/inference_efbedcb9b9b3.npz}"
    OBJ="${MRDA_PRIMARY_OBJ:-mf1_at_acc_0}"     # MRDA: macro-F1 at no accuracy loss
  fi
  [[ -f "${S1}" ]] || { echo "Stage-1 npz not found: ${S1}"; exit 1; }
  local C=${OUT}/candidates

  if [[ ${STAGE} == all || ${STAGE} == train ]]; then
    # Existing runs are reused (complete.json + same recipe); only missing cells train.
    # Order: seed 42 first so the existing TM42/CF42/large42 cells are controlled early.
    python ${DIAG} train-candidates "${D[@]}" --output-dir ${OUT} --condition large_h45 "${LARGE_RECIPE[@]}" --seeds "${SEEDS[@]}"
    for s in "${SEEDS[@]}"; do
      for t in none tm cf; do
        python ${TRAIN} "${D[@]}" --output-dir ${OUT} --aux-task ${t} --seeds ${s}
      done
    done
  fi

  if [[ ${STAGE} == all || ${STAGE} == analyze ]]; then
    local -a M=() G_CODE=() G_TM=() G_CF=()
    for s in "${SEEDS[@]}"; do
      M+=(--model large${s}=${C}/large_h45/seed_${s}/predictions.npz
          --model plain${s}=${C}/mtplain_h45/seed_${s}/predictions.npz
          --model tm${s}=${C}/cap_tm_h45/seed_${s}/predictions.npz
          --model cf${s}=${C}/cap_cf_h45/seed_${s}/predictions.npz)
      G_CODE+=(plain${s}:large${s}); G_TM+=(tm${s}:plain${s}); G_CF+=(cf${s}:plain${s})
    done
    for f in "${M[@]}"; do
      [[ ${f} == --model ]] && continue
      [[ -f ${f#*=} ]] || { echo "missing ${f#*=} (run STAGE=train first)"; exit 1; }
    done
    join () { local IFS=,; echo "$*"; }

    # 1) member level: seed-averaged paired effects + error overlap
    python ${DIAG} compare "${D[@]}" --output-dir ${OUT}/compare_matched_seeds --stage1-npz "${S1}" "${M[@]}" \
      --pair-group code=$(join "${G_CODE[@]}") \
      --pair-group aux_tm=$(join "${G_TM[@]}") \
      --pair-group aux_cf=$(join "${G_CF[@]}") \
      --pair-group tm_vs_cf=tm42:cf42,tm44:cf44,tm46:cf46 \
      --pair-group seed_noise_plain=plain44:plain42,plain46:plain44,plain46:plain42 \
      --pair-group seed_noise_large=large44:large42,large46:large44,large46:large42 \
      "${BOOT[@]}"

    local PLAIN3=${C}/mtplain_h45/seed_42/predictions.npz,${C}/mtplain_h45/seed_44/predictions.npz,${C}/mtplain_h45/seed_46/predictions.npz
    local MIX3=${C}/mtplain_h45/seed_42/predictions.npz,${C}/cap_tm_h45/seed_44/predictions.npz,${C}/cap_cf_h45/seed_46/predictions.npz
    local LARGE3=${C}/large_h45/seed_42/predictions.npz,${C}/large_h45/seed_44/predictions.npz,${C}/large_h45/seed_46/predictions.npz

    # 2) set level: oracle / consensus / error overlap of count-matched sets
    python ${DIAG} analyze "${D[@]}" --output-dir ${OUT}/analysis_matched3 --stage1-npz "${S1}" \
      --candidate-set plain3="${PLAIN3}" --candidate-set mix3="${MIX3}" --candidate-set large3="${LARGE3}" \
      --max-members 3 "${BOOT[@]}"

    # 3) fusion frontier: pre-declared primary = mix3 vs plain3 (same seeds, same code, same count)
    python ${FRONT} "${D[@]}" --output-dir results/${ds}_frontier_matched3 --stage1-npz "${S1}" \
      --component plain3="${PLAIN3}" --component mix3="${MIX3}" --component large3="${LARGE3}" --max-members 3 \
      --primary-treatment stage1+mix3+adj --primary-control stage1+plain3+adj --primary-objective ${OBJ} \
      "${BOOT[@]}"
  fi
}

for ds in ${DATASETS}; do run_dataset ${ds}; done
