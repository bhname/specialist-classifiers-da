#!/usr/bin/env bash
# Paper tables: baseline seed spreads + per-class F1.
#   STAGE=train   (GPU) RoBERTa-base h35 at seeds 42 44 46 with one code path (condition base_h35);
#                 finished seeds are reused. Default corpus: MRDA only (BASE_DATASETS="mrda ami" for both).
#   STAGE=tables  (CPU) seed spread (RoBERTa-large h45 seeds 42/44/46, base_h35 if trained, original Stage 1)
#                 + per-class F1 tables (Stage 1 / + 3 seeds / final, final - Stage 1 with bootstrap CI)
#   STAGE=all     train + tables
# The base recipe below must match the one used in the original history ablation (override via env).
# Run from dialogue_act_memory/ with experiment_paper_tables.py and experiment_mrda_oracle_gap_diagnostics.py.
#   GPU=5 (default)   DATASETS="mrda ami" (tables)
set -euo pipefail
STAGE="${STAGE:-all}"
DATASETS="${DATASETS:-mrda ami}"
BASE_DATASETS="${BASE_DATASETS:-mrda}"
export CUDA_VISIBLE_DEVICES="${GPU:-5}"
SEEDS=(42 44 46)
BASE_RECIPE=(--model-name "${BASE_MODEL:-FacebookAI/roberta-base}" --history-size "${BASE_HISTORY:-35}"
             --max-length "${BASE_MAXLEN:-512}" --epochs "${BASE_EPOCHS:-5}" --learning-rate "${BASE_LR:-2e-5}"
             --batch-size "${BASE_BS:-8}" --grad-accum 1 --weight-decay 0.01 --warmup-ratio 0.1
             --gradient-clip 1.0 --future-size 0 --select-metric macro_f1)
P=predictions.npz
mkdir -p logs

setup () {
  if [[ $1 == ami ]]; then
    D=(--base-module experiment_ami_roberta_cascades --data-path data/meetings_all)
    OUT=results/ami_oracle_gap
    S1="${AMI_S1:-results/ami_oracle_gap/analysis/stage1_inference/stage1_77fb4a31245c.npz}"
    REFS=()
  else
    D=(--data-path data/meetings_ICSI)
    OUT=results/mrda_oracle_gap
    S1="${MRDA_S1:-results/mrda_consensus_macro_f1_rescore_seed42/stage1_inference_cache/inference_efbedcb9b9b3.npz}"
    REFS=(--reference "Speaker Graph=66.32/40.06" --reference "Turn Modeling=67.0/38.77"
          --reference "Qamar RoBERTa-base=nan/36.33")
  fi
  C=${OUT}/candidates
  L=results/$1_final_agents_acc_v2
}

if [[ ${STAGE} == all || ${STAGE} == train ]]; then
  for ds in ${BASE_DATASETS}; do
    setup ${ds}
    python experiment_mrda_oracle_gap_diagnostics.py train-candidates "${D[@]}" --output-dir ${OUT} \
      --condition base_h35 "${BASE_RECIPE[@]}" --seeds "${SEEDS[@]}" 2>&1 | tee logs/${ds}_base_h35_train.log
  done
fi

if [[ ${STAGE} == all || ${STAGE} == tables ]]; then
  for ds in ${DATASETS}; do
    setup ${ds}
    [[ -f ${L}/system_predictions.npz ]] || { echo "missing ${L}/system_predictions.npz (run run_final_gap_attribution.sh first)"; exit 1; }
    CFG=(--config "RoBERTa-large h45=${C}/large_h45/seed_42/${P},${C}/large_h45/seed_44/${P},${C}/large_h45/seed_46/${P}")
    if ls ${C}/base_h35/seed_*/complete.json >/dev/null 2>&1; then
      B=$(ls ${C}/base_h35/seed_*/${P} | paste -sd, -)
      CFG+=(--config "RoBERTa-base h35=${B}")
    fi
    python experiment_paper_tables.py seed-spread --gold-npz ${L}/system_predictions.npz "${CFG[@]}" \
      --single "Stage 1 (original)=${S1}" "${REFS[@]}" --output-dir results/${ds}_paper_tables \
      2>&1 | tee logs/${ds}_seed_spread.log
    TS=()
    [[ -f results/${ds}_final_gap_attribution/final_per_class.csv ]] && \
      TS=(--train-support-csv results/${ds}_final_gap_attribution/final_per_class.csv)
    python experiment_paper_tables.py per-class --system-npz ${L}/system_predictions.npz \
      --system "Stage 1=stage1" --system "+ 3 seeds=ensemble" --system "Final=ensemble+prosody_agent" \
      --pair "Final:Stage 1" --pair "Final:+ 3 seeds" "${TS[@]}" --output-dir results/${ds}_paper_tables \
      2>&1 | tee logs/${ds}_per_class.log
  done
fi
