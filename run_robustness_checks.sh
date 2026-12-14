#!/usr/bin/env bash
# Final robustness checks requested in review (CPU only; no GPU needed).
#   base : final system rerun + raw vs speaker-normalised loudness ablation + per-utterance dump
#   sens : target-selection threshold sensitivity (one factor at a time)
#   summary : sensitivity table, fusion-weight stability, normalisation coverage, raw-vs-spkz contrast,
#             meeting-level sign-flip permutation test
# Run from dialogue_act_memory/ (needs experiment_timing_agent.py and its helper modules).
#   DATASETS="mrda ami"  STAGE="base sens summary"  BOOT=1000
set -euo pipefail
DATASETS="${DATASETS:-mrda ami}"
STAGE="${STAGE:-base sens summary}"
BOOT="${BOOT:-1000}"
P=predictions.npz
OUT=results/robustness

common_args() {  # $1 = dataset; fills array COMMON (same inputs as run_final_agents.sh)
  local ds=$1 D C S1
  if [[ ${ds} == ami ]]; then
    D=(--base-module experiment_ami_roberta_cascades --data-path data/meetings_all)
    C=results/ami_oracle_gap/candidates
    S1="${AMI_S1:-results/ami_oracle_gap/analysis/stage1_inference/stage1_77fb4a31245c.npz}"
  else
    D=(--data-path data/meetings_ICSI)
    C=results/mrda_oracle_gap/candidates
    S1="${MRDA_S1:-results/mrda_consensus_macro_f1_rescore_seed42/stage1_inference_cache/inference_efbedcb9b9b3.npz}"
  fi
  local M=${C}/mtplain_h45/seed_42/${P},${C}/mtplain_h45/seed_44/${P},${C}/mtplain_h45/seed_46/${P}
  COMMON=("${D[@]}" --stage1-npz "${S1}" --members "${M}" --prosody-npz results/${ds}_prosody_egemaps.npz
          --no-wavlm --agent-seeds 42 43 44 --min-class-count 300 --objective accuracy
          --bootstrap-samples "${BOOT}" --bootstrap-seed 1729 --no-importance)
}

for ds in ${DATASETS}; do
  common_args "${ds}"
  if [[ " ${STAGE} " == *" base "* ]]; then
    d=${OUT}/${ds}/base
    mkdir -p "${d}"
    python experiment_timing_agent.py "${COMMON[@]}" --output-dir "${d}" \
      --prosody-subsets loudness loudness:raw loudness:spkz spkz \
      --dump-examples "${d}/examples.csv" 2>&1 | tee "${d}/log.txt"
  fi
  if [[ " ${STAGE} " == *" sens "* ]]; then
    # defaults: --short-words 3 --ambiguity-share 0.8 --min-text-count 5
    for v in "short2:--short-words 2" "short4:--short-words 4" \
             "share07:--ambiguity-share 0.7" "share09:--ambiguity-share 0.9" \
             "count3:--min-text-count 3" "count10:--min-text-count 10"; do
      name=${v%%:*}; extra=${v#*:}
      d=${OUT}/${ds}/sens_${name}
      mkdir -p "${d}"
      # shellcheck disable=SC2086
      python experiment_timing_agent.py "${COMMON[@]}" ${extra} --output-dir "${d}" 2>&1 | tee "${d}/log.txt"
    done
  fi
done

if [[ " ${STAGE} " == *" summary "* ]]; then
  python robustness_summary.py --root "${OUT}" --datasets ${DATASETS} | tee "${OUT}/summary.txt"
fi
