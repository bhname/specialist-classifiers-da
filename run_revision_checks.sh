#!/usr/bin/env bash
# MAKE revision, round 1: cheap experiments 1-4 (CPU only, no GPU, no RoBERTa retraining).
#   base     : rerun the final system exactly as in the paper (same inputs/flags as run_robustness_checks.sh)
#              and save base + agent log-probs on all DEV/TEST utterances (--save-logp)      ~ minutes / corpus
#   analysis : revision_analysis.py
#                EXP 1 fusion-weight objective (accuracy | macro-F1 | mean | acc without macro-F1 loss)
#                      x grid (paper 0-1.5 | extended 0-5)                                      (R1.3)
#                EXP 2 confidence-aware selective fusion (rule | rule+confidence | confidence only) (R1.4)
#                EXP 3 per-label repaired / harmed + macro-F1 decomposition                      (R2.2)
#                EXP 4 Holm (confirmatory) / Benjamini-Hochberg (exploratory) multiplicity control (R2.3)
# Requirements: scikit-learn 1.9.0 (the paper's version; 1.8 changes the agents), results/robustness from
# run_robustness_checks.sh (EXP 4 exploratory family). Run from dialogue_act_memory/:
#   nohup bash run_revision_checks.sh > logs/revision.log 2>&1 &
#   DATASETS="mrda ami"  STAGE="base analysis"  BOOT=1000
set -euo pipefail
DATASETS="${DATASETS:-mrda ami}"
STAGE="${STAGE:-base analysis}"
BOOT="${BOOT:-1000}"
P=predictions.npz
OUT=results/revision
mkdir -p logs "${OUT}"

python - <<'PY'
import sklearn, sys
if sklearn.__version__ != "1.9.0":
    sys.exit(f"scikit-learn {sklearn.__version__} found; the paper used 1.9.0 (pip install scikit-learn==1.9.0)")
PY

common_args() {  # identical to run_robustness_checks.sh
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

if [[ " ${STAGE} " == *" base "* ]]; then
  for ds in ${DATASETS}; do
    common_args "${ds}"
    d=${OUT}/${ds}/base
    mkdir -p "${d}"
    python experiment_timing_agent.py "${COMMON[@]}" --output-dir "${d}" \
      --save-logp "${d}/revision_logp.npz" 2>&1 | tee "${d}/log.txt"
  done
fi

if [[ " ${STAGE} " == *" analysis "* ]]; then
  # the ami base module must be importable by the helper module; the MRDA loader is the default
  python revision_analysis.py --root "${OUT}" --robustness-root results/robustness --datasets ${DATASETS} \
    --bootstrap-samples "${BOOT}" --bootstrap-seed 1729 2>&1 | tee "${OUT}/summary.txt"
fi
echo "done: ${OUT}/summary.txt"
