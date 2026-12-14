#!/usr/bin/env bash
# Final consolidated agent run (CPU): one pre-declared result per corpus and objective.
#   * each agent = average of 3 seeds (42 43 44) -> one agent per type, lower selection variance
#   * agents model only frequent target labels (>= MIN_CLASS TRAIN examples); everything else is OTHER
#   * --protect-rare (default in the script): no fusion when the base predicts a label the agent does not model
#   * nested chain text -> timing -> prosody (eGeMAPS) -> wavlm, each tested against the previous one
#   * two DEV weight objectives: accuracy | accuracy with <= 0.5 pp DEV macro-F1 loss
# Bases: Stage 1 and Stage 1 + 3 mtplain seeds (ensemble). PRIMARY rows in timing_agent_contrasts.csv.
# Run from dialogue_act_memory/ with experiment_timing_agent.py, experiment_oracle_gap_attribution.py,
# experiment_mrda_oracle_gap_diagnostics.py; needs results/{ami,mrda}_prosody_egemaps.npz.
#   DATASETS="ami mrda" (default)   MIN_CLASS=300 (default)
set -euo pipefail
DATASETS="${DATASETS:-ami mrda}"
MIN_CLASS="${MIN_CLASS:-300}"
P=predictions.npz

for ds in ${DATASETS}; do
  if [[ ${ds} == ami ]]; then
    D=(--base-module experiment_ami_roberta_cascades --data-path data/meetings_all)
    C=results/ami_oracle_gap/candidates
    S1="${AMI_S1:-results/ami_oracle_gap/analysis/stage1_inference/stage1_77fb4a31245c.npz}"
  else
    D=(--data-path data/meetings_ICSI)
    C=results/mrda_oracle_gap/candidates
    S1="${MRDA_S1:-results/mrda_consensus_macro_f1_rescore_seed42/stage1_inference_cache/inference_efbedcb9b9b3.npz}"
  fi
  M=${C}/mtplain_h45/seed_42/${P},${C}/mtplain_h45/seed_44/${P},${C}/mtplain_h45/seed_46/${P}
  COMMON=("${D[@]}" --stage1-npz "${S1}" --members "${M}" --prosody-npz results/${ds}_prosody_egemaps.npz
          --agent-seeds 42 43 44 --min-class-count ${MIN_CLASS} --bootstrap-samples 1000 --bootstrap-seed 1729)
  python experiment_timing_agent.py "${COMMON[@]}" --objective accuracy \
    --output-dir results/${ds}_final_agents_acc
  python experiment_timing_agent.py "${COMMON[@]}" --objective acc_at_mf1 --mf1-budget 0.5 --no-importance \
    --output-dir results/${ds}_final_agents_mf05
done
