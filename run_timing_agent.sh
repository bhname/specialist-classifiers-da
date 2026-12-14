#!/usr/bin/env bash
# Timing probe v2: causal turn-timing agent for short / ambiguous utterances (CPU only).
#   PRIMARY contrast per base: base + timing_agent  vs  base + text_agent (same learner, same
#   TRAIN utterances, timing features removed) -> isolates the information in turn timing.
#   Bases: stage1, and the Stage-1 + 3-seed ensemble (is timing useful BEYOND seeds?).
# Run from dialogue_act_memory/ with experiment_timing_agent.py, experiment_oracle_gap_attribution.py
# and experiment_mrda_oracle_gap_diagnostics.py in the folder.
#   DATASETS="mrda ami" (default) | "mrda" | "ami"
#   TARGETS="short_or_ambiguous" (default); e.g. TARGETS="short_or_ambiguous ambiguous all"
set -euo pipefail
DATASETS="${DATASETS:-mrda ami}"
TARGETS="${TARGETS:-short_or_ambiguous}"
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
  MEMBERS=${C}/mtplain_h45/seed_42/${P},${C}/mtplain_h45/seed_44/${P},${C}/mtplain_h45/seed_46/${P}
  for tg in ${TARGETS}; do
    python experiment_timing_agent.py "${D[@]}" --output-dir results/${ds}_timing_agent_${tg} \
      --stage1-npz "${S1}" --members "${MEMBERS}" --target ${tg} \
      --bootstrap-samples 1000 --bootstrap-seed 1729
  done
done
