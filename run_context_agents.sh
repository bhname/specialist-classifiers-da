#!/usr/bin/env bash
# Context agents on top of the final prosody agent (CPU). Same settings as the final run
# (3 agent seeds, min-class 300, protect-rare, DEV weight by accuracy); WavLM off (not in the final system).
#   ctx_turn_agent     prosody agent + previous other-speaker turn (gap, length, '?', text identity)
#   ctx_prosody_agent  ctx_turn + eGeMAPS of that turn                 -> PRIMARY vs prosody (experiment 3)
#   spk_style_agent    prosody agent + speaker style so far (no labels) -> PRIMARY vs prosody (experiment 4)
#   ctx_gold_agent     prosody agent + GOLD labels of the previous turns -> CEILING, never a system
# Decision (ensemble base): CEILING n.s. on LOMO-DEV -> context cannot close the gap, stop adding agents.
#   Otherwise an agent passes if it beats prosody on LOMO-DEV and TEST goes the same way, on both corpora.
# Run from dialogue_act_memory/ with experiment_timing_agent.py (context version),
# experiment_oracle_gap_attribution.py, experiment_mrda_oracle_gap_diagnostics.py.
#   DATASETS="mrda ami" (default)
set -euo pipefail
DATASETS="${DATASETS:-mrda ami}"
P=predictions.npz
mkdir -p logs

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
  python experiment_timing_agent.py "${D[@]}" --stage1-npz "${S1}" --members "${M}" \
    --prosody-npz results/${ds}_prosody_egemaps.npz --agent-seeds 42 43 44 --min-class-count 300 \
    --objective accuracy --no-wavlm --no-importance --context-agents \
    --output-dir results/${ds}_context_agents --bootstrap-samples 1000 --bootstrap-seed 1729 \
    2>&1 | tee logs/${ds}_context_agents.log
done
