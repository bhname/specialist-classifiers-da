#!/usr/bin/env bash
# Two final experiments before writing.
#   STAGE=ablation (CPU, ~30-60 min) acoustic-family ablation agents: text + timing + {loudness | pitch | spectral |
#                  loudness+pitch}, next to the timing and full-eGeMAPS (prosody) agents; gold and ASR text, both corpora.
#                  Contrasts per subset: "ABL <s> vs timing", "ABL full eGeMAPS vs <s>", "ABL <s> agent vs base".
#                  Also writes agent_costs.csv (fit time, trees/nodes, CPU predict time) for every agent.
#   STAGE=cost     (GPU, ~5 min) per-utterance inference cost: text model, eGeMAPS, agent -> results/<ds>_cost.csv
#   STAGE=all      both (default)
# Reuses the exports of run_asr_experiment.sh (results/<ds>_asr/export_{gold,asr}_m*).
#   DATASETS="mrda ami"  CONDS="gold asr"  SUBSETS="loudness pitch spectral loudness+pitch"  WAVLM_COST=0|1
set -euo pipefail
STAGE="${STAGE:-all}"
DATASETS="${DATASETS:-mrda ami}"
CONDS="${CONDS:-gold asr}"
SUBSETS="${SUBSETS:-loudness pitch spectral loudness+pitch}"
MRDA_CKPT="${MRDA_CKPT:-results/mrda_history_ablation/roberta-large/seed_42/context45/best_model}"
AMI_CKPT="${AMI_CKPT:-results/roberta_large_history_ablation_512/context45/best_model}"
npz () { ls $1/stage1_inference/stage1_*.npz | head -n 1; }
mkdir -p logs
for ds in ${DATASETS}; do
  if [[ ${ds} == ami ]]; then B=(--base-module experiment_ami_roberta_cascades); GOLD=data/meetings_all; CK=${AMI_CKPT}
  else B=(); GOLD=data/meetings_ICSI; CK=${MRDA_CKPT}; fi
  R=results/${ds}_asr
  if [[ ${STAGE} == all || ${STAGE} == ablation ]]; then
    for cond in ${CONDS}; do
      data=$([[ ${cond} == gold ]] && echo ${GOLD} || echo ${GOLD}_asr)
      E=${R}/export_${cond}
      mem=$(ls -d ${E}_m* | sort | tail -n +2 | while read d; do npz $d; done | paste -sd, -)
      python experiment_timing_agent.py "${B[@]}" --data-path ${data} --stage1-npz "$(npz ${E}_m0)" --members "${mem}" \
        --prosody-npz results/${ds}_prosody_egemaps.npz --no-wavlm --prosody-subsets ${SUBSETS} \
        --agent-seeds 42 43 44 --min-class-count 300 --objective accuracy --no-importance \
        --bootstrap-samples 1000 --bootstrap-seed 1729 --output-dir ${R}/ablation_${cond} \
        2>&1 | tee logs/${ds}_ablation_${cond}.log
    done
  fi
  if [[ ${STAGE} == all || ${STAGE} == cost ]]; then
    W=(); [[ "${WAVLM_COST:-0}" == 1 ]] && W=(--wavlm)
    python experiment_cost_latency.py "${B[@]}" --data-path ${GOLD} --checkpoint ${CK} \
      --agent-costs ${R}/ablation_gold/agent_costs.csv --ensemble-size 3 "${W[@]}" \
      --output results/${ds}_cost.csv 2>&1 | tee logs/${ds}_cost.log
  fi
done
