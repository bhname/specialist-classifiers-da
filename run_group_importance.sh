#!/usr/bin/env bash
# Grouped permutation importance of the prosody agent (CPU, ~10 min per corpus and condition).
# Groups: text, timing, loudness, pitch, spectral, voice_quality, formants, rhythm (+ wavlm with WAVLM=1),
# plus composites "ALL acoustic" and "ALL non-lexical". Each group's columns are shuffled together across
# target utterances; reported: drop of agent accuracy, of fused-system accuracy / target accuracy / macro-F1
# at the DEV-selected weight, and the share of the agent's gain over the seed ensemble that the group carries.
# Reuses the exports of run_asr_experiment.sh (results/<ds>_asr/export_<cond>_m*).
#   DATASETS="mrda ami"  CONDS="gold asr"  WAVLM=0|1  REPEATS=5
set -euo pipefail
DATASETS="${DATASETS:-mrda ami}"
CONDS="${CONDS:-gold asr}"
REPEATS="${REPEATS:-5}"
W=(--no-wavlm); TAG=""
[[ "${WAVLM:-0}" == 1 ]] && { W=(); TAG="_wavlm"; }
npz () { ls $1/stage1_inference/stage1_*.npz | head -n 1; }
mkdir -p logs
for ds in ${DATASETS}; do
  if [[ ${ds} == ami ]]; then B=(--base-module experiment_ami_roberta_cascades); GOLD=data/meetings_all; else B=(); GOLD=data/meetings_ICSI; fi
  R=results/${ds}_asr
  for cond in ${CONDS}; do
    data=$([[ ${cond} == gold ]] && echo ${GOLD} || echo ${GOLD}_asr)
    E=${R}/export_${cond}
    mem=$(ls -d ${E}_m* | sort | tail -n +2 | while read d; do npz $d; done | paste -sd, -)
    python experiment_timing_agent.py "${B[@]}" --data-path ${data} --stage1-npz "$(npz ${E}_m0)" --members "${mem}" \
      --prosody-npz results/${ds}_prosody_egemaps.npz "${W[@]}" --agent-seeds 42 43 44 --min-class-count 300 \
      --objective accuracy --no-importance --group-importance --importance-repeats ${REPEATS} \
      --bootstrap-samples 200 --bootstrap-seed 1729 --output-dir ${R}/group_importance_${cond}${TAG} \
      2>&1 | tee logs/${ds}_group_importance_${cond}${TAG}.log
  done
done
echo "Tables: results/<ds>_asr/group_importance_<cond>${TAG}/group_importance.csv"
