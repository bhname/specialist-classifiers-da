#!/usr/bin/env bash
# Prosody agent: streaming eGeMAPS extraction from headset audio, then the targeted fusion test.
#   STAGE=smoke    one meeting per corpus (check download, decoding, speaker->headset mapping)
#   STAGE=extract  all meetings (download -> features -> delete audio; ~1 GB peak disk)
#   STAGE=agent    timing -> prosody (eGeMAPS) -> wavlm agents (3 agent seeds, weight = accuracy at no DEV macro-F1 loss)
#   WavLM (microsoft/wavlm-base-plus, layers 4-8 mean) runs in the same pass on the GPUs in WAVLM_GPUS.
#   STAGE=all      extract + agent (default)
#   DATASETS="ami mrda" (default)
# Run from dialogue_act_memory/ with extract_prosody_features.py, download_headset_audio.py,
# experiment_timing_agent.py, experiment_oracle_gap_attribution.py, experiment_mrda_oracle_gap_diagnostics.py.
set -euo pipefail
STAGE="${STAGE:-all}"
DATASETS="${DATASETS:-ami mrda}"
DATA_ROOT="${DATA_ROOT:-./audio_data}"
export DATA_ROOT
SEEDS="${SEEDS:-42 43 44}"
WAVLM_GPUS="${WAVLM_GPUS:-5,7}"
export CUDA_VISIBLE_DEVICES="${WAVLM_GPUS}"
NGPU=$(echo "${WAVLM_GPUS}" | tr ',' '\n' | wc -l)
WDEV=$(seq -s, -f "cuda:%g" 0 $((NGPU - 1)))
WAVLM=(--wavlm --wavlm-devices "${WDEV}")
P=predictions.npz

for ds in ${DATASETS}; do
  if [[ ${ds} == ami ]]; then
    D=(--base-module experiment_ami_roberta_cascades --data-path data/meetings_all)
    CORPUS=ami; SMOKE=ES2002a
    C=results/ami_oracle_gap/candidates
    S1="${AMI_S1:-results/ami_oracle_gap/analysis/stage1_inference/stage1_77fb4a31245c.npz}"
  else
    D=(--data-path data/meetings_ICSI)
    CORPUS=icsi; SMOKE=Bdb001
    C=results/mrda_oracle_gap/candidates
    S1="${MRDA_S1:-results/mrda_consensus_macro_f1_rescore_seed42/stage1_inference_cache/inference_efbedcb9b9b3.npz}"
  fi
  FEAT=results/${ds}_prosody_egemaps.npz

  if [[ ${STAGE} == smoke ]]; then
    python extract_prosody_features.py --dataset ${CORPUS} "${D[@]}" --meetings ${SMOKE} --workers 1 \
      "${WAVLM[@]}" --out results/${ds}_prosody_smoke.npz
    continue
  fi
  if [[ ${STAGE} == all || ${STAGE} == extract ]]; then
    # --delete-all-audio also removes headset files downloaded earlier (frees the 9.6 GB AMI copy)
    python extract_prosody_features.py --dataset ${CORPUS} "${D[@]}" --workers 4 --delete-all-audio \
      "${WAVLM[@]}" --out ${FEAT}
  fi
  if [[ ${STAGE} == all || ${STAGE} == agent ]]; then
    M=${C}/mtplain_h45/seed_42/${P},${C}/mtplain_h45/seed_44/${P},${C}/mtplain_h45/seed_46/${P}
    for s in ${SEEDS}; do
      python experiment_timing_agent.py "${D[@]}" --stage1-npz "${S1}" --members "${M}" \
        --prosody-npz ${FEAT} --objective acc_at_mf1 --seed ${s} \
        --output-dir results/${ds}_prosody_agent_seed${s} --bootstrap-samples 1000 --bootstrap-seed 1729
    done
  fi
done
