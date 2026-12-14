#!/usr/bin/env bash
# Early fusion vs late-fusion agents.
#   STAGE=train    fine-tune RoBERTa-large (Stage-1 recipe) with timing + eGeMAPS features inside the model,
#                  seeds 42 44 46 (same seeds as the mtplain control); optional FEATURES="prosody wavlm timing"
#   STAGE=analyze  (CPU)  1) member level: ef_<f> vs mtplain, seed-matched (compare --pair-group)
#                         2) system level: Stage 1 + 3 early-fusion models (+ agents on top), and the paired
#                            comparison with the late-fusion system (results/<ds>_final_agents_acc)
#   STAGE=all      train + analyze (default)
#   DATASETS="mrda ami" (default)   GPU=5 (default)   FEATURES="prosody" (default)
# Needs: experiment_early_fusion.py, compare_fusion_systems.py, experiment_timing_agent.py (updated: writes
# system_predictions.npz), experiment_oracle_gap_attribution.py, experiment_mrda_oracle_gap_diagnostics.py,
# results/<ds>_prosody_egemaps.npz, and results/<ds>_final_agents_acc rerun with the updated timing-agent script.
set -euo pipefail
STAGE="${STAGE:-all}"
DATASETS="${DATASETS:-mrda ami}"
FEATURES="${FEATURES:-prosody}"
SEEDS=(42 44 46)
export CUDA_VISIBLE_DEVICES="${GPU:-5}"
P=predictions.npz

for ds in ${DATASETS}; do
  if [[ ${ds} == ami ]]; then
    D=(--base-module experiment_ami_roberta_cascades --data-path data/meetings_all)
    OUT=results/ami_oracle_gap
    S1="${AMI_S1:-results/ami_oracle_gap/analysis/stage1_inference/stage1_77fb4a31245c.npz}"
  else
    D=(--data-path data/meetings_ICSI)
    OUT=results/mrda_oracle_gap
    S1="${MRDA_S1:-results/mrda_consensus_macro_f1_rescore_seed42/stage1_inference_cache/inference_efbedcb9b9b3.npz}"
  fi
  C=${OUT}/candidates
  FEAT=results/${ds}_prosody_egemaps.npz

  if [[ ${STAGE} == all || ${STAGE} == train ]]; then
    for f in ${FEATURES}; do
      python experiment_early_fusion.py "${D[@]}" --output-dir ${OUT} --features ${f} --prosody-npz ${FEAT} \
        --seeds "${SEEDS[@]}"
    done
  fi

  if [[ ${STAGE} == all || ${STAGE} == analyze ]]; then
    for f in ${FEATURES}; do
      E=${C}/ef_${f}_h45
      # 1) member level, seed-matched: early-fusion model vs the same-code text-only control (mtplain)
      M=(); G=()
      for s in "${SEEDS[@]}"; do
        M+=(--model ef${s}=${E}/seed_${s}/${P} --model plain${s}=${C}/mtplain_h45/seed_${s}/${P})
        G+=(ef${s}:plain${s})
      done
      python experiment_mrda_oracle_gap_diagnostics.py compare "${D[@]}" --output-dir results/${ds}_early_fusion_${f}_members \
        --stage1-npz "${S1}" "${M[@]}" --pair-group early_vs_text=$(IFS=,; echo "${G[*]}") \
        --bootstrap-samples 1000 --bootstrap-seed 1729
      # 2) system level: Stage 1 + 3 early-fusion models, with the same agents on top
      EM=${E}/seed_42/${P},${E}/seed_44/${P},${E}/seed_46/${P}
      python experiment_timing_agent.py "${D[@]}" --stage1-npz "${S1}" --members "${EM}" \
        --prosody-npz ${FEAT} --agent-seeds 42 43 44 --min-class-count 300 --objective accuracy --no-importance \
        --output-dir results/${ds}_early_fusion_${f}_agents --bootstrap-samples 1000 --bootstrap-seed 1729
      # 3) early vs late fusion, paired on the same utterances
      L=${LATE_DIR:-results/${ds}_final_agents_acc}
      if [[ ! -f ${L}/system_predictions.npz ]]; then
        # late-fusion run predates system_predictions.npz -> rerun it once (same settings as run_final_agents.sh)
        echo "[${ds}] ${L}/system_predictions.npz missing -> rerunning the late-fusion system"
        LM=${C}/mtplain_h45/seed_42/${P},${C}/mtplain_h45/seed_44/${P},${C}/mtplain_h45/seed_46/${P}
        python experiment_timing_agent.py "${D[@]}" --stage1-npz "${S1}" --members "${LM}" \
          --prosody-npz ${FEAT} --agent-seeds 42 43 44 --min-class-count 300 --objective accuracy --no-importance \
          --output-dir ${L} --bootstrap-samples 1000 --bootstrap-seed 1729
      fi
      python compare_fusion_systems.py --output results/${ds}_early_vs_late_${f}.csv \
        --system stage1=${L}:stage1 --system seeds=${L}:ensemble \
        --system late=${L}:ensemble+prosody_agent \
        --system early=results/${ds}_early_fusion_${f}_agents:ensemble \
        --system early_plus_agents=results/${ds}_early_fusion_${f}_agents:ensemble+prosody_agent \
        --pair early:seeds --pair late:seeds --pair late:early --pair early_plus_agents:early --pair early_plus_agents:late
    done
  fi
done
