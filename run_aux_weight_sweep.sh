#!/usr/bin/env bash
# MAKE revision, item 5 (reviewer 2): auxiliary-loss weight sweep for the pre-task agents.
#   train    (GPU) RoBERTa-large, Stage-1 recipe, loss = CE(DA) + lambda * CE(aux) for every TASK x WEIGHT x SEED
#                  (experiment_capability_finetune.py; lambda 0.25 and the lambda-0 control mtplain already exist
#                   from run_matched_seed_controls.sh and are reused, not retrained)
#   analyze  (CPU) aux_weight_sweep.py: seed-matched member contrasts, set-level contrast, auxiliary accuracy
# Cost: one RoBERTa-large fine-tune per TASK x WEIGHT x SEED (defaults: 2 x 3 x 1 = 6 runs on MRDA).
#   For seed-averaged and set-level results use SEEDS="42 44 46" (18 runs), or TASKS=tm first (9 runs).
# Environment:  DATASETS="mrda" | "ami" | "mrda ami"   TASKS="tm cf"   WEIGHTS="0.1 0.5 1.0"   SEEDS="42"
#               STAGE="train analyze"   CUDA_VISIBLE_DEVICES=<gpu>
# Run from dialogue_act_memory/:   nohup bash run_aux_weight_sweep.sh > logs/aux_sweep.log 2>&1 &
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
DATASETS="${DATASETS:-mrda}"
TASKS="${TASKS:-tm cf}"
WEIGHTS="${WEIGHTS:-0.1 0.5 1.0}"
SEEDS="${SEEDS:-42}"
STAGE="${STAGE:-train analyze}"
BOOT="${BOOT:-1000}"
TRAIN=experiment_capability_finetune.py
mkdir -p logs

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

  if [[ " ${STAGE} " == *" train "* ]]; then
    for s in ${SEEDS}; do            # seed-major: a complete seed is available early
      for t in ${TASKS}; do
        for w in ${WEIGHTS}; do
          [[ ${w} == 0.25 ]] && continue   # paper setting: existing cap_${t}_h45 runs
          cond=cap_${t}_w${w/./p}_h45
          echo "[${ds}] ${cond} seed ${s} (lambda ${w})"
          python ${TRAIN} "${D[@]}" --output-dir ${OUT} --aux-task ${t} --aux-weight ${w} \
            --condition ${cond} --seeds ${s} 2>&1 | tee logs/${ds}_${cond}_s${s}.log
        done
      done
      # matched lambda-0 control for this seed (reused if it already exists)
      python ${TRAIN} "${D[@]}" --output-dir ${OUT} --aux-task none --seeds ${s} 2>&1 | tee logs/${ds}_mtplain_s${s}.log
    done
  fi

  if [[ " ${STAGE} " == *" analyze "* ]]; then
    S1ARG=(); [[ -f ${S1} ]] && S1ARG=(--stage1-npz "${S1}")
    python aux_weight_sweep.py "${D[@]}" --candidates ${OUT}/candidates --tasks ${TASKS} \
      --weights 0 ${WEIGHTS} 0.25 --seeds ${SEEDS} ${S1ARG[@]+"${S1ARG[@]}"} --output-dir results/${ds}_aux_weight_sweep \
      --bootstrap-samples ${BOOT} --bootstrap-seed 1729 2>&1 | tee results/${ds}_aux_weight_sweep.txt
  fi
done
