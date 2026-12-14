#!/usr/bin/env bash
# ASR experiment: does the prosody agent become MORE useful when transcripts contain recognition errors?
#
# Main version (no training): the text checkpoints are trained on gold transcripts and evaluated on
# Whisper transcripts of DEV/TEST (gold segmentation, so only the words change). The SAME checkpoints,
# agent recipe and utterances are run on gold DEV/TEST, so gold vs ASR is a clean pairing.
#   System = base checkpoint + other seed checkpoints (uniform ensemble) + late prosody agent
#   (HistGB on TRAIN short/ambiguous utterances, timing + eGeMAPS, 3 agent seeds, min-class 300,
#    protect-rare, weight chosen on DEV by accuracy) -- the final-system recipe.
#   PRIMARY: difference-in-differences (final - seeds)_ASR - (final - seeds)_gold, LOMO-DEV, TEST same direction.
#
# Stages (STAGE=..., default all = asr export agents summary)
#   asr        (GPU)  Whisper on DEV+TEST          -> data/<corpus>_asr        (+ _report: WER)
#   export     (GPU)  logits of each checkpoint on gold and ASR DEV/TEST
#   agents     (CPU)  final late-fusion run per condition -> results/<ds>_asr/agents_{gold,asr}
#   summary    (CPU)  gold vs ASR table + DiD          -> results/<ds>_asr/asr_summary.csv
# Optional
#   importance (CPU)  prosody-agent permutation importance on gold (paper interpretability table)
#   FULL version: models trained on ASR text (STAGE=asr_all, then train, agents_full, summary_full)
#     asr_all    (GPU, hours)  Whisper on TRAIN too  -> data/<corpus>_asr_all (reuses the DEV/TEST cache)
#     train      (GPU, 3 large runs/corpus) RoBERTa-large h45 seeds 42/44/46 on ASR text (train-candidates)
#     agents_full / summary_full: ASR-trained system vs the gold-trained large_h45 candidates
#
# Environment
#   DATASETS="mrda ami"   GPU=<id> (optional)   DATA_ROOT=<audio cache, same as prosody extraction>
#   ASR_MODEL=openai/whisper-large-v3 (or openai/whisper-large-v3-turbo, ~4x faster)   ASR_BS=32
#   MRDA_CKPTS / AMI_CKPTS = space-separated best_model dirs; the FIRST is the base ("stage1").
# Run from dialogue_act_memory/ next to the other experiment scripts.
set -euo pipefail
STAGE="${STAGE:-all}"
DATASETS="${DATASETS:-mrda ami}"
[[ -n "${GPU:-}" ]] && export CUDA_VISIBLE_DEVICES="${GPU}"
ASR_MODEL="${ASR_MODEL:-openai/whisper-large-v3}"
ASR_BS="${ASR_BS:-32}"
DATA_ROOT="${DATA_ROOT:-./audio_data}"
MRDA_CKPTS="${MRDA_CKPTS:-results/mrda_history_ablation/roberta-large/seed_42/context45/best_model results/mrda_history_ablation/roberta-large/seed_44/context45/best_model results/mrda_history_ablation/roberta-large/seed_46/context45/best_model}"
AMI_CKPTS="${AMI_CKPTS:-${AMI_S1_CKPT:-results/ami_roberta_large_seed42/context45/best_model} results/ami_roberta_large_seed44/context45/best_model results/ami_roberta_large_seed46/context45/best_model}"
LARGE_RECIPE=(--model-name FacebookAI/roberta-large --history-size 45 --max-length 512 --future-size 0
              --epochs 5 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0
              --batch-size 8 --grad-accum 1 --select-metric macro_f1)
AGENT=(--agent-seeds 42 43 44 --min-class-count 300 --objective accuracy --no-wavlm
       --bootstrap-samples 1000 --bootstrap-seed 1729)
mkdir -p logs

setup () {
  if [[ $1 == ami ]]; then
    B=(--base-module experiment_ami_roberta_cascades); GOLD=data/meetings_all; DSN=ami; CK=(${AMI_CKPTS})
  else
    B=(); GOLD=data/meetings_ICSI; DSN=icsi; CK=(${MRDA_CKPTS})
  fi
  ASR=${GOLD}_asr; ASR_ALL=${GOLD}_asr_all
  R=results/$1_asr
  PROS=results/$1_prosody_egemaps.npz
  CAND=results/$1_oracle_gap/candidates/large_h45     # gold-trained large h45 seeds (FULL comparison)
}

cfg () {  # cfg <best_model dir> <key> <default>: history_size / max_length from run_config.json
  python - "$1" "$2" "$3" <<'PY'
import json, sys, pathlib
ckpt, key, default = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
for f in (ckpt.parent / "run_config.json", ckpt / "run_config.json"):
    if f.exists():
        c = json.loads(f.read_text())
        v = c.get(key) if key in c else (c.get("history_sizes", [default])[0] if key == "history_size" else None)
        if v is not None:
            print(v); break
else:
    print(default)
PY
}

npz_of () { ls $1/stage1_inference/stage1_*.npz | head -n 1; }   # export dir -> logits npz

run_agents () {  # run_agents <data> <base npz> <members csv> <out dir> <log> [extra...]
  local data=$1 base=$2 mem=$3 out=$4 log=$5; shift 5
  python experiment_timing_agent.py "${B[@]}" --data-path ${data} --stage1-npz "${base}" --members "${mem}" \
    --prosody-npz ${PROS} "${AGENT[@]}" --output-dir ${out} "$@" 2>&1 | tee logs/${log}.log
}

has () { [[ ${STAGE} == all || ${STAGE} == "$1" ]]; }

for ds in ${DATASETS}; do
  setup ${ds}
  mkdir -p ${R}

  if has asr; then
    python asr_transcribe.py --dataset ${DSN} "${B[@]}" --data-path ${GOLD} --out-data ${ASR} \
      --replace-splits DEV TEST --model ${ASR_MODEL} --batch-size ${ASR_BS} --data-root "${DATA_ROOT}" \
      2>&1 | tee logs/${ds}_asr_transcribe.log
  fi

  if has export; then
    [[ -d ${ASR} ]] || { echo "missing ${ASR} (run STAGE=asr first)"; exit 1; }
    for k in "${!CK[@]}"; do
      c=${CK[$k]}
      [[ -d ${c} ]] || { echo "checkpoint not found: ${c}  (set ${ds^^}_CKPTS; list: find results -path '*context45/best_model' -type d)"; exit 1; }
      H=${HISTORY:-$(cfg ${c} history_size 45)}; ML=${MAXLEN:-$(cfg ${c} max_length 512)}
      for cond in gold asr; do
        data=$([[ ${cond} == gold ]] && echo ${GOLD} || echo ${ASR})
        echo "[${ds} ${cond} m${k}] ${c}  history=${H}  max_length=${ML}"
        # one output dir per (condition, checkpoint): the inference cache key does not include the data path
        python experiment_mrda_oracle_gap_diagnostics.py compare "${B[@]}" --data-path ${data} \
          --output-dir ${R}/export_${cond}_m${k} --stage1-checkpoint ${c} --stage1-history-size ${H} \
          --stage1-max-length ${ML} --bootstrap-samples 0 2>&1 | tee logs/${ds}_asr_export_${cond}_m${k}.log
      done
    done
  fi

  if has agents; then
    for cond in gold asr; do
      data=$([[ ${cond} == gold ]] && echo ${GOLD} || echo ${ASR})
      base=$(npz_of ${R}/export_${cond}_m0); mem=""
      for k in "${!CK[@]}"; do [[ ${k} == 0 ]] || mem+="${mem:+,}$(npz_of ${R}/export_${cond}_m${k})"; done
      run_agents ${data} "${base}" "${mem}" ${R}/agents_${cond} ${ds}_asr_agents_${cond} --no-importance
    done
  fi

  if has summary; then
    python experiment_asr_summary.py --pair ${ds}=${R}/agents_gold,${R}/agents_asr \
      --asr-report ${ASR}_report --output ${R}/asr_summary.csv 2>&1 | tee logs/${ds}_asr_summary.log
  fi

  # ------------------------------ optional ------------------------------
  if [[ ${STAGE} == importance ]]; then
    S1=$(npz_of ${R}/export_gold_m0); mem=""
    for k in "${!CK[@]}"; do [[ ${k} == 0 ]] || mem+="${mem:+,}$(npz_of ${R}/export_gold_m${k})"; done
    run_agents ${GOLD} "${S1}" "${mem}" ${R}/agents_gold_importance ${ds}_prosody_importance
    echo "Top features: ${R}/agents_gold_importance/timing_agent_feature_importance.csv"
  fi

  if [[ ${STAGE} == asr_all ]]; then
    python asr_transcribe.py --dataset ${DSN} "${B[@]}" --data-path ${GOLD} --out-data ${ASR_ALL} \
      --replace-splits TRAIN DEV TEST --model ${ASR_MODEL} --batch-size ${ASR_BS} --data-root "${DATA_ROOT}" \
      2>&1 | tee logs/${ds}_asr_transcribe_all.log
  fi

  if [[ ${STAGE} == train ]]; then
    [[ -d ${ASR_ALL} ]] || { echo "missing ${ASR_ALL} (run STAGE=asr_all first)"; exit 1; }
    python experiment_mrda_oracle_gap_diagnostics.py train-candidates "${B[@]}" --data-path ${ASR_ALL} \
      --output-dir ${R}_full --condition large_h45 "${LARGE_RECIPE[@]}" --seeds 42 44 46 \
      2>&1 | tee logs/${ds}_asr_train.log
  fi

  if [[ ${STAGE} == agents_full ]]; then
    P=predictions.npz
    for f in ${CAND}/seed_{42,44,46}/${P} ${R}_full/candidates/large_h45/seed_{42,44,46}/${P}; do
      [[ -f ${f} ]] || { echo "missing ${f}"; exit 1; }
    done
    run_agents ${GOLD} ${CAND}/seed_42/${P} ${CAND}/seed_44/${P},${CAND}/seed_46/${P} \
      ${R}_full/agents_gold ${ds}_asr_full_agents_gold --no-importance
    A=${R}_full/candidates/large_h45
    run_agents ${ASR_ALL} ${A}/seed_42/${P} ${A}/seed_44/${P},${A}/seed_46/${P} \
      ${R}_full/agents_asr ${ds}_asr_full_agents_asr --no-importance
  fi

  if [[ ${STAGE} == summary_full ]]; then
    python experiment_asr_summary.py --pair ${ds}_full=${R}_full/agents_gold,${R}_full/agents_asr \
      --asr-report ${ASR_ALL}_report --output ${R}_full/asr_summary.csv 2>&1 | tee logs/${ds}_asr_full_summary.log
  fi
done
