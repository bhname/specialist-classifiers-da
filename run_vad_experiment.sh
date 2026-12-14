#!/usr/bin/env bash
# MAKE revision, item 6 (reviewer 2): automatic speech-activity boundaries instead of manual ones.
# Builds on run_asr_experiment.sh (needs its Whisper corpus <gold>_asr and logits export dirs results/<ds>_asr/export_*).
#
#   vad      (CPU, downloads headset audio)  Silero VAD on every headset channel; corpus copies with VAD times
#            for the manual-text and the Whisper-text corpus: data/<corpus>_vad_<mode>, data/<corpus>_asr_vad_<mode>
#   prosody  (CPU)  eGeMAPS + speaker-normalised features re-extracted on the VAD boundaries
#   agents   (CPU)  final-system recipe on the VAD corpora; text-model logits reused from the export dirs
#            (text models see the same words; timing, prosody, target set and agent are recomputed)
#   summary  (CPU)  experiment_asr_summary.py pairs (same utterances, matched by id):
#              manual_text : manual boundaries vs VAD boundaries, manual words
#              asr_text    : manual boundaries vs VAD boundaries, Whisper words
#              automatic   : manual boundaries + manual words  vs  VAD boundaries + Whisper words
#            "DiD" in its output = (final - seeds)_VAD - (final - seeds)_manual-boundaries;
#            within-condition rows = agent vs seeds and prosody vs timing on VAD boundaries.
#   Optional STAGE=asr_vad, export_vad, agents_vad_asr (GPU): re-transcribe DEV/TEST with Whisper cut at the
#            VAD boundaries (refine mode) and re-export the text logits -> words also from automatic boundaries.
#
# Modes (vad_segment.py): refine = boundaries snapped to detected speech within +-TOL s (mild);
#                         segment = unit takes its pause-delimited VAD region (strict, shared regions).
# Environment: DATASETS="ami" (default) | "mrda ami"   MODES="refine segment"   STAGE="vad prosody agents summary"
#              DATA_ROOT=<audio cache>  WORKERS=8  TOL=0.5  GPU=<id> (optional stages)  ASR_MODEL as in run_asr_experiment.sh
# Requirements: pip install silero-vad   (torch is already installed); scikit-learn 1.9.0
# Run from dialogue_act_memory/:   nohup bash run_vad_experiment.sh > logs/vad.log 2>&1 &
set -euo pipefail
DATASETS="${DATASETS:-ami}"
MODES="${MODES:-refine segment}"
STAGE="${STAGE:-vad prosody agents summary}"
DATA_ROOT="${DATA_ROOT:-./audio_data}"
WORKERS="${WORKERS:-8}"
TOL="${TOL:-0.5}"
ASR_MODEL="${ASR_MODEL:-openai/whisper-large-v3}"
ASR_BS="${ASR_BS:-32}"
[[ -n "${GPU:-}" ]] && export CUDA_VISIBLE_DEVICES="${GPU}"
AGENT=(--agent-seeds 42 43 44 --min-class-count 300 --objective accuracy --no-wavlm --no-importance
       --bootstrap-samples 1000 --bootstrap-seed 1729)
mkdir -p logs
has () { [[ " ${STAGE} " == *" $1 "* ]]; }

if has vad && ! python -c "import silero_vad" 2>/dev/null; then echo "pip install silero-vad"; exit 1; fi

setup () {
  if [[ $1 == ami ]]; then
    B=(--base-module experiment_ami_roberta_cascades); GOLD=data/meetings_all; DSN=ami
  else
    B=(); GOLD=data/meetings_ICSI; DSN=icsi
  fi
  ASR=${GOLD}_asr
  R=results/$1_asr                 # run_asr_experiment.sh outputs (export_*, agents_gold, agents_asr)
  V=results/$1_vad
}

npz_of () { ls $1/stage1_inference/stage1_*.npz | head -n 1; }
members_of () {  # members_of <export prefix>: comma list of m1.. logits
  local pre=$1 out="" d
  for d in ${pre}_m[1-9]*; do out+="${out:+,}$(npz_of ${d})"; done
  echo "${out}"
}

for ds in ${DATASETS}; do
  setup ${ds}
  mkdir -p ${V}
  [[ -d ${ASR} ]] || { echo "missing ${ASR}: run run_asr_experiment.sh (STAGE=asr, export, agents) first"; exit 1; }

  for mode in ${MODES}; do
    VG=${GOLD}_vad_${mode}; VA=${ASR}_vad_${mode}
    PROS=results/${ds}_vad_${mode}_prosody_egemaps.npz

    if has vad; then
      for pair in "${GOLD}:${VG}" "${ASR}:${VA}"; do        # 2nd call reuses the VAD cache (same times)
        src=${pair%%:*}; dst=${pair#*:}
        python vad_segment.py --dataset ${DSN} "${B[@]}" --data-path ${src} --out-data ${dst} --mode ${mode} \
          --tolerance ${TOL} --data-root "${DATA_ROOT}" --workers ${WORKERS} 2>&1 | tee logs/${ds}_vad_${mode}_$(basename ${dst}).log
      done
    fi

    if has prosody; then
      python extract_prosody_features.py --dataset ${DSN} "${B[@]}" --data-path ${VG} --out ${PROS} \
        --cache-name ${DSN}_vad_${mode}_tol${TOL} --data-root "${DATA_ROOT}" --workers ${WORKERS} \
        2>&1 | tee logs/${ds}_vad_${mode}_prosody.log
    fi

    if has agents; then
      for cond in gold asr; do
        data=$([[ ${cond} == gold ]] && echo ${VG} || echo ${VA})
        python experiment_timing_agent.py "${B[@]}" --data-path ${data} \
          --stage1-npz "$(npz_of ${R}/export_${cond}_m0)" --members "$(members_of ${R}/export_${cond})" \
          --prosody-npz ${PROS} "${AGENT[@]}" --output-dir ${V}/agents_${mode}_${cond} \
          2>&1 | tee logs/${ds}_vad_${mode}_agents_${cond}.log
      done
    fi

    # ---------------- optional: words also from VAD boundaries (refine mode, GPU) ----------------
    if has asr_vad && [[ ${mode} == refine ]]; then
      python asr_transcribe.py --dataset ${DSN} "${B[@]}" --data-path ${VG} --out-data ${GOLD}_vad_refine_asr \
        --replace-splits DEV TEST --model ${ASR_MODEL} --batch-size ${ASR_BS} --data-root "${DATA_ROOT}" \
        --cache-dir results/asr_cache/${DSN}_vad_refine_tol${TOL}/${ASR_MODEL//\//__} \
        2>&1 | tee logs/${ds}_vad_refine_asr.log
    fi
    if has export_vad && [[ ${mode} == refine ]]; then
      # CKPTS: the same space-separated best_model dirs as run_asr_experiment.sh (first = base model)
      CK=(${CKPTS:?set CKPTS (same checkpoints as run_asr_experiment.sh; first = base)})
      for k in "${!CK[@]}"; do
        python experiment_mrda_oracle_gap_diagnostics.py compare "${B[@]}" --data-path ${GOLD}_vad_refine_asr \
          --output-dir ${V}/export_vadasr_m${k} --stage1-checkpoint ${CK[$k]} --stage1-history-size ${HISTORY:-45} \
          --stage1-max-length ${MAXLEN:-512} --bootstrap-samples 0 2>&1 | tee logs/${ds}_vad_export_m${k}.log
      done
    fi
    if has agents_vad_asr && [[ ${mode} == refine ]]; then
      python experiment_timing_agent.py "${B[@]}" --data-path ${GOLD}_vad_refine_asr \
        --stage1-npz "$(npz_of ${V}/export_vadasr_m0)" --members "$(members_of ${V}/export_vadasr)" \
        --prosody-npz ${PROS} "${AGENT[@]}" --output-dir ${V}/agents_refine_vadasr \
        2>&1 | tee logs/${ds}_vad_refine_agents_vadasr.log
    fi
  done

  if has summary; then
    PAIRS=()
    for mode in ${MODES}; do
      PAIRS+=(--pair ${ds}_${mode}_manual_text=${R}/agents_gold,${V}/agents_${mode}_gold
              --pair ${ds}_${mode}_asr_text=${R}/agents_asr,${V}/agents_${mode}_asr
              --pair ${ds}_${mode}_automatic=${R}/agents_gold,${V}/agents_${mode}_asr)
    done
    [[ -d ${V}/agents_refine_vadasr ]] && PAIRS+=(--pair ${ds}_refine_fully_automatic=${R}/agents_gold,${V}/agents_refine_vadasr)
    python experiment_asr_summary.py "${PAIRS[@]}" --output ${V}/vad_summary.csv 2>&1 | tee ${V}/vad_summary.txt
    for mode in ${MODES}; do
      echo "== ${ds} ${mode}: VAD statistics =="; cat ${GOLD}_vad_${mode}_report/summary.json
    done | tee -a ${V}/vad_summary.txt
  fi
done
