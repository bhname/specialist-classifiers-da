#!/usr/bin/env bash
# Stage-1 robustness: rebuild the final system (Stage 1 + 3 mtplain seeds + late prosody agent) with
# RoBERTa-large h45 seed 44 / 46 as the Stage-1 base instead of the original (favourable) Stage 1.
#   STAGE=export  (GPU) DEV/TEST logits of each checkpoint, same serialization as the original
#                 Stage-1 cache (experiment_mrda_oracle_gap_diagnostics.py compare --stage1-checkpoint);
#                 max length and history size are read from the run's run_config.json when present
#   STAGE=agents  (CPU) final late-fusion run per base -> results/<ds>_final_agents_acc_s1seed<seed>
#   STAGE=summary (CPU) one table: original Stage 1 vs seed 44 vs seed 46 as base
#   STAGE=all     export + agents + summary (default)
# Checkpoint paths (SEED is replaced; override if your folders differ):
#   AMI_CKPT="results/ami_roberta_large_seed@SEED@/context45/best_model"
#   MRDA_CKPT="results/mrda_history_ablation/roberta-large/seed_@SEED@/context45/best_model"
#   DATASETS="mrda ami"  SEEDS="44 46"  GPU=<id> (optional)  MAXLEN=512 HISTORY=45 (force instead of reading run_config.json)
set -euo pipefail
STAGE="${STAGE:-all}"
DATASETS="${DATASETS:-mrda ami}"
SEEDS="${SEEDS:-44 46}"
[[ -n "${GPU:-}" ]] && export CUDA_VISIBLE_DEVICES="${GPU}"   # set GPU=<id> only on multi-GPU servers
AMI_CKPT="${AMI_CKPT:-results/ami_roberta_large_seed@SEED@/context45/best_model}"
MRDA_CKPT="${MRDA_CKPT:-results/mrda_history_ablation/roberta-large/seed_@SEED@/context45/best_model}"
P=predictions.npz
mkdir -p logs

setup () {
  if [[ $1 == ami ]]; then
    D=(--base-module experiment_ami_roberta_cascades --data-path data/meetings_all)
    C=results/ami_oracle_gap/candidates; PAT=${AMI_CKPT}
  else
    D=(--data-path data/meetings_ICSI)
    C=results/mrda_oracle_gap/candidates; PAT=${MRDA_CKPT}
  fi
  M=${C}/mtplain_h45/seed_42/${P},${C}/mtplain_h45/seed_44/${P},${C}/mtplain_h45/seed_46/${P}
}

cfg () {  # cfg <best_model dir> <key> <default>: read history_size / max_length from run_config.json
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

for ds in ${DATASETS}; do
  setup ${ds}
  for s in ${SEEDS}; do
    CK=${PAT//@SEED@/${s}}
    EXP=results/${ds}_s1seed${s}_export
    if [[ ${STAGE} == all || ${STAGE} == export ]]; then
      [[ -d ${CK} ]] || { echo "checkpoint not found: ${CK} (set ${ds^^}_CKPT)"; exit 1; }
      H=${HISTORY:-$(cfg ${CK} history_size 45)}; ML=${MAXLEN:-$(cfg ${CK} max_length 512)}
      echo "[${ds} seed ${s}] ${CK}  history=${H}  max_length=${ML}"
      python experiment_mrda_oracle_gap_diagnostics.py compare "${D[@]}" --output-dir ${EXP} \
        --stage1-checkpoint ${CK} --stage1-history-size ${H} --stage1-max-length ${ML} \
        --model plain42=${C}/mtplain_h45/seed_42/${P} --bootstrap-samples 200 2>&1 | tee logs/${ds}_s1seed${s}_export.log
    fi
    if [[ ${STAGE} == all || ${STAGE} == agents ]]; then
      S1=$(ls ${EXP}/stage1_inference/stage1_*.npz | head -n 1)
      python experiment_timing_agent.py "${D[@]}" --stage1-npz "${S1}" --members "${M}" \
        --prosody-npz results/${ds}_prosody_egemaps.npz --agent-seeds 42 43 44 --min-class-count 300 \
        --objective accuracy --no-wavlm --no-importance --output-dir results/${ds}_final_agents_acc_s1seed${s} \
        --bootstrap-samples 1000 --bootstrap-seed 1729 2>&1 | tee logs/${ds}_final_agents_s1seed${s}.log
    fi
  done
done

if [[ ${STAGE} == all || ${STAGE} == summary ]]; then
  python - ${DATASETS} <<'PY'
import sys, pandas as pd
from pathlib import Path
rows = []
for ds in sys.argv[1:]:
    for tag, d in [("Stage 1 (original)", f"results/{ds}_final_agents_acc_v2"),
                   ("large seed 44", f"results/{ds}_final_agents_acc_s1seed44"),
                   ("large seed 46", f"results/{ds}_final_agents_acc_s1seed46")]:
        d = Path(d)
        if not (d / "timing_agent_systems.csv").exists():
            continue
        s = pd.read_csv(d / "timing_agent_systems.csv").set_index(["split", "system"])
        c = pd.read_csv(d / "timing_agent_contrasts.csv")
        for split in ("LOMO_DEV", "TEST"):
            r = {"corpus": ds, "Stage-1 base": tag, "split": split}
            for sysname, lab in (("stage1", "S1"), ("ensemble", "+seeds"), ("ensemble+prosody_agent", "final")):
                if (split, sysname) in s.index:
                    r[f"{lab} acc"] = 100 * s.loc[(split, sysname), "accuracy"]
                    r[f"{lab} MF1"] = 100 * s.loc[(split, sysname), "macro_f1"]
            for kind, lab in (("prosody agent vs base", "agent vs seeds"), ("PRIMARY prosody vs timing", "prosody vs timing")):
                q = c[(c.split == split) & (c.base == "ensemble") & (c.contrast == kind)]
                if len(q):
                    q = q.iloc[0]
                    r[f"{lab} dAcc"] = f"{100*q.delta_accuracy:+.2f} [{100*q.delta_accuracy_ci_low:.2f}, {100*q.delta_accuracy_ci_high:.2f}]"
                    r[f"{lab} dMF1"] = f"{100*q.delta_macro_f1:+.2f}"
            rows.append(r)
df = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
df.to_csv("results/stage1_robustness_summary.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(df.round(2).to_string(index=False))
print("Saved results/stage1_robustness_summary.csv")
PY
fi
