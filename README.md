# Do Specialist Classifiers Help Dialogue Act Recognition in Multi-Party Meetings?

Code for the paper *"Do Specialist Classifiers Help Dialogue Act Recognition in Multi-Party Meetings? An Empirical Study of Modular and Multimodal Fusion"* (Machine Learning and Knowledge Extraction, MDPI, 2026).

The study tests whether specialist classifiers add information beyond a seed ensemble of RoBERTa-large text models on MRDA (50 classes) and AMI (15 classes). Pre-task and long-context specialists do not; a lightweight timing–prosody classifier, fused only on short or lexically ambiguous utterances, does.

> **Terminology.** The code was written before the final terminology was fixed: *agent* in file names, arguments and logs (e.g. `experiment_timing_agent.py`, `--agent-seeds`) means *specialist classifier* in the paper. The *prosody agent* is the paper's timing–prosody classifier.

## Requirements

```bash
pip install -r requirements.txt
```

Results depend on the scikit-learn version (the paper uses **1.9.0**; with 1.8.0 individual contrasts change by up to about 0.3 points, Section 3.7). Text models were trained on a single GPU; the specialist classifiers, VAD, prosody extraction and all statistics run on the CPU.

## Data

The corpora are **not** included.

* **AMI Meeting Corpus** (manual annotations and individual headset audio): https://groups.inf.ed.ac.uk/ami/
* **ICSI Meeting Corpus / MRDA** (dialogue-act annotations and headset audio): https://groups.inf.ed.ac.uk/ami/icsi/

Both are distributed under CC BY 4.0. Headset audio is downloaded on demand by `download_headset_audio.py` into `DATA_ROOT` (default `./audio_data`):

```bash
export DATA_ROOT=/path/to/audio_cache
python download_headset_audio.py --datasets ami icsi
```

The data loaders expect the corpora converted to the per-meeting JSON format under `data/meetings_ICSI` (MRDA) and `data/meetings_all` (AMI); split definitions (meeting lists) are given in Table 1 of the paper.

## Pipeline and mapping to the paper

All `run_*.sh` scripts are run from the repository root and write to `results/` and `logs/`. Each script documents its stages and environment variables in its header.

| Paper | What | Scripts |
|---|---|---|
| Sec. 3.2, Table 3 | RoBERTa text models, history ablation, published-architecture re-runs, seed statistics | `experiment_mrda_roberta_cascades.py`, `experiment_ami_roberta_cascades.py`, `experiment_mrda_oracle_gap_diagnostics.py`, `aggregate_baseline_seeds.py`, `run_stage1_robustness.sh` |
| Sec. 4.2, Tables 4, A2–A5 (RQ1) | Pre-task specialists (frozen heads, equal-strength TM/CF classifiers, matched seed controls, auxiliary-loss weight sweep), long context, label hierarchy | `experiment_mrda_capability_agents.py`, `experiment_capability_finetune.py`, `experiment_context_hierarchy_agents.py`, `run_capability_agents.sh`, `run_matched_seed_controls.sh`, `aux_weight_sweep.py`, `run_aux_weight_sweep.sh` |
| Sec. 4.3, Table 5 | Error anatomy, oracle-gap attribution | `experiment_oracle_gap_attribution.py`, `experiment_final_gap_attribution.py` |
| Sec. 3.3, 4.4–4.5, Tables 6–12, A7–A8, A14–A16 (RQ2) | Timing, prosody (eGeMAPS) and WavLM features; text / timing / prosody classifiers; selective late fusion; LOMO-DEV weight selection; bootstrap and sign-flip tests; robustness to base model and thresholds; context classifiers | `extract_prosody_features.py`, `experiment_timing_agent.py`, `run_timing_agent.sh`, `run_prosody_agent.sh`, `run_final_agents.sh`, `run_context_agents.sh`, `run_robustness_checks.sh`, `robustness_summary.py` |
| Sec. 4.4, Table 9 | Early vs. late fusion | `experiment_early_fusion.py`, `run_early_fusion.sh`, `compare_fusion_systems.py` |
| Sec. 4.4–4.5, Tables 12, A18–A20 | Revision analyses: weight-selection criterion and grid, confidence gate, per-label repairs, Holm / Benjamini–Hochberg correction | `revision_analysis.py`, `run_revision_checks.sh` |
| Sec. 3.5, 4.6, Tables 13, A9–A10, Figure 3 (RQ3) | Whisper ASR transcripts (manual boundaries), difference-in-differences | `asr_transcribe.py`, `experiment_asr_summary.py`, `run_asr_experiment.sh` |
| Sec. 3.5, 4.6, Table 14 | Voice-activity boundaries (Silero VAD) on AMI | `vad_segment.py`, `run_vad_experiment.sh` |
| Sec. 4.7, Tables 15, A11–A12, A17, Figure 4 | Grouped permutation importance, ablation classifiers, speaker-normalized loudness | `run_group_importance.sh`, `experiment_timing_agent.py` |
| Sec. 4.8, Table A13 | Inference and training cost | `experiment_cost_latency.py`, `run_ablation_cost.sh` |
| Table 11 | Example utterance pairs | `find_example_pairs.py` |
| Tables/figures | Collection of the paper tables | `experiment_paper_tables.py`, `run_paper_tables.sh` |

### Typical order

1. Train or reproduce the text models and export their predictions (`experiment_*_roberta_cascades.py`, `experiment_mrda_oracle_gap_diagnostics.py`).
2. Download audio and extract features (`download_headset_audio.py`, `extract_prosody_features.py`).
3. Train and evaluate the specialist classifiers (`run_timing_agent.sh`, `run_prosody_agent.sh`, `run_final_agents.sh`).
4. Robustness, revision, ASR and VAD analyses (`run_robustness_checks.sh`, `run_revision_checks.sh`, `run_asr_experiment.sh`, `run_vad_experiment.sh`).

## Statistics

Contrasts are evaluated with a paired whole-meeting bootstrap (1000 samples, seed 1729) and an exact meeting-level sign-flip test; the confirmatory family is Holm-corrected, exploratory contrasts receive Benjamini–Hochberg *q*-values (Section 3.6 of the paper). Specialist classifiers use seeds 42, 43 and 44; text models seeds 42, 44 and 46.

## Citation

```bibtex
@article{Ensan2026SpecialistClassifiers,
  author  = {Ensan, Behnam and Chatterjee, Moinam and Al-Hamadi, Ayoub and Wendemuth, Andreas},
  title   = {Do Specialist Classifiers Help Dialogue Act Recognition in Multi-Party Meetings? An Empirical Study of Modular and Multimodal Fusion},
  journal = {Machine Learning and Knowledge Extraction},
  year    = {2026},
  note    = {in press}
}
```

## License

Code: MIT (see `LICENSE`). The AMI and ICSI corpora are subject to their own licenses (CC BY 4.0).
