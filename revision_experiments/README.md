# Revision experiments

Code, notebooks and results for every experiment added in the second revision of the manuscript. Each number the revised paper takes from these experiments can be regenerated from this folder.

## Contents

| Folder / file | Contents |
| --- | --- |
| `notebooks/01_reproduction_and_full_pipeline.ipynb` | Re-runs the DACTS code; reproduces the reported scores (16.90 BLEU / 45.76 chrF++); scores the complete S1–S4 pipeline (16.87 / 45.92) and the S4 gate's choices; S1 test-set accuracy (99.66%); token-level edit statistics (69.9% of tokens left unchanged); cultural-marker counts (731 tokens, 34 lost without the lock). Paper: Sections 3.1, 3.5, 3.8, 4.1, 4.4; Table 3. |
| `notebooks/02_cpu_transformer_baseline.ipynb` | Same-data, same-hardware Transformer trained from scratch on 2 CPU cores: 0.00 BLEU at 44 s, 1.48 at 10 min, 7.82 at the best checkpoint within 1 h. Loads saved results by default (`RUN_TRAINING = False`). Paper: Section 4.10, Table 8, Figure 10. |
| `notebooks/03_human_evaluation.ipynb` | Integrity checks and analysis of the three annotators' judgements: Table 7, bootstrap intervals, Wilcoxon tests, Krippendorff's α, per-annotator means, marker judgements. Paper: Section 4.8. |
| `notebooks/04_compute_bounds_and_figures.ipynb` | 6ND compute bounds for the published systems (Table 8) and regeneration of Figures 9 and 10. |
| `scripts/reproduce_and_full_pipeline.py` | Script version of notebook 01: `python reproduce_and_full_pipeline.py <repository root> <output dir>`. |
| `scripts/cpu_transformer_baseline.py` | The neural baseline: `python cpu_transformer_baseline.py <dir with split.pkl and outputs.pkl> 3600 44,600`. |
| `scripts/build_human_eval_kit.py` | Draws the stratified 200-item sample (seed 42) and writes the blinded sheets and key. |
| `scripts/analyze_human_eval.py`, `scripts/human_eval_diagnostics.py` | Human-evaluation analysis and integrity checks. |
| `scripts/make_fig7.py`, `scripts/make_fig10.py` | Figures 9 and 10 of the revised paper (file names follow the original figure files). |
| `results/` | `reproduction_results.json`, `per_sentence_outputs.tsv` (all 8,000 test sentences, every system), `cultural_marker_lexicon.csv`, `cpu_transformer/` (checkpoint results, training log), `human_eval_results.csv`, `human_eval_diagnostics.txt`, `figures/`. |
| `human_evaluation/` | Protocol, blank blinded sheets, the key (maps A/B to systems), and the three completed sheets (`completed_judgements/`, annotators anonymised as A1–A3). |

## How to rerun

From the repository root:

```bash
bash scripts/download_data.sh                    # needs 7z; installs ./data
pip install -r revision_experiments/requirements.txt
cd revision_experiments/notebooks
jupyter notebook                                  # run 01, then 02-04
```

Notebook 01 takes about a minute on two CPU cores and writes `results/work/` (system outputs and the decontaminated split, not committed), which notebooks 02 and 04 use. Retraining the neural baseline (notebook 02 with `RUN_TRAINING = True`) takes about 75 minutes of wall-clock time on two cores.

## Environment used

Two CPU cores, no GPU; Python 3, PyTorch 2 (CPU), SentencePiece, SacreBLEU 2, scikit-learn, pandas, SciPy. Training times reported for the neural baseline count only time spent in training steps.

## Notes

- The configuration reported as "DACTS" is S2 with LM reranking routed by dialect (`DACTS (proposed)` in `scripts/run_experiments.py`). The complete S1–S4 pipeline is scored separately (`DACTS full S1-S4 pipeline`).
- The fluency difference in Table 7 is exactly 1.115; the paper rounds it half-up to 1.12, while pandas displays 1.11.
- `Key_DO_NOT_SHARE.xlsx` was withheld from annotators during the study; it is included so the analysis can be reproduced.
