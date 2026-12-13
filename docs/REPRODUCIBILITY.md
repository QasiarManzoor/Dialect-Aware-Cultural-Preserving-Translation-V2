# Reproducibility Checklist

## Environment used for the reported results
| Item | Value |
|---|---|
| CPU cores | 2 |
| RAM | ~1 GB available |
| GPU | none |
| Python | 3.13 |
| Random seed | 42 (fixed) |
| Peak memory | 670 MB |
| Total training time | 44 s |

## Verification performed
1. **Unit tests** — 21 tests covering normalisation, dialect ID, the dialectality
   gate, cultural preservation, the LM, retrieval and end-to-end decoding.
   `pytest -v`
2. **Byte-identical reproduction** — `scripts/run_experiments.py` re-run from a clean
   checkout produced `results_avg.csv`, `results_per_dialect.csv` and
   `corpus_stats.json` byte-identical to the committed files.
3. **Deterministic significance** — `scripts/run_significance.py` re-run produced
   identical confidence intervals and deltas to 12 decimal places.
4. **Paper cross-check** — all 62 numeric claims in the manuscript were programmatically
   verified against `results/*.json` and `results/*.csv`; 0 mismatches.
5. **LaTeX build** — `pdflatex → bibtex → pdflatex ×2` yields a 22-page PDF with
   0 errors, 0 undefined citations, 0 undefined references.

## Revision experiments (v1.1.0)
- `revision_experiments/notebooks/01_reproduction_and_full_pipeline.ipynb` re-runs the
  code and reproduces the reported DACTS, deployment, no-LM and source-copy scores
  exactly; it also scores the complete S1–S4 pipeline.
- Re-running `scripts/run_experiments.py` after adding the `DACTS full S1-S4 pipeline`
  row leaves every previous row of `results_avg.csv` and `results_per_dialect.csv`
  unchanged.
- The CPU Transformer baseline, human-evaluation analysis and compute bounds are in
  notebooks 02–04 with saved outputs; see `revision_experiments/README.md`.

## Data integrity
- Source: <https://github.com/khered20/Dial2MSA-Verified> (WACL-4 2025).
- Train 23,087 pairs → **22,944 after decontamination** (143 removed).
- Dev 800; Test 8,000 (2,000/dialect; 3 refs for EGY/GLF, 2 for LEV/MGR).
- Decontamination removes any training pair whose *normalised* source string occurs
  in dev or test. Pre-fix contamination: 42 test sources (0.5%).

## Known nondeterminism
`scikit-learn`'s LogisticRegression with `n_jobs=-1` may vary in the last decimal
across BLAS builds. This affects dialect-ID confidences only, not the reported
BLEU/chrF++ figures, which depend on the gate's discrete decisions.

## Expected runtimes (2 CPU cores)
| Script | Time |
|---|---|
| `run_experiments.py` | ~12 min |
| `run_significance.py` | ~7 min |
| `measure_efficiency.py` | ~1 min |
| `make_figures.py` | ~7 min |
