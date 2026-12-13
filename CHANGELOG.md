# Changelog

## [1.1.0] — 2026-12
Journal revision (round 2).

### Added
- `revision_experiments/`: notebooks (with saved outputs), scripts and results for every
  experiment added in the revision:
  - reproduction of the reported scores and scoring of the complete S1–S4 pipeline
    (16.87 BLEU / 45.92 chrF++; S4 selects S2 for 7,999 of 8,000 test sentences);
  - S1 dialect-identification accuracy on the test set (99.66%);
  - token-level edit statistics (69.9% of test tokens left unchanged, 30.1% rewritten);
  - cultural-marker counts (731 marker tokens; 34 lost without the lock);
  - a same-data, same-hardware Transformer baseline trained from scratch on 2 CPU cores
    (0.00 BLEU at 44 s, 7.82 BLEU at the best checkpoint within 1 h);
  - a three-annotator human evaluation of 200 sentences (materials, judgements, analysis);
  - 6ND compute bounds for the published neural systems and revised Figures 9 and 10.
- `DACTS full S1-S4 pipeline` row in `scripts/run_experiments.py` and
  `results/results_*.csv`. Previously the full pipeline's output was computed but not
  scored; the row reported as `DACTS (proposed)` is S2 with LM reranking and gold
  dialect routing, which is the configuration the paper reports as DACTS.

### Changed
- README and the `framework.py` docstring updated to match the revised paper: two-sided
  Holm-corrected significance, the measured decoding speed (0.12 s / about 64,000
  sentences per second), the training-data sizes of the published neural systems, and
  removal of the "three orders of magnitude" claim.


## [1.0.0] — 2026-09
Initial release accompanying the paper.

### Added
- DACTS framework: S1 dialect identification, S2 dialectality-gated lexical transfer,
  S3 fuzzy translation memory, S4 selective fusion gate.
- Cultural Marker Preservation constraint and the CMPR metric.
- Pruned interpolated trigram MSA language model.
- Full experimental pipeline with decontamination, multi-reference evaluation and
  fast paired-bootstrap significance testing.
- 21 unit tests; GitHub Actions CI across Python 3.9/3.11/3.12.
- Paper source (LaTeX + BibTeX, 60 references) and all 10 figures.

### Results
- 16.90 BLEU / 45.76 chrF++ macro-average (vs 11.43 / 38.17 source copy).
- 100% cultural-marker preservation; 44 s training on 2 CPU cores.
- Negative results documented for LM reranking (+0.02 BLEU) and translation
  memory (0.00 BLEU).
