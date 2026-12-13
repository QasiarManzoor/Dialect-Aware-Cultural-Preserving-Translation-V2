# DACTS — Dialect-Aware Cultural-preserving Translation via Selective fusion

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)

A **CPU-only, interpretable framework** for normalising Dialectal Arabic (DA) into
Modern Standard Arabic (MSA), evaluated on the public
[Dial2MSA-Verified](https://github.com/khered20/Dial2MSA-Verified) corpus.

**Central finding: DA→MSA normalisation of social-media text is largely a sparse
edit problem.** DACTS rewrites only 30% of dialectal tokens and leaves 70% unchanged,
and a token-level *dialectality gate* that decides **which** words to rewrite carries
almost the entire gain: +1.42 BLEU, against +0.02 for LM reranking and 0.00 for the
translation memory.

DACTS trains in **44 seconds on 2 CPU cores** (670 MB peak), decodes the 8,000-sentence
test set in **0.12 s** (about 64,000 sentences/s), raises BLEU from 11.43 to 16.90
(+47.9% relative) over the no-normalisation baseline, and preserves every occurrence
of a 32-entry cultural-marker lexicon.

> **Scope note.** DACTS does **not** match pretrained neural systems fine-tuned on GPUs
> (AraT5 = 41.12 BLEU, MTL-AraT5 = 43.77 BLEU, as published), which were trained on at
> least **6.4 times more parallel data**. On the *same* data and the *same* two CPU
> cores, a Transformer trained from scratch reaches 0.00 BLEU in DACTS's 44-second
> budget and 7.82 BLEU after one hour. DACTS is offered as a reproducible, interpretable
> non-neural reference point and a diagnostic instrument. See
> [Positioning](#positioning-against-neural-systems).

This repository contains the framework, the original experiments, and all experiments
added in the journal revision ([`revision_experiments/`](revision_experiments/)).

---

## Results

Macro-average over 4 dialects, 8,000 multi-reference test sentences:

| System | BLEU | chrF++ | CMPR |
|---|---:|---:|---:|
| Fuzzy TM retrieval only | 2.70 | 19.14 | 34.76% |
| Source copy (no normalisation) | 11.43 | 38.17 | 100% |
| Lexical transfer (ungated) | 15.48 | 44.76 | 100% |
| DACTS full S1–S4 pipeline (selection gate, no LM) | 16.87 | 45.92 | 100% |
| DACTS, predicted dialect routing (deployment) | 16.90 | 45.75 | 100% |
| **DACTS, gold dialect routing (reported)** | **16.90** | **45.76** | **100%** |

"DACTS" in the paper denotes S2 dialectality-gated transfer with LM reranking, routed
by dialect. The complete S1–S4 pipeline selects the S2 output for 7,999 of 8,000 test
sentences and the translation-memory output once, so the behaviour of the system is
determined by S1 and S2.

Per-dialect BLEU:

| System | EGY | GLF | LEV | MGR |
|---|---:|---:|---:|---:|
| Source copy | 14.50 | 12.67 | 5.68 | 12.87 |
| **DACTS** | **17.90** | **19.82** | **11.96** | **17.94** |
| *relative gain* | *+23.4%* | *+56.4%* | *+110.6%* | *+39.4%* |

85.2% of sentences improve and 13.4% degrade. Significance uses two-sided paired
bootstrap tests (1,000 resamples) with Holm correction over 16 comparisons: the gains
over source copy and retrieval are significant for all four dialects, and the gain over
ungated transfer for Egyptian, Gulf and Maghrebi (Levantine: +0.54 BLEU, adjusted
*p* = 0.108). Dialect identification reaches 99.66% accuracy on the test set.

### Human evaluation

Three annotators rated 200 stratified test sentences (blinded, DACTS vs the
unnormalised source) on 1–5 scales:

| | Adequacy | Fluency as MSA |
|---|---:|---:|
| DACTS | 4.10 | 3.68 |
| Source copy | 4.99 | 2.57 |

DACTS is rated clearly more fluent as MSA in every dialect (+1.12, *p* < 10⁻³⁰) at a
cost in meaning (−0.89). Lexicon markers were judged preserved in 95.1% of DACTS
outputs (CMPR: 100%); culture-bound variants outside the lexicon in 67.2%. Agreement:
Krippendorff's α = 0.80 (adequacy), 0.87 (markers), 0.19 (fluency).

### Ablation: where the signal is

| Ablation | ΔBLEU |
|---|---:|
| − dialectality gate | **−1.42** |
| − LM reranking | −0.02 |
| − translation memory | 0.00 |
| − cultural constraint | 0.00 (but CMPR 100% → 95.07%: 34 of 731 marker tokens lost) |

The LM reranker and translation memory are reported as **negative results**: at this
corpus scale they do not earn their complexity. Standard MT metrics are blind to losing
5% of religious and honorific markers, which is why CMPR is reported separately.

---

## Installation

```bash
git clone https://github.com/QasiarManzoor/Dialect-Aware-Cultural-Preserving-Translation-V2.git
cd Dialect-Aware-Cultural-Preserving-Translation-V2
pip install -e ".[dev]"
```

## Getting the data

The dataset is **not redistributed here**; it belongs to its authors and is released
for research use.

```bash
sudo apt-get install -y p7zip-full   # needed to extract test.7z
bash scripts/download_data.sh        # installs into ./data
```

Or set a custom location: `export DACTS_DATA=/path/to/Dial2MSA-Verified`

## Reproducing the paper

```bash
python scripts/run_experiments.py      # Tables 3-4, routing, qualitative examples
python scripts/run_significance.py     # Table 5 (bootstrap, 1,000 resamples)
python scripts/measure_efficiency.py   # training time, memory, decoding speed
python scripts/make_figures.py         # Figures 1-8
```

The revision experiments (reproduction of the full pipeline, CPU Transformer baseline,
human evaluation, compute bounds, Figures 9-10) are in
[`revision_experiments/`](revision_experiments/), as notebooks with saved outputs and
as scripts.

## Library usage

```python
from dacts import DACTS, DIALECTS
from dacts.data import load_decontaminated
from sacrebleu.metrics import CHRF

train, dev, test, info = load_decontaminated()
print(info)   # {'removed': 143, 'remaining': 22944}

model = DACTS().fit(train, DIALECTS)
chrf = CHRF(word_order=2)
model.fit_gate(dev, lambda h, r: chrf.sentence_score(h, [r]).score)

out, choice, dialect = model.translate(["عايز اروح البيت"])
print(out[0])
```

Use individual components:

```python
from dacts import LexicalTransferTable, DialectIdentifier, NgramLM

lex = LexicalTransferTable(dia_thr=0.65, min_prob=0.25).fit(train)
lex.dialectality["عايز"]            # token dialectality score δ(w)
lex.translate("عايز اكل", "egy")    # -> (output, substitution_rate)
```

---

## How it works

```
DA tweet → orthographic normalisation
             ├─ S1  Dialect Identification      (char n-gram TF-IDF + LogReg; 99.66% test accuracy)
             ├─ S2  Dialectality-Gated Transfer (IBM-1 EM + δ(w) gate, LM-reranked)
             └─ S3  Fuzzy Translation Memory    (char n-gram TF-IDF cosine kNN)
                        ↓
                   S4  Selective Fusion Gate → MSA output
             [Cultural Marker Preservation enforced across S2–S4]
```

The **dialectality score** for a word type *w* is

```
δ(w) = 1 − c_MSA(w) / (c_MSA(w) + c_DA(w)) = 1 / (1 + exp(−ℓ(w))),   ℓ(w) = log(c_DA(w) / c_MSA(w))
```

so the gate δ(w) ≥ τ is exactly a thresholded raw log-odds ratio, ℓ(w) ≥ log(τ/(1−τ))
(Monroe et al., 2008). A token is rewritten only if it is not a cultural marker,
`δ(w) ≥ 0.65` (i.e. at least 1.86× more frequent on the dialectal side), the transfer
probability is ≥ 0.25, and the replacement is an attested MSA type.

The 32-entry cultural-marker lexicon (`CULTURAL_MARKERS` in `src/dacts/framework.py`)
covers divine names and religious formulae, religious occasions and practices, the
Prophet and sacred places, religious-moral and blessing terms, and honorifics and civic
terms. A transliterated and glossed version is in
[`revision_experiments/results/cultural_marker_lexicon.csv`](revision_experiments/results/cultural_marker_lexicon.csv).

## Repository layout

```
src/dacts/              framework.py (S1–S4), lm.py (trigram LM), data.py (loading/normalisation)
scripts/                run_experiments, run_significance, measure_efficiency, make_figures, download_data
tests/                  unit tests (run without the dataset)
results/                committed result JSON/CSV
revision_experiments/   notebooks, scripts, results and human-evaluation materials for the journal revision
docs/                   reproducibility checklist
```

## Positioning against neural systems

| System | BLEU | chrF++ | Training pairs | Hardware | Training cost |
|---|---:|---:|---:|---|---|
| **DACTS (this work)** | **16.90** | **45.76** | 22,944 | 2 CPU cores | **44 s** (measured) |
| CPU Transformer, from scratch (this work) | 7.82 | 33.41 | 22,944 | 2 CPU cores | best of 1 h (measured) |
| mT5 | 36.60 | 59.30 | 146,787 | 2 × V100 | ≤ 2.7×10¹⁸ FLOPs |
| AraBART | 39.32 | 61.00 | 146,787 | 2 × V100 | ≤ 6.3×10¹⁷ FLOPs |
| AraT5 | 41.12 | 62.05 | 146,787 | 2 × V100 | ≤ 1.0×10¹⁸ FLOPs |
| MTL-AraT5 | 43.77 | 63.96 | 178,725 | 2 × V100 | ≤ 1.3×10¹⁸ FLOPs |

Neural figures are quoted from Khered et al. (2025a, 2025b), not reproduced here. Their
training sets combine Dial2MSA-Verified with PADIC, MADAR, Arabic STS and Emi-NADI
(plus LahjaTube for MTL-AraT5); no published result uses Dial2MSA-Verified alone. The
compute column is an upper bound from C ≈ 6ND with the reported settings (≤ 20 epochs,
256 tokens per pair); runtimes are not reported, so no GPU-hours are given.

DACTS is word-level and monotone: it cannot segment clitics or reorder constituents,
which is why it trails pretrained seq2seq models. The chrF++ ratio to AraT5 (74%)
exceeding the BLEU ratio (41%) indicates outputs are largely correct at the
character/morpheme level and lose ground on higher-order fluency.

## Methodological notes

- **Decontamination.** 143 training pairs whose normalised source also appears in
  dev/test are removed before training (23,087 → 22,944). Uncorrected leakage was 42
  test sources (0.5%) and inflates retrieval components in particular.
- **Multi-reference evaluation** via SacreBLEU using all 2–3 references per sentence;
  macro-averages are unweighted means of per-dialect corpus scores.
- **Fast bootstrap** over cached per-sentence BLEU sufficient statistics; verified to
  produce corpus scores identical to full recomputation.
- **Negative results retained** rather than dropped, since they delimit when retrieval
  augmentation and shallow LM reranking are worth their cost.

## Limitations

Word-level and monotone (no clitic segmentation or reordering); the 32-entry
hand-curated lexicon covers mainly Islamic religious vocabulary and misses variant
forms, which CMPR cannot detect; DACTS loses some meaning relative to the source
(human adequacy 4.10 of 5); four coarse regional groups on social-media text only;
published neural baselines quoted rather than reproduced (no GPU); the human evaluation
is small (200 sentences, 3 annotators) and its fluency agreement is low.

## Citation

```bibtex
@article{dacts2026,
  title  = {Dialect-Aware Cultural-Preserving Translation via Selective Fusion:
            A Compute-Efficient Framework for Dialectal Arabic to Modern Standard
            Arabic Normalisation},
  year   = {2026}
}
```

Please also cite the dataset:

```bibtex
@inproceedings{khered-etal-2025-dial2msa,
  title     = {Dial2MSA-Verified: A Multi-Dialect Arabic Social Media Dataset for
               Neural Machine Translation to Modern Standard Arabic},
  author    = {Khered, Abdullah and Benkhedda, Youcef and Batista-Navarro, Riza},
  booktitle = {Proceedings of the 4th Workshop on Arabic Corpus Linguistics (WACL-4)},
  pages     = {50--62},
  year      = {2025}
}
```

## License

Code: [MIT](LICENSE). The Dial2MSA-Verified dataset is governed by its authors' terms.
