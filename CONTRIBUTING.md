# Contributing

## Setup
```bash
pip install -e ".[dev]"
bash scripts/download_data.sh
pytest -v
```

## Before opening a PR
- `pytest` passes.
- Any change touching the model must be accompanied by a re-run of
  `scripts/run_experiments.py`, with updated `results/*.csv` committed.
- If reported numbers change, update the paper (`paper/main.tex`) and the README
  tables in the same PR. Numbers in prose must match `results/`.

## Reporting negative results
This project deliberately reports components that did not help (LM reranking,
translation memory). If an addition does not improve results, that is publishable
information — document it rather than silently removing it.
