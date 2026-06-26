# fake-news-torch

A small, honest PyTorch text classifier for fake-news detection. A TextCNN
(Kim, 2014) over learned word embeddings, with a clean train/val/test split,
macro precision/recall/F1, a CLI, unit tests, and CI. Built as a PyTorch
companion to an earlier scikit-learn fake-news classifier.

## Why this exists

The scikit-learn version proved the feature engineering (TF-IDF, Word2Vec,
GloVe). This one moves the same problem into PyTorch: a learned embedding
layer, parallel 1D convolutions at kernel sizes 3/4/5, max-over-time pooling,
dropout, and a linear head.

## Install

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Data format

A CSV with a text column and a label column (string or int labels both work):

```csv
text,label
"Senate passes infrastructure bill after months of negotiation",real
"Scientists confirm coffee makes you immortal overnight",fake
```

A tiny synthetic `data/sample.csv` is included so the tests and a quick demo
run with no download. Point `--data` at your real dataset for actual numbers.

## Usage

```bash
# train (prints per-epoch val accuracy and a final TEST block, saves model.pt)
fnt train --data data/sample.csv --epochs 6

# evaluate a saved checkpoint on a held-out CSV
fnt evaluate --data data/sample.csv --checkpoint model.pt

# single prediction
fnt predict --checkpoint model.pt --text "some headline here"
```

## Test

```bash
pytest -q
```

## Notes

`data/sample.csv` is synthetic and trivially separable, so it will report
near-perfect accuracy. That is a smoke signal that the pipeline runs, not a
real result. Train on a genuine dataset (e.g. a Kaggle fake/real news corpus)
for a number worth reporting.
