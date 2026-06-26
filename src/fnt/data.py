"""Data utilities: tokenization, vocabulary, dataset, and loaders."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PAD = "<pad>"
UNK = "<unk>"

_token_re = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    """Lowercase regex word tokenizer. Simple on purpose and dependency-free."""
    return _token_re.findall(str(text).lower())


@dataclass
class Vocab:
    token2idx: dict[str, int]

    @property
    def pad_idx(self) -> int:
        return self.token2idx[PAD]

    @property
    def unk_idx(self) -> int:
        return self.token2idx[UNK]

    def __len__(self) -> int:
        return len(self.token2idx)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.token2idx.get(t, self.unk_idx) for t in tokenize(text)]
        ids = ids[:max_len]
        if len(ids) < max_len:
            ids += [self.pad_idx] * (max_len - len(ids))
        return ids


def build_vocab(texts: Iterable[str], min_freq: int = 2, max_size: int = 50_000) -> Vocab:
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(tokenize(t))
    token2idx = {PAD: 0, UNK: 1}
    for token, freq in counter.most_common():
        if freq < min_freq or len(token2idx) >= max_size:
            continue
        token2idx[token] = len(token2idx)
    return Vocab(token2idx)


class NewsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: Vocab, max_len: int = 200):
        if len(texts) != len(labels):
            raise ValueError("texts and labels must be the same length")
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        x = torch.tensor(self.vocab.encode(self.texts[idx], self.max_len), dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def load_csv(path: str, text_col: str = "text", label_col: str = "label"):
    """Load a CSV with one text column and one integer/string label column."""
    df = pd.read_csv(path)
    if text_col not in df.columns or label_col not in df.columns:
        raise KeyError(f"CSV must have columns '{text_col}' and '{label_col}'; got {list(df.columns)}")
    df = df.dropna(subset=[text_col, label_col])
    texts = df[text_col].astype(str).tolist()
    raw = df[label_col].tolist()
    # Map labels to 0..N-1 ints, supporting string labels like "fake"/"real".
    classes = sorted({str(v) for v in raw})
    label_map = {c: i for i, c in enumerate(classes)}
    labels = [label_map[str(v)] for v in raw]
    return texts, labels, label_map


def make_loaders(texts, labels, vocab, *, batch_size=32, max_len=200,
                 val_frac=0.1, test_frac=0.1, seed=42):
    """Deterministic train/val/test split into DataLoaders."""
    from sklearn.model_selection import train_test_split

    x_tmp, x_test, y_tmp, y_test = train_test_split(
        texts, labels, test_size=test_frac, random_state=seed, stratify=labels
    )
    val_ratio = val_frac / (1.0 - test_frac)
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_tmp, y_tmp, test_size=val_ratio, random_state=seed, stratify=y_tmp
    )
    ds = lambda xs, ys: NewsDataset(xs, ys, vocab, max_len)  # noqa: E731
    train = DataLoader(ds(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    val = DataLoader(ds(x_val, y_val), batch_size=batch_size)
    test = DataLoader(ds(x_test, y_test), batch_size=batch_size)
    return train, val, test
