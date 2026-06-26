"""Evaluation: accuracy, precision, recall, F1."""
from __future__ import annotations

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


@torch.no_grad()
def evaluate(model, loader, device="cpu") -> dict[str, float]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(y.tolist())
    if not y_true:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {"accuracy": float(acc), "precision": float(p), "recall": float(r), "f1": float(f1)}
