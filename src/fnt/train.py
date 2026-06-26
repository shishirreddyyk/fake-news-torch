"""Training loop."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .evaluate import evaluate


def train_model(
    model,
    train_loader,
    val_loader,
    *,
    epochs: int = 5,
    lr: float = 1e-3,
    device: str = "cpu",
    verbose: bool = True,
):
    """Train and return (best_model_state, history). Keeps the best val-accuracy weights."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    best_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
            n += x.size(0)

        train_loss = running / max(n, 1)
        val_metrics = evaluate(model, val_loader, device) if val_loader else {"accuracy": 0.0}
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}})

        if val_metrics["accuracy"] >= best_acc:
            best_acc = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())

        if verbose:
            print(f"epoch {epoch}: train_loss={train_loss:.4f} val_acc={val_metrics['accuracy']:.4f}")

    model.load_state_dict(best_state)
    return best_state, history
