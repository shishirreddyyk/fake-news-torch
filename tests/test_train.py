import torch

from fnt.data import build_vocab, load_csv, make_loaders
from fnt.evaluate import evaluate
from fnt.model import TextCNN
from fnt.train import train_model


def test_training_runs_and_learns():
    torch.manual_seed(0)
    texts, labels, label_map = load_csv("data/sample.csv")
    vocab = build_vocab(texts, min_freq=1)
    train, val, test = make_loaders(texts, labels, vocab, batch_size=16, max_len=32, seed=0)
    model = TextCNN(len(vocab), num_classes=len(label_map), embed_dim=32, num_filters=16)
    _, history = train_model(model, train, val, epochs=4, lr=1e-3, verbose=False)

    # loss should be finite and generally decrease from first to last epoch
    assert all(torch.isfinite(torch.tensor(h["train_loss"])) for h in history)
    assert history[-1]["train_loss"] <= history[0]["train_loss"]

    # on this easy synthetic set the model should clear a low bar
    metrics = evaluate(model, test)
    assert metrics["accuracy"] >= 0.6
