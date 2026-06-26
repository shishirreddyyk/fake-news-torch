"""Command-line interface: train, evaluate, predict."""
from __future__ import annotations

import argparse
import json

import torch

from .data import build_vocab, load_csv, make_loaders, NewsDataset
from .evaluate import evaluate
from .model import TextCNN
from .train import train_model


def _cmd_train(args):
    texts, labels, label_map = load_csv(args.data, args.text_col, args.label_col)
    vocab = build_vocab(texts, min_freq=args.min_freq)
    train_loader, val_loader, test_loader = make_loaders(
        texts, labels, vocab, batch_size=args.batch_size, max_len=args.max_len, seed=args.seed
    )
    model = TextCNN(len(vocab), num_classes=len(label_map), embed_dim=args.embed_dim, pad_idx=vocab.pad_idx)
    _, history = train_model(model, train_loader, val_loader, epochs=args.epochs, lr=args.lr, device=args.device)
    test_metrics = evaluate(model, test_loader, args.device)
    print("TEST:", json.dumps(test_metrics, indent=2))
    torch.save({"state_dict": model.state_dict(), "vocab": vocab.token2idx,
                "label_map": label_map, "max_len": args.max_len, "embed_dim": args.embed_dim}, args.out)
    print(f"saved checkpoint -> {args.out}")


def _cmd_evaluate(args):
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    from .data import Vocab
    vocab = Vocab(ckpt["vocab"])
    texts, labels, _ = load_csv(args.data, args.text_col, args.label_col)
    ds = NewsDataset(texts, labels, vocab, ckpt["max_len"])
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size)
    model = TextCNN(len(vocab), num_classes=len(ckpt["label_map"]), embed_dim=ckpt["embed_dim"], pad_idx=vocab.pad_idx)
    model.load_state_dict(ckpt["state_dict"])
    print(json.dumps(evaluate(model, loader, args.device), indent=2))


def _cmd_predict(args):
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    from .data import Vocab
    vocab = Vocab(ckpt["vocab"])
    inv = {v: k for k, v in ckpt["label_map"].items()}
    model = TextCNN(len(vocab), num_classes=len(ckpt["label_map"]), embed_dim=ckpt["embed_dim"], pad_idx=vocab.pad_idx)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    x = torch.tensor([vocab.encode(args.text, ckpt["max_len"])], dtype=torch.long)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    idx = int(probs.argmax())
    print(json.dumps({"label": inv[idx], "confidence": float(probs[idx])}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fnt", description="PyTorch fake-news text classifier")
    p.add_argument("--device", default="cpu")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--text-col", default="text")
    t.add_argument("--label-col", default="label")
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--max-len", type=int, default=200)
    t.add_argument("--embed-dim", type=int, default=128)
    t.add_argument("--min-freq", type=int, default=2)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--out", default="model.pt")
    t.set_defaults(func=_cmd_train)

    e = sub.add_parser("evaluate")
    e.add_argument("--data", required=True)
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--text-col", default="text")
    e.add_argument("--label-col", default="label")
    e.add_argument("--batch-size", type=int, default=32)
    e.set_defaults(func=_cmd_evaluate)

    pr = sub.add_parser("predict")
    pr.add_argument("--checkpoint", required=True)
    pr.add_argument("--text", required=True)
    pr.set_defaults(func=_cmd_predict)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
