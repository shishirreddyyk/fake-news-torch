import torch

from fnt.model import TextCNN


def test_forward_output_shape():
    model = TextCNN(vocab_size=50, num_classes=2, embed_dim=16, num_filters=8)
    x = torch.randint(0, 50, (4, 20))  # batch=4, seq_len=20
    out = model(x)
    assert out.shape == (4, 2)


def test_handles_min_seq_len():
    # seq_len must be >= largest kernel size (5)
    model = TextCNN(vocab_size=20, num_classes=3, embed_dim=8, num_filters=4)
    x = torch.randint(0, 20, (2, 5))
    out = model(x)
    assert out.shape == (2, 3)
    assert torch.isfinite(out).all()
