from fnt.data import build_vocab, tokenize, NewsDataset, load_csv, make_loaders


def test_tokenize():
    assert tokenize("Hello, WORLD! it's 2026.") == ["hello", "world", "it's", "2026"]


def test_build_vocab_has_special_tokens():
    vocab = build_vocab(["the cat sat", "the cat ran"], min_freq=1)
    assert vocab.pad_idx == 0
    assert vocab.unk_idx == 1
    assert "cat" in vocab.token2idx


def test_encode_pads_and_truncates():
    vocab = build_vocab(["the cat sat on the mat"], min_freq=1)
    ids = vocab.encode("the cat", max_len=5)
    assert len(ids) == 5
    assert ids[-1] == vocab.pad_idx  # padded
    long = vocab.encode("the cat sat on the mat now", max_len=3)
    assert len(long) == 3  # truncated


def test_unknown_token_maps_to_unk():
    vocab = build_vocab(["known words only"], min_freq=1)
    ids = vocab.encode("zzz", max_len=2)
    assert ids[0] == vocab.unk_idx


def test_dataset_shapes():
    vocab = build_vocab(["a b c", "d e f"], min_freq=1)
    ds = NewsDataset(["a b c", "d e f"], [0, 1], vocab, max_len=4)
    x, y = ds[0]
    assert x.shape[0] == 4
    assert int(y) in (0, 1)


def test_load_and_split(tmp_path):
    texts, labels, label_map = load_csv("data/sample.csv")
    assert len(texts) == len(labels) > 0
    assert set(label_map.values()) == {0, 1}
    vocab = build_vocab(texts, min_freq=1)
    train, val, test = make_loaders(texts, labels, vocab, batch_size=8, max_len=32)
    xb, yb = next(iter(train))
    assert xb.shape[1] == 32
    assert xb.shape[0] == yb.shape[0]
