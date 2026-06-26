"""TextCNN classifier (Kim, 2014) in PyTorch."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embed_dim: int = 128,
        kernel_sizes: tuple[int, ...] = (3, 4, 5),
        num_filters: int = 100,
        dropout: float = 0.5,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.kernel_sizes = kernel_sizes
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len) long
        emb = self.embedding(x).permute(0, 2, 1)  # (batch, embed_dim, seq_len)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(emb))            # (batch, num_filters, L_out)
            p = F.max_pool1d(c, c.size(2))   # (batch, num_filters, 1)
            pooled.append(p.squeeze(2))      # (batch, num_filters)
        out = torch.cat(pooled, dim=1)
        out = self.dropout(out)
        return self.fc(out)
