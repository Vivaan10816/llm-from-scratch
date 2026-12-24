import torch
import torch.nn as nn

from src.attention import MultiHeadCausalSelfAttention
from src.feedforward import FeedForward
from src.normalization import LayerNorm


class TransformerBlock(nn.Module):
    def __init__(
        self, d_model, num_heads, max_seq_len, expansion_factor=4, dropout=0.1
    ):
        super().__init__()

        self.norm1 = LayerNorm(d_model)

        self.attention = MultiHeadCausalSelfAttention(d_model, num_heads, max_seq_len)

        self.norm2 = LayerNorm(d_model)

        self.feedforward = FeedForward(d_model, expansion_factor)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):

        # Attention sublayer
        x = x + self.dropout1(self.attention(self.norm1(x)))

        # Feed-forward sublayer
        x = x + self.dropout2(self.feedforward(self.norm2(x)))

        return x