import math

import torch
import torch.nn.functional as F
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, d_head, max_seq_len):
        super().__init__()

        self.d_model = d_model
        self.d_head = d_head
        self.max_seq_len = max_seq_len

        self.q_proj = nn.Linear(d_model, d_head)
        self.k_proj = nn.Linear(d_model, d_head)
        self.v_proj = nn.Linear(d_model, d_head)

        self.out_proj = nn.Linear(d_head, d_model)

        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))

        self.register_buffer("causal_mask", mask)

    def forward(self, x):

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.d_head)

        B, T, C = x.shape
        mask = self.causal_mask[:T, :T]
        scores = scores.masked_fill(~mask, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)

        z = attention_weights @ V

        output = self.out_proj(z)

        return output


class MultiHeadCausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.d_head = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)

        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))

        self.register_buffer("causal_mask", mask)

    def forward(self, x):

        B, T, C = x.shape

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # Split into multiple heads
        Q = Q.view(B, T, self.num_heads, self.d_head)
        K = K.view(B, T, self.num_heads, self.d_head)
        V = V.view(B, T, self.num_heads, self.d_head)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.d_head)

        mask = self.causal_mask[:T, :T]

        scores = scores.masked_fill(~mask, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)

        z = attention_weights @ V

        z = z.transpose(1, 2)
        z = z.contiguous().view(B, T, self.d_model)

        output = self.out_proj(z)

        return output


if __name__ == "__main__":
    model = MultiHeadCausalSelfAttention(d_model=64, num_heads=4, max_seq_len=128)

    x = torch.randn(2, 8, 64)

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print("Trainable parameters:", sum(p.numel() for p in model.parameters()))
