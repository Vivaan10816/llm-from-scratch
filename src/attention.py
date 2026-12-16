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
