import torch
import torch.nn as nn


class GPTEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_seq_len, dropout=0.1):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(vocab_size, d_model)

        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T = x.shape

        if T > self.max_seq_len:
            raise ValueError(
                f"Sequence length {T} exceeds maximum length {self.max_seq_len}"
            )

        positions = torch.arange(T, device=x.device)

        token_emb = self.token_embedding(x)

        position_emb = self.position_embedding(positions)

        embeddings = token_emb + position_emb

        return self.dropout(embeddings)
