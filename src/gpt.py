import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import GPTConfig
from src.embeddings import GPTEmbedding
from src.normalization import LayerNorm
from src.transformer import TransformerBlock


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()

        self.config = config

        # Input validation
        if config.d_model % config.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        # Token and positional embeddings
        self.embedding = GPTEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )

        # Transformer stack
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    max_seq_len=config.max_seq_len,
                    expansion_factor=config.expansion_factor,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )

        # Final normalisation
        self.final_norm = LayerNorm(config.d_model)

        # Language modelling head
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Standard weight initialisation
        self.apply(self._init_weights)

        # Weight tying
        self.lm_head.weight = self.embedding.token_embedding.weight

        # GPT-2 residual projection initialisation
        self._init_residual_weights()

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def _init_residual_weights(self):

        std = self.config.init_std / math.sqrt(2 * self.config.num_layers)

        for block in self.blocks:
            # Attention output projection
            nn.init.normal_(block.attention.out_proj.weight, mean=0.0, std=std)

            # FFN output projection
            nn.init.normal_(block.feedforward.fc2.weight, mean=0.0, std=std)

    def forward(self, x, targets=None):

        # Input embeddings
        x = self.embedding(x)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final normalisation
        x = self.final_norm(x)

        # Vocabulary logits
        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
            )

        return logits, loss


if __name__ == "__main__":
    torch.manual_seed(42)

    config = GPTConfig()
    model = GPT(config)

    # Create a random token sequence
    tokens = torch.randint(0, config.vocab_size, (2, 9))

    # Shift input and targets
    x = tokens[:, :-1]
    targets = tokens[:, 1:]

    logits, loss = model(x, targets)

    print("Input shape:", x.shape)
    print("Target shape:", targets.shape)
    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())

    print("Trainable parameters:", sum(p.numel() for p in model.parameters()))

    print(
        "Weight tying:", model.lm_head.weight is model.embedding.token_embedding.weight
    )

    # Verify backpropagation
    loss.backward()

    print("Backward pass successful")

    # Verify inference without targets
    model.eval()

    with torch.no_grad():
        logits, loss = model(x)

    print("Inference loss:", loss)
