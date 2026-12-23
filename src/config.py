from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 1000
    max_seq_len: int = 128

    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 4

    expansion_factor: int = 4
    dropout: float = 0.1

    init_std: float = 0.02
