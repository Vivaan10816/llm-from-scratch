# Experiment 002 — Byte-Level BPE Tokenizer Analysis

## Objective

Investigate the effects of vocabulary size and regex-based pre-tokenisation on compression efficiency, generalisation, multilingual tokenisation and computational performance.

## Experimental Setup

- Tokenizers: Basic BPE and Regex BPE
- Requested vocabulary sizes: 256, 300, 512, 768, 1024
- Training corpus: English, Hindi and Japanese
- Evaluation corpus: English, Hindi, Japanese, code-mixed and combined multilingual text
- Training configurations: 10
- Evaluation configurations: 60
- Hardware: CPU
- Encoding timing repetitions: 5
- Timing statistic: Median

## Results

| Metric | Basic BPE | Regex BPE |
|---|---:|---:|
| Actual vocabulary size | 1024 | 999 |
| Training compression ratio | 7.7341 | 5.5983 |
| Held-out compression ratio | 2.7938 | 2.9149 |
| Generalisation gap | 4.9403 | 2.6834 |
| Held-out token reduction | 64.21% | 65.69% |
| Training time (ms) | 114.85 | 154.14 |
| Training encoding latency (ms) | 149.16 | 4.90 |
| Held-out encoding latency (ms) | 46.37 | 2.54 |

Results correspond to the largest requested vocabulary size of 1024.

## Key Findings

1. Basic BPE achieves greater training corpus compression but exhibits diminishing returns on unseen text.
2. Regex BPE reduces the observed compression generalisation gap by approximately 45.7%.
3. Regex BPE achieves approximately 30.4x faster training corpus encoding and 18.3x faster held-out encoding.
4. Unrestricted BPE learns excessively long, corpus-specific tokens at larger vocabulary sizes.
5. Regex BPE achieves better characters-per-token efficiency in four of the five held-out evaluation categories.
6. Hindi tokenisation remains a notable exception, potentially because of Unicode combining-mark boundaries.
7. Vocabulary utilisation decreases at larger vocabulary sizes for both tokenizers.

## Visualisations

### Compression Ratio

![Compression Ratio](results/plots/01_compression_ratio.png)

### Token Reduction

![Token Reduction](results/plots/02_token_reduction.png)

### Multilingual Efficiency

![Multilingual Efficiency](results/plots/03_multilingual_efficiency.png)

### Generalisation Gap

![Generalisation Gap](results/plots/04_generalisation_gap.png)

### Training Time

![Training Time](results/plots/05_training_time.png)

### Encoding Throughput

![Encoding Throughput](results/plots/06_encoding_throughput.png)

### Learned Token Lengths

![Token Lengths](results/plots/07_token_lengths.png)

### Encoding Latency

![Encoding Latency](results/plots/08_encoding_latency.png)

### Vocabulary Utilisation

![Vocabulary Utilisation](results/plots/09_vocabulary_utilisation.png)

## Limitations

- Small, manually constructed multilingual corpus.
- Unequal linguistic representation.
- Differences in training and evaluation corpus composition.
- Naive Python implementations rather than production-optimised tokenizers.
- Only one training timing measurement per configuration.
- Unequal actual vocabulary sizes at the largest requested configuration.
- Characters per token measures Unicode code points rather than grapheme clusters.

The findings demonstrate the behaviour of the implemented algorithms under controlled conditions and should not be interpreted as universal tokenizer performance claims.

## Future Research Directions

- Script-aware regex pre-tokenisation.
- Minimum-frequency-constrained BPE training.
- Tokenization on larger and balanced multilingual corpora.
- Efficient BPE implementations and parallel processing.
- Downstream effects of tokenizer selection on language model performance.

## Reproduction

Run from the project root:

```bash
PYTHONPATH=. uv run python experiments/002_tokenizer_analysis/experiment.py
```

Generate visualisations:

```bash
uv run python experiments/002_tokenizer_analysis/plot_results.py
```

## Conclusion

Regex pre-tokenisation provides a favourable trade-off between held-out compression, token length control and encoding efficiency in the implemented tokenizer.

Regex BPE is selected as the baseline tokenizer for subsequent language model training.
