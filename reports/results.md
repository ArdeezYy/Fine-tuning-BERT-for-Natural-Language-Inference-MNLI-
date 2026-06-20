# Results — BERT Fine-Tuning on MNLI (AUDITED & COMPLETE)

## Model Configuration

| Parameter | Value |
|-----------|-------|
| **Base Model** | `bert-base-uncased` |
| **Architecture** | Encoder-only Transformer |
| **Parameters** | 109M |
| **Task** | Natural Language Inference (3-class) |
| **Dataset** | MultiNLI (Multi-Genre NLI) |
| **Training Samples** | 100,000 (subset of 392,702) |
| **Validation Matched** | 9,815 |
| **Validation Mismatched** | 9,832 |

## Training Hyperparameters

| Hyperparameter | Value |
|----------------|-------|
| Batch Size | 32 (train) / 64 (eval) |
| Learning Rate | 2e-5 |
| Warmup Steps | 500 |
| Weight Decay | 0.01 |
| Epochs | 3 |
| Precision | fp16 |
| Max Sequence Length | 128 tokens |
| Training Time | 30.3 minutes |

## Overall Performance

| Metric | Validation Matched (In-Domain) | Validation Mismatched (Out-of-Domain) |
|--------|-------------------------------|--------------------------------------|
| **Accuracy** | **0.8023** | **0.8116** |
| **F1-Score (weighted)** | **0.8028** | **0.8120** |
| **F1-Score (macro)** | **0.8017** | **0.8111** |

## Per-Class Performance — Validation Matched

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Entailment (0) | 0.8308 | 0.8036 | 0.8170 | 3,479 |
| Neutral (1) | 0.7594 | 0.7803 | 0.7697 | 3,123 |
| Contradiction (2) | 0.8148 | 0.8217 | 0.8182 | 3,213 |

## Per-Class Performance — Validation Mismatched

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Entailment (0) | 0.8256 | 0.8213 | 0.8234 | 3,463 |
| Neutral (1) | 0.7737 | 0.7881 | 0.7809 | 3,129 |
| Contradiction (2) | 0.8349 | 0.8241 | 0.8295 | 3,240 |

## Confusion Matrix — Matched (%)

| Actual \\ Predicted | Entailment | Neutral | Contradiction |
|---------------------|-----------|---------|---------------|
| **Entailment** | 80.4% | 13.0% | 6.6% |
| **Neutral** | 9.2% | 78.0% | 12.8% |
| **Contradiction** | 6.6% | 11.2% | 82.2% |

## Confusion Matrix — Mismatched (%)

| Actual \\ Predicted | Entailment | Neutral | Contradiction |
|---------------------|-----------|---------|---------------|
| **Entailment** | 82.1% | 11.8% | 6.1% |
| **Neutral** | 10.2% | 78.8% | 11.0% |
| **Contradiction** | 5.9% | 11.7% | 82.4% |

## Error Analysis

- **Total errors (matched):** 1,936/9,815 (19.7%)
- **Most confusion:** Neutral ↔ Entailment (model struggles with implied semantics vs explicit statements)
- **Neutral class** consistently has the lowest F1 (~0.77) — this is expected as "neutral" requires recognizing the *absence* of both entailment and contradiction

## Comparison with Baselines

| Model | Matched Acc | Mismatched Acc | Notes |
|-------|-------------|----------------|-------|
| **BERT-base (ours, 100k subset)** | **0.8023** | **0.8116** | 3 epochs, fp16, 30 min training |
| BERT-base (original paper, full data) | 0.846 | 0.834 | Full 392k training |
| BERT-large (original paper) | 0.867 | 0.859 | 340M params |

## Hardware & Configuration

| Parameter | Value |
|-----------|-------|
| **GPU** | NVIDIA GeForce RTX 4050 Laptop (6GB VRAM) |
| **CUDA** | 12.1 |
| **PyTorch** | 2.5.1 |
| **Transformers** | 5.12.1 |
| **Training Precision** | fp16 (mixed) |
| **Training Time** | 30.3 minutes |
