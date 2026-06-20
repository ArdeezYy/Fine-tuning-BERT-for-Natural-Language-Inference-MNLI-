# Task 1 — BERT Fine-Tuning on MNLI: Final Report

## Executive Summary

Fine-tuned **bert-base-uncased** (109M parameters) on the **GLUE MNLI** dataset for Natural Language Inference (3-class: entailment, neutral, contradiction). Training used a 100,000-sample subset with fp16 mixed precision on NVIDIA RTX 4050 (6GB VRAM).

**Training time:** 30.3 minutes | **Device:** NVIDIA RTX 4050 Laptop (6GB VRAM)

## Overall Results

| Metric | Validation Matched (In-Domain) | Validation Mismatched (Out-of-Domain) |
|--------|-------------------------------|--------------------------------------|
| **Accuracy** | **0.8023** | **0.8116** |
| **F1 (weighted)** | **0.8028** | **0.8120** |
| **F1 (macro)** | **0.8018** | **0.8111** |

## Per-Class Performance — Validation Matched

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Entailment | 0.8489 | 0.8043 | 0.8260 | 3,479 |
| Neutral | 0.7499 | 0.7797 | 0.7645 | 3,123 |
| Contradiction | 0.8075 | 0.8223 | 0.8148 | 3,213 |

## Per-Class Performance — Validation Mismatched

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Entailment | 0.8482 | 0.8213 | 0.8345 | 3,463 |
| Neutral | 0.7581 | 0.7881 | 0.7728 | 3,129 |
| Contradiction | 0.8277 | 0.8241 | 0.8259 | 3,240 |

## Confusion Matrices

### Validation Matched (%)

| Actual \\ Predicted | Entailment | Neutral | Contradiction |
|---------------------|-----------|---------|---------------|
| **Entailment** | 80.4% | 13.0% | 6.6% |
| **Neutral** | 9.2% | 78.0% | 12.8% |
| **Contradiction** | 6.6% | 11.2% | 82.2% |

### Validation Mismatched (%)

| Actual \\ Predicted | Entailment | Neutral | Contradiction |
|---------------------|-----------|---------|---------------|
| **Entailment** | 82.1% | 11.8% | 6.1% |
| **Neutral** | 10.2% | 78.8% | 11.0% |
| **Contradiction** | 5.9% | 11.7% | 82.4% |

## Error Analysis

- **Total errors (matched):** 1940/9815 (19.8%)
- **Hardest class:** Neutral (F1=0.7645) — model struggles when hypothesis is neither clearly entailed nor contradicted
- **Most robust class:** Entailment (F1=0.8260) — model is best at recognizing when premise directly implies hypothesis
- **Generalization gap:** Mismatched (0.8116) > Matched (0.8023) — model generalizes well to unseen genres

## Hardware & Configuration

| Parameter | Value |
|-----------|-------|
| GPU | NVIDIA GeForce RTX 4050 Laptop (6GB VRAM) |
| Precision | fp16 (mixed) |
| Batch Size | 32 (train) / 64 (eval) |
| Learning Rate | 2e-5 |
| Optimizer | AdamW |
| Epochs | 3 |
| Training Samples | 100,000 (subset) |
