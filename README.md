# Fine-Tuning BERT for MNLI (Natural Language Inference)

## 📋 Description

This repository contains an end-to-end pipeline for fine-tuning **BERT-base-uncased** on the **MNLI (Multi-Genre Natural Language Inference)** dataset. The model learns to classify premise-hypothesis pairs into three categories: **entailment**, **neutral**, or **contradiction**.

This is **Task 1** of the UAS Deep Learning assignment — focusing on **Encoder-only Transformer architectures** for text classification.

## 🧠 Model & Architecture

| Attribute | Detail |
|-----------|--------|
| **Base Model** | `bert-base-uncased` |
| **Architecture** | Encoder-only Transformer (BERT family) |
| **Parameters** | 109M |
| **Task** | Natural Language Inference (3-class classification) |
| **Dataset** | [GLUE MNLI](https://huggingface.co/datasets/glue/viewer/mnli) |
| **Hardware** | NVIDIA GeForce RTX 4050 (6GB VRAM) |

## 📊 Results

| Metric | Validation Matched (In-Domain) | Validation Mismatched (Out-of-Domain) |
|--------|-------------------------------|--------------------------------------|
| **Accuracy** | **0.8023** | **0.8116** |
| **F1-Score (weighted)** | **0.8028** | **0.8120** |

### Per-Class Performance

| Class | Matched F1 | Mismatched F1 |
|-------|-----------|---------------|
| Entailment | 0.8170 | 0.8234 |
| Neutral | 0.7697 | 0.7809 |
| Contradiction | 0.8182 | 0.8295 |

## 📁 Repository Structure

```
.
├── README.md                          ← This file
├── requirements.txt                   ← Python dependencies
├── notebooks/
│   ├── 01_data_preprocessing.ipynb    ← Load & explore MNLI, tokenization
│   ├── 02_model_training.ipynb        ← Fine-tune BERT on MNLI
│   └── 03_evaluation.ipynb            ← Confusion matrix, error analysis
└── reports/
    ├── results.md                     ← Detailed metrics table
    └── analysis.md                    ← In-depth performance analysis
```

## 🚀 How to Run

### 1. Setup Environment

```bash
# Create and activate conda environment
conda create -n deeplearning python=3.11
conda activate deeplearning

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Notebooks in Order

```bash
jupyter notebook notebooks/01_data_preprocessing.ipynb
# Then:
jupyter notebook notebooks/02_model_training.ipynb
# Then:
jupyter notebook notebooks/03_evaluation.ipynb
```

### 3. Expected Runtime

| Notebook | Estimated Time | Description |
|----------|---------------|-------------|
| 01_data_preprocessing | ~10 minutes | Loading MNLI, tokenization |
| 02_model_training | ~2-3 hours | Fine-tuning BERT (3 epochs) |
| 03_evaluation | ~10 minutes | Predictions & analysis |

## 🏗️ Pipeline Overview

1. **Data Preprocessing**: Load MNLI from HuggingFace, exploratory analysis, tokenize with BERT tokenizer (max_length=128), save preprocessed datasets
2. **Model Training**: Load `bert-base-uncased`, configure TrainingArguments (batch_size=32, fp16, 3 epochs), train with HuggingFace Trainer, evaluate on both validation sets
3. **Evaluation & Analysis**: Confusion matrix, per-class metrics, error analysis, training curves

## 👥 Team Identification

| Name | Student ID | Class |
|------|-----------|-------|
| [Anggota 1] | [NIM] | TK-47-[XX] |
| [Anggota 2] | [NIM] | TK-47-[XX] |
| [Anggota 3] | [NIM] | TK-47-[XX] |

**Group:** [Group Name/Number]
**Captain:** [Captain Name]
**Course:** Deep Learning — Telkom University
**Instructor:** [Instructor Name]

## 📅 Deadline

**20 June 2026, 23:59 WIB**

---

*This repository is part of the UAS Final Term assignment for Deep Learning course.*
