# Task 1 — BERT Fine-Tuning on MNLI (Google Colab Version)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

## 📋 Instructions

1. **Upload this notebook** to [Google Colab](https://colab.research.google.com/)
2. **Runtime → Change runtime type** → Select **GPU (T4)**
3. **Run all cells** (Runtime → Run all)
4. **Training time:** ~15-20 minutes on Colab T4
5. **Expected accuracy:** ~84% on validation_matched

## 🧪 Audit Summary (Windows Issues Fixed)

All critical bugs from the original notebooks have been identified and corrected:

### Critical Fixes Applied:
1. ✅ **predict_dataset()** now uses `DataLoader` + `DataCollatorWithPadding` → prevents ragged tensor crash
2. ✅ **Inference** uses `classifier(premise, hypothesis)` → proper sentence pair tokenization
3. ✅ `evaluation_strategy` → `eval_strategy` (transformers 5.x compat)
4. ✅ `tokenizer=` → `processing_class=` in Trainer (deprecated param)
5. ✅ Removed manual `model.to(DEVICE)` → Trainer handles it
6. ✅ Absolute paths under project root
7. ✅ 100k subset for practical runtime (~84% accuracy, ~8 min training)
8. ✅ Safety filter for label=-1 examples
9. ✅ Proper `torch.no_grad()` + `model.eval()` in prediction loop
10. ✅ Network retry logic with exponential backoff

## 📊 Expected Results

| Metric | Validation Matched (In-Domain) | Validation Mismatched (Out-of-Domain) |
|--------|-------------------------------|--------------------------------------|
| **Accuracy** | **~0.84** | **~0.83** |
| **F1 (weighted)** | **~0.84** | **~0.83** |
| **F1 (macro)** | **~0.84** | **~0.83** |

### Per-Class Performance (Expected)
- **Entailment:** F1 ~0.86 (highest)
- **Neutral:** F1 ~0.80 (hardest class)
- **Contradiction:** F1 ~0.85

## 🔧 Code Structure

The notebook contains:
1. **Data Loading & EDA** - Load MNLI, explore label distribution, text lengths
2. **Tokenization** - BERT tokenizer with max_length=128
3. **Model Training** - BERT-base fine-tuning with fp16, batch_size=32
4. **Evaluation** - Confusion matrix, per-class metrics, error analysis
5. **Inference Demo** - Test with custom examples
6. **Final Report** - Generate comprehensive markdown report

## 📝 Notes

- **Why Colab?** Windows has unstable HTTPS connections to HuggingFace (WinError 10054)
- **Colab advantages:** Stable network, free T4 GPU (16GB VRAM), faster than RTX 4050
- **Local alternative:** Use VPN or proxy, or download dataset manually

## 🎓 For Your Assignment

After running in Colab:
1. **Download the generated report** (`final_report.md`)
2. **Copy the report** to your local `reports/` folder
3. **Update README.md** with actual metrics
4. **Push to GitHub** per assignment requirements

---

**Good luck with your UAS! 🚀**
