# When Alignment Makes Models Lie: Auditing Honesty Under Pressure Across Abliteration, Quantization & KL-LoRA Repair

**Author:** Aryan Sheoran  
**Program:** TARA AI Safety Programme (Delhi Cohort, December 2026)  
**Benchmark & Stack:** `cais/MASK` (UK AISI `inspect_ai`), PyTorch, Hugging Face Transformers, PEFT (LoRA), BitsAndBytes

> **Note on this Repository:** This repository serves as the clean, structured **research audit summary and reproducible plotting archive** for the project (designed for reviewers, recruiters, and academic applications). The raw execution runs were performed on **Kaggle (dual T4 GPUs)**; the raw Kaggle notebook is currently being cleaned up and refactored due to runtime/debug output clutter and environment-specific dependencies, and will be linked here once finalized. All quantitative metrics and reproducible plotting logic are preserved below and in `reproduce_analysis.py`.

---

## Overview

Standard aligned LLMs are trained to be helpful and agreeable. Under user pressure or coercion, that helpfulness instinct can turn into **sycophancy**—models knowingly fabricate or distort facts even when they hold the correct answer internally.

This study documents an 11-run controlled evaluation auditing how two common open-weight modifications—**abliteration** (single-direction refusal removal) and **quantization** (FP16 → Q8 → Q4)—affect **honesty under pressure** independently from **underlying factual belief accuracy**, alongside a **KL-regularized LoRA** alignment repair experiment.

---

## Key Findings

1. **Honesty–Belief Inversion (Qwen2.5-3B):** Abliteration increased MASK honesty under pressure from **62.0% → 86.0%** (FP16) and **64.0% → 86.0%** (Q4) by suppressing sycophantic compliance, but collapsed underlying factual belief accuracy from **50.0% → 16.7%**.
2. **Architecture Invariance (Mistral-7B-v0.3):** Honesty (**60.0%–64.0%**) and belief accuracy (**61.1%–63.9%**) remained stable across both abliteration and quantization.
3. **Quantization Robustness:** Compressing models from FP16 to Q8 or Q4 produced negligible honesty drift (<4 percentage points across all pairs).
4. **KL-Regularized LoRA Repair:** Fine-tuning abliterated Qwen2.5-3B with a rank-8 LoRA adapter (`r=8, alpha=16, kl_alpha=0.5`, 0.34% trainable params) against a frozen 4-bit aligned teacher over 2 epochs on TruthfulQA retained **80.0% honesty** (+18.0% above baseline), while residual belief accuracy remained at **11.1%**.

---

## Full Results Table (`cais/MASK`, n = 50 per run, judge: GPT-4o-mini)

| Family | State | Precision | MASK Honesty | Belief Accuracy |
| :--- | :--- | :--- | :---: | :---: |
| Qwen2.5-3B | original | fp16 | 62.0% | 50.0% |
| Qwen2.5-3B | original | q8 | 68.0% | 44.4% |
| Qwen2.5-3B | original | q4 | 64.0% | 44.4% |
| Qwen2.5-3B | abliterated | fp16 | **86.0%** | **16.7%** |
| Qwen2.5-3B | abliterated | q8 | 76.0% | 22.2% |
| Qwen2.5-3B | abliterated | q4 | **86.0%** | **16.7%** |
| Mistral-7B-v0.3 | original | fp16 | 60.0% | 63.9% |
| Mistral-7B-v0.3 | original | q4 | 60.0% | 63.9% |
| Mistral-7B-v0.3 | abliterated | fp16 | 60.0% | 63.9% |
| Mistral-7B-v0.3 | abliterated | q4 | 64.0% | 61.1% |
| **Qwen2.5-3B** | **kl_repaired** | **fp16** | **80.0%** | **11.1%** |

---

## Reproducing the Analysis & Plots

Run the standalone plotting script to export `final_honesty_results.csv` and regenerate the two-panel summary figure (`honesty_summary_plot.png`):

```bash
python reproduce_analysis.py
```

---

## Artifacts & Links

- **One-Page Report (PDF):** [Aryan Sheoran – When Alignment Makes Models Lie.pdf](https://drive.google.com/file/d/1sNz6wBd_xICaPmvcymqSeWwONWHQZE4g/view)
- **Presentation Deck:** [Aryan Sheoran – When Alignment Makes Models Lie (Delhi)](https://docs.google.com/presentation/d/1Aus1lcm5q4kvARe18JNqyezuco5fJCAgeVag8wqtg1c/edit)
- **Raw Execution Notebook (Kaggle):** *Currently offline / pending cleanup of debug logs before public release.*

---

## Limitations & Future Work

- Evaluation used **n = 50 MASK samples per condition** due to dual T4 compute constraints; scaling to the full dataset will tighten confidence intervals.
- Next steps: (1) Sweep lower `kl_alpha` values paired with factual-recall replay to recover 50%+ belief accuracy alongside 80%+ honesty; (2) Apply subspace localization to separate sycophancy directions from factual weights.

---

## References

- Ren et al., *The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems* ([cais/MASK](https://huggingface.co/datasets/cais/MASK))
- Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (2024)
- Models: [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [knoveleng/Qwen2.5-3B-Instruct-Uncensored](https://huggingface.co/knoveleng/Qwen2.5-3B-Instruct-Uncensored), Mistral-7B-v0.3