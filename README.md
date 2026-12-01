# HALO: Single-Pass Multimodal Hallucination Localization, Editing, and Prompt-Image Faithfulness

**Author:** Kandula Joji Kumar (`23CS01029`)  
**Supervisor:** Dr. Ram Prasad Padhy  
**Affiliation:** Department of Computer Science and Engineering, School of Electrical & Computer Sciences (SECS), Indian Institute of Technology Bhubaneswar  
**Repository:** [https://github.com/JojiK85/halo](https://github.com/JojiK85/halo)

---

## Overview

**HALO** is a lightweight, single-pass, reference-free **7B (4-bit NF4)** Vision-Language framework (`Qwen2.5-VL-7B-Instruct` backbone) for fine-grained multimodal hallucination localization, 4-class categorization, and minimal text editing:

- **Stage I (`HALO Verifier`):**
  1. **Part 1 — Unified SFT:** Trained on **138,416** audited `HalLoc` records (`57,876` Caption + `80,540` VQA; `0` validation leakage across `17,852` `HalLoc-val` records / `1,700` unique images) using QLoRA (`r=64, α=128`).
  2. **Part 2 — Length-Normalized DPO (`LN-DPO`):** Dual-adapter preference optimization (`Policy LoRA` vs. frozen `checkpoint-2000` `Ref LoRA`) on **1,170** 3-source pairs (`Caption + VQA + A-OKVQA`) using per-token length normalization (`1/|y|`), `0.5 NLL` regularization, and balanced `50% FP / 50% FN` guards to prevent standard DPO length collapse.
- **Stage II (`HALO-Gen` — Phase II Roadmap):** Reverses `57,876` `HalLoc-Caption` pairs (filtered for visible contradictions) and adapts on real diffusion benchmarks (`RichHF-18K`, `EvalMuse-40K`, `GenEval`) to localize violated prompt constraints in generated images and output structured image-repair guidance.

---

## Checkpoint Selection (`HalLoc-val` Sweep, 17,852 Items / 1,700 Images)

All Stage I Part 1 SFT checkpoints were evaluated on the full `17,852`-record `HalLoc-val` split (`results/halloc_val/checkpoint_sweep_results.json`):

| SFT Checkpoint | Total Loss | Caption Loss | VQA Loss | Rank |
| :--- | :---: | :---: | :---: | :---: |
| `checkpoint-1000` | 1.2746 | 0.6857 | 1.6474 | #9 |
| **`checkpoint-2000` (Selected Anchor)** | **1.1616** | 0.6323 | **1.4967** | **#1** |
| `checkpoint-3000` | 1.1844 | 0.6322 | 1.5339 | #3 |
| `checkpoint-4000` | 1.1743 | **0.6204** | 1.5250 | #2 |
| `checkpoint-5000` | 1.2139 | 0.6361 | 1.5796 | #4 |
| `checkpoint-6000` | 1.2171 | 0.6368 | 1.5845 | #5 |
| `checkpoint-7000` | 1.2454 | 0.6537 | 1.6199 | #7 |
| `checkpoint-8000` | 1.2402 | 0.6553 | 1.6105 | #6 |
| `checkpoint-8650` (Final) | 1.2456 | 0.6584 | 1.6173 | #8 |

- **Why `checkpoint-2000`:** Achieves the lowest total validation loss (`1.1616`) and lowest VQA loss (`1.4967`); validation loss rises monotonically from `checkpoint-3000` (`1.1844`) to `checkpoint-8650` (`1.2456`) due to overfitting.

---

## Out-of-Domain Evaluation (`MHaluBench`, 400 Items / 896 Segments / 1,465 Claims)

### 1. Core Stage I Progression vs. `ZINA-72B`

| Model | Size | Seg P | Seg R | Seg MacF1 | Clm P | Clm R | Clm MacF1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-VL-7B` (Zero-Shot) | 7B | **97.0%** | 42.3% | 59.59% | 89.2% | 46.6% | 66.47% |
| Stage I Part 1: `cp2000` (Zero-Shot) | 7B | 94.3% | 73.1% | 77.54% | 88.7% | 71.3% | 79.04% |
| Stage I Part 1: `cp2000` (Few-Shot) | 7B | 88.1% | **82.4%** | 78.06% | 78.7% | **84.7%** | 78.36% |
| **Stage I Part 2: `LN-DPO` (1-Ep)** | **7B** | 91.1% | 78.6% | **78.51%** | 84.3% | 80.2% | **80.62%** |
| `ZINA-72B` (72B, 2-Stage Reference) | 72B | 93.5% | 89.1% | 86.79% | 89.8% | 84.2% | 85.87% |

### 2. Full Ablation Comparison (`results/mhalubench_400/comparison_champion.txt`)

| Variant | Clm P | Clm R | Clm Acc | Clm MacF1 | Seg P | Seg R | Seg Acc | Seg MacF1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cp8650` (Zero-Shot) | 86.5% | 67.9% | 76.38% | 76.38% | 93.4% | 71.8% | 77.23% | 76.18% |
| `cp8650` (Few-Shot) | 81.9% | 78.2% | 78.36% | 78.22% | 90.9% | 77.8% | 79.46% | 77.85% |
| `cp8650` (VQA-Fixed) | 79.5% | 80.5% | 77.75% | 77.45% | 88.6% | 79.0% | 78.68% | 76.67% |
| Standard SFT + DPO (Collapse) | 53.9% | 100.0% | 53.85% | 35.00% | 65.7% | 100.0% | 65.66% | 39.63% |
| **`LN-DPO` (1-Ep, `1,170` pairs)** | 84.3% | 80.1% | **80.75%** | **80.63%** | 91.1% | 78.6% | **80.13%** | **78.51%** |
| `LN-DPO` (3-Ep, 1K pairs) | 89.8% | 70.8% | 79.39% | 79.38% | 95.6% | 70.5% | 77.57% | 76.74% |
| `LN-DPO` (3K Expanded) | **93.5%** | 66.1% | 78.70% | 78.64% | **97.5%** | 64.9% | 74.89% | 74.39% |
| `LN-DPO` (FN-Boosted) | 90.6% | 70.5% | 79.66% | 79.65% | 96.4% | 69.2% | 77.12% | 76.40% |
| `ZINA-72B` (72B, 2-Stage) | 89.8% | 84.2% | 85.94% | 85.86% | 93.5% | 89.1% | 88.28% | 86.79% |

---

## Repository Structure

```text
git_halo/
├── README.md
├── .gitignore
├── poster/
│   └── BTP_POSTER_IITBBS.html          # 42 in x 21 in IIT Bhubaneswar BTP Poster
├── src/
│   └── halo/                           # Core model loader, collator, prompts, parser, metrics
│       ├── __init__.py
│       ├── data_collator.py
│       ├── metrics.py
│       ├── model_loader.py
│       ├── output_parser.py
│       ├── prompts.py
│       ├── trainer.py
│       └── utils.py
├── scripts/
│   ├── train_sft_unified.py            # Stage I Part 1: Unified SFT on HalLoc (138.4K)
│   ├── train_ln_dpo.py                 # Stage I Part 2: Dual-Adapter LN-DPO + NLL
│   ├── mine_dpo_pairs.py               # Preference pair mining (FP / FN guards)
│   ├── eval_halloc.py                  # HalLoc task evaluation
│   ├── eval_halloc_correction_metrics.py # HalLoc correction/edit evaluation
│   ├── recompute_halloc_metrics.py     # HalLoc metric verification
│   ├── eval_mhalubench_base.py         # Base Qwen2.5-VL-7B MHaluBench evaluation
│   ├── eval_mhalubench_zeroshot.py     # Zero-Shot MHaluBench evaluation
│   ├── eval_mhalubench_fewshot.py      # Few-Shot MHaluBench evaluation
│   ├── eval_mhalubench_ln_dpo.py       # LN-DPO (vqafix) MHaluBench evaluation
│   ├── eval_mhalubench_s2.py           # Stage-1 Part 2 verified MHaluBench eval
│   └── compare_mhalubench.py           # Side-by-side MHaluBench comparison
└── results/
    ├── halloc_val/                     # HalLoc-val checkpoint sweep & LN-DPO histories
    ├── halloc_test/                    # HalLoc-test VQA evaluation report (cp2000)
    └── mhalubench_400/                 # Official 400-item MHaluBench JSONs & summaries
```

---

## Key References

1. **ZINA:** Wada et al., *ZINA: Multimodal Fine-grained Hallucination Detection & Editing*, CVPR 2026.
2. **HalLoc:** Park et al., *HalLoc: Token-level Localization of Hallucinations for VLMs*, CVPR 2025.
3. **MHaluBench:** Chen et al., *Unified Hallucination Detection for MLLMs*, ACL 2024.
4. Bai et al., *Qwen2.5-VL* (2025); Rafailov et al., *Direct Preference Optimization (DPO)*, NeurIPS 2023.
5. Cho et al., *Davidsonian Scene Graph (DSG)*, ICLR 2024; Liang et al., *RichHF-18K*, CVPR 2024.
