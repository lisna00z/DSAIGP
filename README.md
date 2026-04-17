# Financial NER with Qwen2.5-14B + QLoRA

中文说明见下方「中文版本」部分。  
This repository contains a practical Financial NER project built with Qwen2.5-14B, 4-bit quantization, and LoRA/QLoRA fine-tuning.

---

## Overview

The project goal is to extract structured entities from finance-domain text and output JSON entities like:

```json
[
  {"text": "招商银行", "type": "BANK"},
  {"text": "提额", "type": "COMMENTS_N"}
]
```

### Final task setup in this repo

- **Model base**: `Qwen2.5-14B-Instruct` (4-bit quantized)
- **Fine-tuning approach**: SFT + LoRA (QLoRA workflow)
- **Final dataset used**: `bank_finance` (CoNLL format)
- **Entity types**: `BANK`, `COMMENTS_ADJ`, `COMMENTS_N`, `PRODUCT`

---

## Current Results (Latest)

### Training summary (final 3-GPU run)

- `train_runtime`: `5366.191s` (~89.4 minutes)
- `train_loss`: `0.0933`
- `dev_loss`: `0.0612`
- Metrics source: `fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/metrics_summary.json`

### Evaluation summary

Two evaluation variants were run on a 20-sample test subset:

| Variant | Precision | Recall | F1 |
|---|---:|---:|---:|
| Baseline post-processing | 0.7273 | 0.8000 | 0.7619 |
| F1-boosted post-processing | 0.8846 | 0.7667 | **0.8214** |

Notes:
- F1=0.8214 is currently the best reported result in this repository.
- This score comes from the repository's reproducible evaluation script and config.

---

## Repository Structure

```text
DSAIGP/
├─ fine-tune/
│  ├─ train_fast_sft_ner.py                 # Main retraining script
│  ├─ evaluate_system_bank_ner.py           # Main evaluation + system test script
│  ├─ data/
│  │  ├─ raw/                               # Old dataset (known quality issues)
│  │  └─ normal/
│  │     ├─ bank_finance/                   # Final dataset used for training/eval
│  │     └─ clue_ner_labeled_split/         # Auxiliary dataset
│  ├─ models/
│  │  └─ qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/
│  │     ├─ metrics_summary.json
│  │     ├─ system_eval_report_20.json
│  │     ├─ system_eval_report_20_f1boost.json
│  │     └─ final_model/                    # Adapter files (large model artifacts)
│  ├─ FULL_PROJECT_REPORT_20260417.md       # Full technical report
│  └─ logs/                                 # Training/evaluation logs
├─ Project_Outline_Bilingual.md
└─ README.md
```

---

## Quick Start

## 1) Install dependencies

```bash
cd fine-tune
pip install -r requirements.txt
```

## 2) Prepare data

Use these files (already prepared in this repo):

- `fine-tune/data/normal/bank_finance/train.conll`
- `fine-tune/data/normal/bank_finance/dev.conll`
- `fine-tune/data/normal/bank_finance/test.conll`

## 3) Train

Example (Windows PowerShell, 3 GPUs):

```powershell
$env:CUDA_VISIBLE_DEVICES='0,1,2'
python fine-tune/train_fast_sft_ner.py `
  --train-file fine-tune/data/normal/bank_finance/train.conll `
  --dev-file fine-tune/data/normal/bank_finance/dev.conll `
  --test-file fine-tune/data/normal/bank_finance/test.conll `
  --output-dir fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-custom `
  --epochs 1 `
  --max-length 192 `
  --train-batch-size 8 `
  --eval-batch-size 16 `
  --grad-accum 4 `
  --eval-steps 100
```

## 4) Evaluate (baseline)

```powershell
$env:CUDA_VISIBLE_DEVICES='0,1,2'
python fine-tune/evaluate_system_bank_ner.py `
  --adapter-dir fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/final_model `
  --train-file fine-tune/data/normal/bank_finance/train.conll `
  --test-file fine-tune/data/normal/bank_finance/test.conll `
  --max-samples 20 `
  --report-json fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/system_eval_report_20.json `
  --report-md fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/system_eval_report_20.md
```

## 5) Evaluate (F1-boosted config used for 0.8214)

```powershell
$env:CUDA_VISIBLE_DEVICES='0,1,2'
python fine-tune/evaluate_system_bank_ner.py `
  --adapter-dir fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/final_model `
  --train-file fine-tune/data/normal/bank_finance/train.conll `
  --test-file fine-tune/data/normal/bank_finance/test.conll `
  --max-samples 20 `
  --max-new-tokens 48 `
  --adj-min-freq 20 `
  --report-json fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/system_eval_report_20_f1boost.json `
  --report-md fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/system_eval_report_20_f1boost.md
```

---

## System Pass Explanation

In the evaluation script, `system_pass` requires all conditions to be true:

1. `no_runtime_error`
2. `json_parse_rate >= 0.95`
3. `avg_latency <= 8s`

So a model can have a strong F1 while still showing `system_pass = false` if parsing robustness or latency thresholds are not met.

---

## Hardware & Latency Notes

Measured PCIe links on this machine:

- GPU0: Gen3 x16
- GPU1: Gen3 x4
- GPU2: Gen3 x4

Implication:
- For multi-GPU inference with a 14B model and `device_map=auto`, cross-GPU transfer can be a major bottleneck.
- Uneven PCIe lane widths (`x16 + x4 + x4`, or worse with x1 in some setups) can increase end-to-end latency.

---

## Known Issues / Lessons Learned

1. The old `fine-tune/data/raw` dataset had severe quality issues (very short samples, limited labels, corrupted text).
2. Token-classification route with specific 4-bit + package versions showed stability issues in this environment.
3. SFT extraction route with controlled post-processing gave better practical robustness.

---

## Reproducibility Files

Core files for report support:

- `fine-tune/train_fast_sft_ner.py`
- `fine-tune/evaluate_system_bank_ner.py`
- `fine-tune/FULL_PROJECT_REPORT_20260417.md`
- `fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/metrics_summary.json`
- `fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/system_eval_report_20.json`
- `fine-tune/models/qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156/system_eval_report_20_f1boost.json`

---

## What Is Excluded From GitHub

To keep repository size manageable, large model artifacts are recommended to be excluded:

- `fine-tune/models/**/final_model/adapter_model.safetensors`
- large checkpoints and optimizer states
- local virtual environments (`venv/`)
- cache folders

---

## 中文版本（简要）

本项目是一个金融领域命名实体识别（NER）工程化实践，核心路线是：

1. 发现并修复原始数据集质量问题  
2. 使用 Qwen2.5-14B + 4bit + LoRA 进行 SFT 微调  
3. 建立可复现训练与评测闭环  
4. 通过后处理策略将 F1 从 `0.7619` 提升到 `0.8214`

最终训练使用数据集：

- `fine-tune/data/normal/bank_finance/{train,dev,test}.conll`

最终推荐查看文件：

- 完整报告：`fine-tune/FULL_PROJECT_REPORT_20260417.md`
- 提分结果：`fine-tune/models/.../system_eval_report_20_f1boost.json`

