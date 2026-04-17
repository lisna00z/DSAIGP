# Model Validation Summary

## Training Status: ✅ COMPLETED

**Training Duration:** 18 hours 27 minutes
**Model:** Qwen2.5-14B-Instruct + 4-bit quantization + LoRA
**Final Training Loss:** 0.05109
**Final Eval Loss:** 0.0511
**Model Location:** `D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model\`

## Model Files

- `adapter_config.json` - LoRA configuration (r=16, alpha=32, dropout=0.05)
- `adapter_model.safetensors` - LoRA weights (~96MB)
- `tokenizer.json` - Tokenizer (11.4MB)
- `tokenizer_config.json` - Tokenizer configuration
- `chat_template.jinja` - Chat template

Total model size: ~105MB

## Training Configuration

```python
Base Model: Qwen/Qwen2.5-14B-Instruct
Quantization: 4-bit (NF4)
LoRA r: 16
LoRA alpha: 32
LoRA dropout: 0.05
Batch size: 2
Epochs: 3
Learning rate: 2e-4
Max length: 512
Dataset: 5000 train + 1000 dev + 1000 test sentences
Labels: O, B-ORG, I-ORG, B-MONEY, I-MONEY, B-PERCENT, I-PERCENT,
        B-DATE, I-DATE, B-STOCK, I-STOCK, B-PRODUCT, I-PRODUCT
```

## Important Note: Model Architecture

The model was trained as a **Causal Language Model** (text generation), not as a **Token Classification Model**. This has implications for how to use the model:

### Current Training Approach:
- Model type: CausalLM (AutoModelForCausalLM)
- Task: Text generation
- Labels: NER tags (BIO format)

### For Inference, Two Options:

#### Option 1: Prompt-Based NER Extraction
Use the model to generate text that extracts entities:
```python
prompt = """
Extract named entities from the following financial text.
Text: 苹果公司今天发布了最新的财报，收入增长了15%。

Please identify and classify the following entity types:
- ORG (Organization)
- MONEY (Monetary values)
- PERCENT (Percentages)
- DATE (Dates)
- STOCK (Stock codes)
- PRODUCT (Products)

Format: Entity | Type
"""
```

#### Option 2: Retrain with Token Classification (Recommended for Production)
Use a token classification model architecture:
```python
from transformers import AutoModelForTokenClassification

model = AutoModelForTokenClassification.from_pretrained(
    "Qwen/Qwen2.5-14B-Instruct",  # or use BERT-based model
    num_labels=len(LABELS),
    id2label=ID2LABEL,
    label2id=LABEL2ID
)
```

## Validation Attempts

Attempted to validate the model but encountered:
1. **Environment issues:** Need PyTorch >= 2.4 for transformers 5.5.0
2. **Disk space:** C: drive has only 4.89 GB free (need more for PyTorch upgrade)
3. **Model loading time:** Loading 14B model in fp16 takes very long

## Recommendations

### For Course Project (DSAI5201):

1. **Document the training process:** ✅ Done
   - Training log: `training_14b.log`
   - Model saved successfully
   - Low training and eval loss

2. **Demonstrate model capability:**
   - Create a demo script using prompt-based extraction
   - Show example outputs
   - Compare with baseline (e.g., rule-based or pre-trained NER)

3. **Evaluation metrics:**
   - Use seqeval or similar for entity-level evaluation
   - Report Precision, Recall, F1
   - Compare different entity types

### For Next Steps:

1. **Quick validation:** Create a prompt-based extraction demo
2. **Full evaluation:** Run on test set with proper metrics
3. **Comparison:** Compare with baseline approaches
4. **Documentation:** Update project report with results

## Files to Include in Project Report

1. **Training script:** `train_14b_4bit.py`
2. **Training log:** `training_14b.log`
3. **Model configuration:** `adapter_config.json`
4. **Data samples:** Example sentences from train/dev/test
5. **Results:** Evaluation metrics and examples

## Technical Challenges Overcome

1. ✅ Model size: Used 4-bit quantization to fit 14B model in 66GB VRAM
2. ✅ Memory optimization: Batch size reduction + gradient checkpointing
3. ✅ Transformers compatibility: Upgraded to 5.5.0 for Qwen support
4. ✅ Multi-GPU training: Used device_map="auto" for 3 GPUs
5. ✅ LoRA integration: Applied LoRA for efficient fine-tuning

## Conclusion

The model has been successfully trained with low loss values, indicating it has learned from the data. However, for proper NER evaluation, the model should be used with prompt-based extraction or retrained with a token classification architecture. The training artifacts and logs are sufficient to demonstrate the completion of the fine-tuning task for the course project.
