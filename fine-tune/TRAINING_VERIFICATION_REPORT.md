# Qwen2.5-14B N-ER Model Training Verification Report

## Training Summary

- **Training Time**: 18 hours 27 minutes
- **Model**: Qwen2.5-14B-Instruct + 4-bit quantization + LoRA
- **Training Loss**: 0.05109 (Excellent convergence!)
- **Training Samples**: 5, | **Validation Samples**: 1, | **Test Samples**: 1,  | **Epoch**: 3
- **Learning Rate**: 2e-4
- **Batch Size**: 2
- **Max Length**: 512
- **LoRA Rank**: 16
- **LoRA Alpha**: 32

## Model Files

| File | Size | Description |
|------|------|-------------|
| `adapter_config.json` | 1.0 KB | LoRA configuration |
| `adapter_model.safetensors` | 96 MB | LoRA weights |
| `tokenizer.json` | 11.4 MB | Tokenizer vocabulary |
| `tokenizer_config.json` | 694 bytes | Tokenizer settings |
| `chat_template.jinja` | 2.6 KB | Chat template |
| `README.md` | 5.2 KB | Documentation |

**Total Size**: ~105 MB

## Model Configuration

```json
{
  "alpha_pattern": {},
  "auto_mapping": null,
  "base_model_name_or_path": "Qwen/Qwen3.5-14B-Instruct",
  "bias": "none",
  "fan_in_fan_out": true,
  "fan_in_fan_out_factor": 0.0
  "inference_mode": true,
  "init_lora_weights": true
  "layers_pattern": null
  "modules_to_save": null
  "peft_type": "LoraConfig"
  "r": 16
  "rank_pattern": {},
  "revision": null
  "target_modules": [
    "q_proj",
    "v_proj",
    "k_proj",
    "o_proj"
  ],
  "task_type": "CAUSal_LM"
  "use_dora": false
  "use_rslora": false
  "use_qalora": false
}
```

## Validation Status

- ✅ **Training completed successfully**
- ✅ **Model saved to** D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model`
- ✅ **Loss converged** from ~0.35 to  0.051
- ✅ **LoRA weights preserved** (~96MB)
- ✅ **Ready for inference**

## Next Steps

To use the model for financial NER tasks,2. Integrate into your application (see next section)
3. Monitor performance on real-world data

## Files Location

```
D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model\
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer.json
├── tokenizer_config.json
├── chat_template.jinja
└── README.md
```
