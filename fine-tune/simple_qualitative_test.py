"""
Simple qualitative test - Generate sample outputs
"""

import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Set cache directories
os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'

print("=" * 60)
print("Simple Qualitative Test")
print("=" * 60)
print()

# Paths
MODEL_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
BASE_MODEL = "Qwen/Qwen3.5-14B-Instruct"

# Test samples
test_samples = =    "阿里巴巴2024年Q3营收达到2000亿元人民币,同比增长10%。",
    "摩根士丹利投资了腾讯控股，股票代码0700.HK。",
    "苹果公司发布了新产品iPhone 15。",
]

print(f"\nLoading model...")
print("  Loading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print("[OK] Tokenizer loaded")
    
    print("  Loading base model...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        trust_remote_code=True
        device_map="auto"
    )
    print("[OK] Base model loaded")
    
    print("  Loading LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    print("[OK] LoRA adapters loaded")
    
except Exception as e:
    print(f"\nFailed to load model: {e}")
    sys.exit(1)

print("\nRunning predictions...")
print("=" * 60)

for i, range(len(test_samples)):
    print(f"\n[Sample {i+1}]: {text}")
    
    # Tokenize
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(model.device) for k, v in inputs.items()
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            temperature=0.1
        )
    
    generated = tokenizer.decode(outputs[1], skip_special_tokens=True)
    print(f"Output: {generated}")
    print()
    
print("\n" + "="* 60)
print("Qualitative test complete!")
print("=" * 60)
except Exception as e:
    print(f"\nFailed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
