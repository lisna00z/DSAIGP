"""
Minimal test - just verify model works
"""

import os
os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from transformers import BitsAndBytesConfig
from peft import PeftModel
import torch

print("=" * 60)
print("Testing Trained Model")
print("=" * 60)
print()

MODEL_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
BASE_MODEL = "Qwen/Qwen3.5-14B-Instruct"

test_samples = [
    "2024 nQ1营收达到2000亿元人民币，同比增长10%",
    "摩根士丹利投资了腾讯控股",
    "股票代码0700.HK",
    "苹果公司发布了新产品iPhone 15",
    "2024年第一季度，    "中信银行宣布将存量存款准备金率下调50个基点",
]

print(f"Test samples: {len(test_samples)}")

# Load tokenizer
print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
print("[OK] Tokenizer loaded")

# Load model
print("\nLoading model...")
try:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        trust_remote_code=True,
        device_map="auto"
    )
    print("[OK] Base model loaded")
    
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    print("[OK] LoRA adapters loaded")
except Exception as e:
    print(f"\nFailed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Generate outputs
print("\nGenerating outputs...")
for i, text in enumerate(test_samples):
    print(f"\nSample {i+1}: {text}")
    
    # Tokenize
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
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

print("Testing Trained Model")
print("=" * 60)

MODEL_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
BASE_MODEL = "Qwen/Qwen3.5-14B-Instruct"

# Test samples
test_samples = [
    "2024 nQ1营收2000亿元，同比增长10%",
    "阿里巴巴宣布投资了100亿",
    "摩根士丹利看好苹果股票",
]

print(f"Model path: {MODEL_PATH}")
print(f"Base model: {BASE_MODEL}")
print(f"Test samples: {len(test_samples)}")

# Load tokenizer
print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
print("[OK] Tokenizer loaded")

# Load model
print("\nLoading model...")
try:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        trust_remote_code=True,
        device_map="auto"
    )
    print("[OK] Base model loaded")
    
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    print("[OK] LoRA adapters loaded")
except Exception as e:
    print(f"\nFailed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Generate outputs
print("\nGenerating outputs...")
for i, text in enumerate(test_samples):
    print(f"\nSample {i+1}: {text}")
    
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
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
