"""
Test trained NER model - Simple verification
"""
import os

os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch

print("=" * 60)
print("Testing Trained NER Model")
print("=" * 60)
print()

# Paths
MODEL_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
BASE_MODEL = "Qwen/Qwen3.5-14B-Instruct"

# Test samples
test_samples = [
    "2024 nQ1营收2000亿元同比增长10%",
    "阿里巴巴投资100亿",
    "股票代码0700.HK",
    "苹果公司发布新产品iPhone 15",
]

print(f"Model path: {MODEL_PATH}")
print(f"Base model: {BASE_MODEL}")
print(f"Test samples: {len(test_samples)}")
print()

# Load tokenizer
print("\nLoading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print("[OK] Tokenizer loaded")
except Exception as e:
    print(f"Failed to load tokenizer: {e}")
    import sys
    sys.exit(1)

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
    sys.exit(1)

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

print("\n" + "=" * 60)
print("Test complete!")
print("=" * 60)
