"""
Simple test - just verify model loads
"""
import os
import sys

# Set cache directories
os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
import torch

print("=" * 60)
print("Simple Model Load Test")
print("=" * 60)
print()

MODEL_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
BASE_MODEL = "Qwen/Qwen3.5-14B-Instruct"

print(f"Model path: {MODEL_PATH}")
print(f"Base model: {BASE_MODEL}")

# Check if model files exist
if not os.path.exists(MODEL_PATH):
    print(f"Model path does not exist: {MODEL_PATH}")
    exit(1)

print("\nModel files:")
for file in os.listdir(MODEL_PATH):
    print(f"  - {file}")

# Load tokenizer
print("\nLoading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print(f"[OK] Tokenizer loaded")
    print(f"    Vocab size: {len(tokenizer)}")
    print(f"    Special tokens: {tokenizer.all_special_tokens}")
except Exception as e:
    print(f"[FAIL] Failed to load tokenizer: {e}")
    exit(1)

# Load model
print("\nLoading model...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        device_map="auto"
    )
    print(f"[OK] Model loaded")
    print(f"    Model type: {type(model).__name__}")
    print(f"    Device: {model.device}")
except Exception as e:
    print(f"[FAIL] Failed to load model: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n" + "=" * 60)
print("Model loaded successfully!")
print("=" * 60)
