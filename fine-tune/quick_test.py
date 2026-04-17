"""
Quick test to load and verify the trained model
"""

import os
os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

print("=" * 60)
print("Quick Model Test")
print("=" * 60)
print()

MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"
ADAPTER_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"

print(f"Configuration:")
print(f"  Base Model: {MODEL_NAME}")
print(f"  Adapter: {ADAPTER_PATH}")
print()

print("Step 1: Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"  [OK] Tokenizer loaded (vocab: {len(tokenizer)})")
print()

print("Step 2: Checking GPU availability...")
if torch.cuda.is_available():
    print(f"  [OK] CUDA available")
    print(f"  GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"    GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
else:
    print(f"  [FAIL] CUDA not available")
    exit(1)
print()

print("Step 3: Loading base model in fp16...")
print("  This may take a few minutes...")
try:
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="auto"
    )
    print(f"  [OK] Base model loaded")
except Exception as e:
    print(f"  [FAIL] Error loading base model: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
print()

print("Step 4: Loading LoRA adapter...")
try:
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
    print(f"  [OK] Adapter loaded")
except Exception as e:
    print(f"  [FAIL] Error loading adapter: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
print()

print("Step 5: Testing inference...")
test_text = "苹果公司今天发布了最新的财报，收入增长了15%。"
print(f"  Test input: {test_text}")

try:
    inputs = tokenizer(test_text, return_tensors='pt', truncation=True, max_length=128)
    input_ids = inputs['input_ids'].cuda()
    attention_mask = inputs['attention_mask'].cuda()
    
    print("  Running inference...")
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=30,
            do_sample=False,
            temperature=0.1,
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"  Generated: {generated_text}")
    print(f"  [OK] Inference successful")
except Exception as e:
    print(f"  [FAIL] Error during inference: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
print()

print("=" * 60)
print("TEST COMPLETED SUCCESSFULLY")
print("=" * 60)
print()
print("Note: The model is a CausalLM trained for text generation.")
print("For NER tasks, we need to use prompt-based extraction or")
print("retrain with a token classification approach.")
print()
