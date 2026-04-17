# -*- coding: utf-8 -*-
"""Quick test: does the LoRA model generate anything meaningful?"""
import os
os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-14B-Instruct"
LORA_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"

print("=" * 60)
print("Quick Model Generation Test")
print("=" * 60)

# Test 1: Base model without LoRA
print("\n--- Test 1: Base model (no LoRA) ---")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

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

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"}
]
input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(input_text, return_tensors="pt").to(base_model.device)

with torch.no_grad():
    outputs = base_model.generate(**inputs, max_new_tokens=50, do_sample=False, pad_token_id=tokenizer.pad_token_id)

new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
response = tokenizer.decode(new_tokens, skip_special_tokens=True)
print(f"Base model response: {response[:200]}")

# Test 2: Base model + LoRA
print("\n--- Test 2: Base model + LoRA ---")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False, pad_token_id=tokenizer.pad_token_id)

new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
response = tokenizer.decode(new_tokens, skip_special_tokens=True)
print(f"LoRA model response: {response[:200]}")

# Test 3: LoRA with NER prompt
print("\n--- Test 3: LoRA with NER prompt ---")
ner_prompt = "Extract financial entities from this text: Alibaba revenue reached 100 billion yuan in 2024 Q3."
messages = [
    {"role": "system", "content": "You are a financial NER assistant."},
    {"role": "user", "content": ner_prompt}
]
input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=200, do_sample=False, pad_token_id=tokenizer.pad_token_id)

new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
response = tokenizer.decode(new_tokens, skip_special_tokens=True)
print(f"NER response: {response[:500]}")

# Test 4: Check raw token IDs
print("\n--- Test 4: Raw token IDs from LoRA model ---")
print(f"First 20 generated token IDs: {new_tokens[:20].tolist()}")
print(f"Decoded with special tokens: {tokenizer.decode(new_tokens[:20], skip_special_tokens=False)[:200]}")

print("\nDone.")
