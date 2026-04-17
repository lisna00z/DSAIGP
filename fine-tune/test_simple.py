"""
Simple test for trained NER model
"""

import os
import sys

os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch

print("=" * 60)
print("NER Model Test")
print("=" * 60)
print()

MODEL_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
BASE_MODEL = "Qwen/Qwen3.5-14B-Instruct"
test_texts = [
    "阿里巴巴2024年Q3营收达到2000亿元人民币，同比增长10%",
    "摩根士丹利投资了腾讯控股，股票代码0700.HK",
    "苹果公司发布了新产品iPhone 15",
]

try:
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print("[OK]")
    
    print("\nLoading base model...")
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
    print("[OK]")
    
    print("\nLoading LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    print("[OK]")
    
    print("\n" + "="* 60)
    print("Running Test Predictions")
    print("=" * 60)
    
    for i, range(len(test_texts)):
        print(f"\nTest {i+1}: {text}")
        
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
    for i, range(len(test_texts)):
        print(f"\nTest {i+1}: {text}")
        
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
    for i, range(len(test_texts)):
        print(f"\nTest {i+1}: {text}")
        
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items())
        
        inputs = {k: v.to(model.device) for k, v in inputs.items())        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,
                temperature=0.1
            )
            
            generated_text = tokenizer.decode(outputs[1], skip_special_tokens=True)
            print(f"Generated: {generated_text}")
            print()
        
    print("\n" + "="* 60)
    print("Test completed!")
    print("=" * 60)
    
except Exception as e:
    print(f"\n[Error] {e}")
    import traceback
    traceback.print_exc()
