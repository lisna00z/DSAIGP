"""
Simple inference test for trained NER model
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
print("Testing Trained NER Model")
print("=" * 60)
print()

MODEL_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
BASE_MODEL = "Qwen/Qwen3.5-14B-Instruct"

print(f"Model path: {MODEL_path}")
print(f"Base model: {BASE_MODEL}")

print(f"Test texts: {len(test_texts)}")
print(f"Max_samples: {max_samples}")
print()

LABELS = ["O", "B-ORG", "I-ORG", "B-MONEY", "I-MONEY", "B-PERCENT", "I-PERCENT",
          "B-DATE", "I-DATE", "B-STOCK", "I-STOCK", "B-PRODUCT", "I-PRODUCT"]

print(f"Loading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print("[OK] Tokenier loaded")
    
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
    print("[OK] Base model loaded")
    
    print("\nLoading LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    print("[OK] LoRA adapters loaded")
    
    print("\nRunning predictions...")
    for i in range(len(test_texts)):
        print(f"\nTest {i+1}: {text}")
        
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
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
