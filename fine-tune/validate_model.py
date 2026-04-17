"""
Validate the trained NER model on test dataset
"""

import os
import sys
import json

os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from collections import defaultdict

print("=" * 60)
print("Model Validation Script")
print("=" * 60)
print()

MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"
ADAPTER_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
TEST_FILE = r"D:\projects\DSAIGP\fine-tune\data\raw\test.conll"

LABELS = ["O", "B-ORG", "I-ORG", "B-MONEY", "I-MONEY", "B-PERCENT", "I-PERCENT",
          "B-DATE", "I-DATE", "B-STOCK", "I-STOCK", "B-PRODUCT", "I-PRODUCT"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

print(f"Configuration:")
print(f"  Base Model: {MODEL_NAME}")
print(f"  Adapter: {ADAPTER_PATH}")
print(f"  Test Data: {TEST_FILE}")
print()

def load_conll(filepath):
    sentences = []
    labels = []
    current_sent = []
    current_labels = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line == '':
                if current_sent:
                    sentences.append(current_sent)
                    labels.append(current_labels)
                    current_sent = []
                    current_labels = []
            else:
                parts = line.split('\t')
                if len(parts) >= 2:
                    current_sent.append(parts[0])
                    current_labels.append(parts[-1])
    
    if current_sent:
        sentences.append(current_sent)
        labels.append(current_labels)
    
    return sentences, labels

print("Loading test data...")
test_sents, test_labels = load_conll(TEST_FILE)
print(f"  Loaded {len(test_sents)} test sentences")
print()

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"  [OK] Tokenizer loaded")
print()

print("Loading base model (fp16 mode)...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    trust_remote_code=True,
    device_map="auto"
)
print(f"  [OK] Base model loaded")
print()

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()
print(f"  [OK] Adapter loaded")
print()

print("=" * 60)
print("TESTING MODEL")
print("=" * 60)
print()

def test_sample(sentence_tokens, true_labels, sample_idx):
    """Test a single sample"""
    text = ''.join(sentence_tokens)
    
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    input_ids = inputs['input_ids'].cuda()
    attention_mask = inputs['attention_mask'].cuda()
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=50,
            do_sample=False,
            temperature=0.1,
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print(f"Sample {sample_idx}:")
    print(f"  Input: {text[:100]}...")
    print(f"  True labels: {true_labels[:10]}...")
    print(f"  Generated: {generated_text[:150]}...")
    print()
    
    return generated_text

print("Testing first 5 samples...")
for i in range(min(5, len(test_sents))):
    test_sample(test_sents[i], test_labels[i], i)

print()
print("=" * 60)
print("ANALYSIS")
print("=" * 60)
print()
print("The model was trained as a CausalLM, which generates text.")
print("For NER tasks, we need to use a different approach:")
print("  1. Token Classification model (not CausalLM)")
print("  2. Or prompt-based NER extraction")
print()
print("Recommendation: Re-train with proper token classification setup")
print("  or use the model for prompt-based NER inference.")
print()
