"""
Prompt-based NER Extraction Demo
Demonstrates how to use the fine-tuned Qwen model for NER tasks
"""

import os
os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'

import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

print("=" * 60)
print("Prompt-Based NER Extraction Demo")
print("=" * 60)
print()

MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"
ADAPTER_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"

print("This script demonstrates how to use the fine-tuned model")
print("for Named Entity Recognition using prompt-based extraction.")
print()

def create_ner_prompt(text):
    """Create a prompt for NER extraction"""
    prompt = f"""请从以下金融文本中识别并提取命名实体。

文本: {text}

请识别以下类型的实体:
- ORG (机构/公司)
- MONEY (金额)
- PERCENT (百分比)
- DATE (日期)
- STOCK (股票代码)
- PRODUCT (产品)

请按以下格式输出，每行一个实体:
实体文本 | 实体类型

提取的实体:"""
    return prompt

def extract_entities_simple(text):
    """Simple rule-based entity extraction for comparison"""
    import re
    entities = []
    
    # Money pattern
    money_pattern = r'(\d+(?:\.\d+)?(?:万|亿)?(?:元|美元|港币|欧元))'
    for match in re.finditer(money_pattern, text):
        entities.append((match.group(1), 'MONEY'))
    
    # Percent pattern
    percent_pattern = r'(\d+(?:\.\d+)?%)'
    for match in re.finditer(percent_pattern, text):
        entities.append((match.group(1), 'PERCENT'))
    
    # Date pattern
    date_pattern = r'(\d{4}年\d{1,2}月\d{1,2}日|\d{4}-\d{2}-\d{2}|\d{4}年\d{1,2}月)'
    for match in re.finditer(date_pattern, text):
        entities.append((match.group(1), 'DATE'))
    
    return entities

# Test samples
test_samples = [
    "苹果公司今天发布了2026年第一季度的财报，收入达到1234.5亿元，同比增长了15.3%。",
    "阿里巴巴集团宣布将在纽约证券交易所上市，股票代码BABA，融资规模约为250亿美元。",
    "腾讯控股有限公司2025年净利润增长8.5%，达到人民币1500亿元。",
    "中国平安保险集团收购了汇丰银行10%的股份，交易金额为500亿港元。",
]

print("Test Samples:")
print("-" * 60)
for i, sample in enumerate(test_samples, 1):
    print(f"\n{i}. {sample}")
    
    # Rule-based extraction
    entities = extract_entities_simple(sample)
    if entities:
        print("   Rule-based extraction:")
        for entity_text, entity_type in entities:
            print(f"     - {entity_text} ({entity_type})")

print()
print("=" * 60)
print("Note:")
print("=" * 60)
print()
print("To use the fine-tuned model for NER:")
print()
print("1. Load the model with LoRA adapters:")
print("   base_model = AutoModelForCausalLM.from_pretrained(...)")
print("   model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)")
print()
print("2. Create a prompt asking the model to extract entities:")
print("   prompt = create_ner_prompt(text)")
print()
print("3. Generate the response:")
print("   response = model.generate(**tokenizer(prompt, return_tensors='pt'))")
print()
print("4. Parse the response to extract entities")
print()
print("Alternative approach (recommended for production):")
print("  - Retrain with token classification architecture")
print("  - Use AutoModelForTokenClassification instead of CausalLM")
print("  - This provides direct token-level predictions")
print()

# Save the prompts for manual testing
print("Saving prompts for manual testing...")
with open(r"D:\projects\DSAIGP\fine-tune\ner_prompts.txt", 'w', encoding='utf-8') as f:
    for i, sample in enumerate(test_samples, 1):
        prompt = create_ner_prompt(sample)
        f.write(f"=== Sample {i} ===\n")
        f.write(f"Text: {sample}\n\n")
        f.write("Prompt:\n")
        f.write(prompt)
        f.write("\n\n")
        f.write("=" * 60 + "\n\n")

print("  [OK] Prompts saved to: D:\\projects\\DSAIGP\\fine-tune\\ner_prompts.txt")
print()
print("=" * 60)
print("Demo completed!")
print("=" * 60)
