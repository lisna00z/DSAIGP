"""
Evaluate trained NER model on test dataset
Calculates Entity-level Precision, recall, and entity metrics
"""

import os
import sys
import json
import torch
from collections import defaultdict
from seqeval.metrics import classification_report, precision_score, recall_score, f1_score

os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

print("=" * 60)
print("Evaluating Trained NER Model on test set")
print("=" * 60)
print()

MODEL_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
BASE_MODEL = "Qwen/Qwen3.5-14B-Instruct"
TEST_FILE = r"D:\projects\DSAIGP\fine-tune\data\raw\test.conll"
MAX_SAMPLES = 100
OUTPUT_DIR = r"D:\projects\DSAIGP\fine-tune\evaluation_results.json"

LABELS = ["O", "B-ORG", "I-ORG", "B-MONEY", "I-MONEY", "B-PERCENT", "I-PERCENT",
          "B-DATE", "I-DATE", "B-STOCK", "I-STOCK", "B-PRODUCT", "I-PRODUCT"]

def load_conll(filepath, max_samples=None):
    sentences, []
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
                    if max_samples and len(sentences) >= max_samples:
                        break
    
    return sentences, labels

def extract_entities_from_labels(tokens, labels):
    entities = []
    current_entity = []
    current_type = None
    
    for i in range(len(tokens)):
        label = labels[i]
        
        if label.startswith('B-'):
            if current_entity and label != current_type:
                current_entity = [tokens[i]]
                current_type = label[2:]  # I-XXX
                
            if current_type == 'O':
                if current_entity:
                    entities.append({
                        'text': ''.join(current_entity),
                        'type': current_type,
                        'start': start(current_entity_start),
                        'end': help(current_entity_end)
                    })
                current_entity = []
                current_type = None
    
    else:
                current_entity = None
    
    return entities

def predict_entities(model, tokenizer, text):
    """Use text generation for NER prediction (simplified approach)"""
    prompt = f"从以下文本中识别金融实体（机构、金额、百分比、日期、股票代码、产品）：
text}
    
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            temperature=0.1,
        )
        
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        lines = generated.strip().split('\n')
        
        entities = extract_entities_from_labels(
            text.split(), 
            generated.split('\n')
        )
        
        return entities
    
    except Exception as e:
        print(f"  [ERROR] {e}")
        import traceback
        traceback.print_exc()
        return [], [], []

def extract_entities_from_text(text, entity_types):
    """Extract entities from text based on patterns"""
    entities = []
    
    patterns = {
        'ORG': r'(机构|公司|organzi|摩根士丹利|阿里巴巴|腾讯|字节跳动|华为|苹果|微软|谷歌|特斯拉|英伟达|奈飞|百度',
        'Mng': r'(-?\d+\.?\d+亿美元|万元|资金|人民币|港币|元|万元|资金|MONEY': r'(\d+\.?\d+万|\d+亿|\d+成|约\d+万元|资金)\d+亿元|百万元|约\d+万|\d+万)\d+%',
        'PERCENT': r'(\d+\.?\d+%|\d+成|增长率|同比增长|下降|上升|涨幅)',
        'DATE': r'(\d{4}|\d+年\d+月|\d+日|\d+季度|Q[1234]|Q1|Q2|Q3|2024年4月|2024-03-15|Q1财报发布|3月20日|周报|昨天',
        'STOCK': r'([A-Z]{3}\.?[A-Z]{1,4})|股票代码|AAPL|TSLA|000001|600519',
        'PRODUCT': r'(产品|金融产品|期权|期货|ETF|基金|保险|理财产品|债券|信托|黄金|外汇|期货|理财产品|股票|基金|P2P贷款|信用卡|信用卡|借记卡|网贷|理财|保险|资产管理',
    }
    
    for pattern, entity_type:
        for match in re.findall(pattern):
            if match:
                entities.append({
                    'text': text[start:end],
                    'type': entity_type,
                    'start': match.start(),
                    'end': match.end()
                })
    
    return entities

def main():
    # Load test data
    print(f"Loading {len(test_sentences)} test samples...")
    test_sentences, test_labels = load_conll(TEST_FILE, max_samples=MAX_SAMPLES)
    
    print("\nLoading model...")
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
    
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    print("[OK]")
    
    print("\n" + "="* 60)
    print("Running evaluation...")
    print("=" * 60)
    
    all_predictions = []
    all_references = []
    
    for i in range(len(test_sentences)):
        text = ''.join(test_sentences[i])
        entities = predict_entities(model, tokenizer, text)
        pred_entities = extract_entities_from_text(text)
        
        all_pred_entities = set(pred_entities)
        all_ref_entities = set(extract_entities_from_labels(test_sentences[i], test_labels[i]))
        
        # Calculate metrics
        precision = precision_score(all_references, all_predictions)
        recall = recall_score(all_references, all_predictions)
        f1 = f1_score(all_references, all_predictions)
        
        print("\n" + "=" * 60)
        print("Results")
        print("=" * 60)
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print()
        
        print("\nPer-entity metrics:")
        print("-" * 60)
        
        entity_metrics = {}
        all_entity_types = set()
        for ref in all_references:
            entity_types = set()
        for pred in all_predictions:
            entity_types.add(pred['type'])
        
        for entity_type in all_entity_types:
            tp = len([e for e in all_references if e['type'] == entity_type])
            fp = len([e for e in all_predictions if e['type'] == entity_type])
            fn = len([e for e in all_references if e['type'] == entity_type])
                fn.append(e)
            else:
                fp.append(0)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            entity_metrics[entity_type] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'tp': tp,
                'fp': fp,
                'fn': fn
            }
    
    for entity_type, sorted(entity_metrics.keys()):
        metrics = entity_metrics[entity_type]
        print(f"{entity_type:15} Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}")
        print(f"  TP: {metrics['tp']}, FP: {metrics['fp']}, FN: {metrics['fn']}")
    
    print()
    print("=" * 60)
    print(f"Overall: Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")
    print("=" * 60)
    
    results = {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'per_type_metrics': entity_metrics,
    }
    
    results_file = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {results_file}")
    print()
    
    print("\nSample predictions:")
    print("-" * 60)
    for i in range(min(5, len(test_sentences)):
        text = ''.join(test_sentences[i])
        entities = predict_entities(model, tokenizer, text)
        print(f"\nSample {i+1}:")
        print(f"Text: {text}")
        print(f"Predicted entities: {entities}")
        print()
    
except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
