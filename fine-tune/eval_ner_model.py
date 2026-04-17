"""
Comprehensive evaluation of trained NER model
- Load model
- Make predictions on test samples
- Extract entities
"""
import os
import sys
import json
import torch
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import re

os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

print("=" * 60)
print("NER Model Evaluation")
print("=" * 60)

MODEL_PATH = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-14b-4bit-lora-ner\final_model"
BASE_MODEL = "Qwen/Qwen3.5-14B-Instruct"
TEST_FILE = r"D:\projects\DSAIGP\fine-tune\data\raw\test.conll"
MAX_SAMPLES = 20  # Test on 20 samples

LABELS = ["O", "B-ORG", "I-ORG", "B-MONEY", "I-MONEY", "B-PERCENT", "I-PERCENT",
          "B-DATE", "I-DATE", "B-STOCK", "I-STOCK", "B-PRODUCT", "I-PRODUCT"]

def load_conll(filepath):
    """Load CoNLL format data"""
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
    
    return sentences, labels

def extract_entities(text, labels):
    """Extract entities from predicted labels"""
    entities = []
    current_entity = None
    
    for i, label in enumerate(labels):
        if label.startswith('B-'):
            if current_entity:
                entities.append(current_entity)
            current_entity = {'type': label[2:], 'start': i, 'end': i}
        elif label == 'O':
            if current_entity:
                entities.append(current_entity)
                        current_entity = None
                else:
                    if current_entity:
                        current_entity['end'] = i
    
    return entities

def simple_ner_inference(model, tokenizer, text):
    """Simple NER inference using prompt"""
    prompt = f"""Extract named entities from the following financial text. Return the JSON list of entities with their text, type, start, end positions.

Text: {text}

Entities:
"""
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            temperature=0.1
        )
    
    generated_text = tokenizer.decode(outputs[1], skip_special_tokens=True)
    return generated_text

print(f"Model path: {MODEL_PATH}")
print(f"Base model: {BASE_MODEL}")
print(f"Test file: {TEST_FILE}")
print(f"Max samples: {MAX_SAMPLES}")
print()

# Check if test file exists
if not os.path.exists(TEST_FILE):
    print(f"Test file not found: {TEST_FILE}")
    exit(1)

# Load test data
print("\nLoading test data...")
test_sentences, test_labels = load_conll(TEST_FILE, max_samples=MAX_SAMPLES)
print(f"Loaded {len(test_sentences)} test sentences")

# Load model
print("\nLoading model...")
try:
    print("  Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print("  [OK] Tokenizer loaded")
    
    print("  Loading base model...")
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
    print("  [OK] Base model loaded")
    
    print("  Loading LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    print("  [OK] LoRA adapters loaded")
    
except Exception as e:
    print(f"\nFailed to load model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Run predictions
print("\n" + "="* 60)
print("Running predictions...")
print("=" * 60)

all_predictions = []
all_true_entities = []
all_pred_entities = []

for i, range(len(test_sentences)):
    text = ''.join(test_sentences[i])
    labels = test_labels[i]
    
    print(f"\n[{i+1}/{len(test_sentences)}] Processing...")
    
    try:
        result = simple_ner_inference(model, tokenizer, text)
        
        # Extract entities from prediction
        pred_entity_labels = []
        lines = result.split('\n')
        for line in lines:
            if line.strip().startswith('{"') and line.strip().endswith('}'):
                try:
                    entity_data = json.loads(line)
                    pred_entities.append({
                        'text': entity_data.get('text', ''),
                        'type': entity_data.get('type', ''),
                        'start': entity_data.get('start', 0),
                        'end': entity_data.get('end', 0)
                    })
                except:
                    pass
        
        # Extract true entities from ground truth
        true_entity_labels = labels
        true_entities_list = extract_entities(text, true_entity_labels)
        all_true_entities.append(true_entities_list)
        all_predictions.append(pred_entity_labels)
        
        print(f"  Predicted entities: {pred_entities}")
        print(f"  True entities: {true_entities_list}")
        
    except Exception as e:
        print(f"  Error: {e}")
        continue

# Calculate metrics
print("\n" + "="* 60)
print("Calculating metrics...")
print("=" * 60)

total_tp = 0
total_fp = 0
total_fn = 0

for pred, pred_entities in enumerate(all_predictions):
    tp = len(pred)
    fp = len([p for p in pred if p not in all_true_entities[all_predictions.index(pred)]])
    fn = len([t for t in all_true_entities if t not in all_predictions])
    total_tp += tp
    total_fp += fp
    total_fn += fn

precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

avg_precision = precision / len(all_predictions)
avg_recall = recall / len(all_predictions)
avg_f1 = f1_score / len(all_predictions)

print(f"\nResults:")
print(f"  Total predictions: {total_tp}")
print(f"  True positives: {total_fp}")
print(f"  False positives: {total_fp}")
print(f"  False negatives: {total_fn}")
print(f"  Precision: {avg_precision:.2%}")
print(f"  Recall: {avg_recall:.2%}")
print(f"  F1 Score: {avg_f1:.2%}")

# Save results
results = {
    'total_predictions': total_tp,
    'true_positives': total_fp,
    'false_positives': total_fp,
    'false_negatives': total_fn,
    'precision': avg_precision,
    'recall': avg_recall,
    'f1_score': avg_f1,
    'total_samples': len(test_sentences)
}

results_file = os.path.join(MODEL_PATH, '..', 'evaluation_results.json')
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to: {results_file}")

print("\n" + "="* 60)
print("Evaluation complete!")
print("=" * 60)
