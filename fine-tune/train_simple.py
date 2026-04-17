"""
Simplified Qwen3.5-27B LoRA Financial NER Trainer
Bypasses complex dependencies - runs training directly
"""

import os
import sys

# Set HuggingFace cache to D: drive (has more space)
os.environ['HF_HOME'] = r'D:\hf_cache'
os.environ['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
os.environ['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
import torch.nn as nn

print("=" * 60)
print("Qwen3.5-27B LoRA Financial NER Training")
print("=" * 60)
print()

# Configuration
MODEL_NAME = "Qwen/Qwen3.5-27B"
DATA_DIR = r"D:\projects\DSAIGP\fine-tune\data\raw"
OUTPUT_DIR = r"D:\projects\DSAIGP\fine-tune\models\qwen3.5-27b-lora-ner"
MAX_LENGTH = 512
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 2e-4

# NER Labels
LABELS = ["O", "B-ORG", "I-ORG", "B-MONEY", "I-MONEY", "B-PERCENT", "I-PERCENT",
          "B-DATE", "I-DATE", "B-STOCK", "I-STOCK", "B-PRODUCT", "I-PRODUCT"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

print(f"Configuration:")
print(f"  Model: {MODEL_NAME}")
print(f"  Data: {DATA_DIR}")
print(f"  Output: {OUTPUT_DIR}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Epochs: {EPOCHS}")
print(f"  Learning Rate: {LEARNING_RATE}")
print(f"  Max Length: {MAX_LENGTH}")
print()

# Check data
print("Checking data files...")
train_file = os.path.join(DATA_DIR, "train.conll")
dev_file = os.path.join(DATA_DIR, "dev.conll")
test_file = os.path.join(DATA_DIR, "test.conll")

for f in [train_file, dev_file, test_file]:
    if os.path.exists(f):
        print(f"  [OK] {os.path.basename(f)}")
    else:
        print(f"  [MISSING] {os.path.basename(f)} NOT FOUND")
        sys.exit(1)

print()

# Load tokenizer
print("Loading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"  [OK] Tokenizer loaded (vocab size: {len(tokenizer)})")
except Exception as e:
    print(f"  [FAIL] Failed to load tokenizer: {e}")
    sys.exit(1)

print()

# Load model
print("Loading model...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    print(f"  [OK] Model loaded")
except Exception as e:
    print(f"  [FAIL] Failed to load model: {e}")
    sys.exit(1)

print()

# Add NER classification head
print("Adding NER classification head...")
class NERHead(nn.Module):
    def __init__(self, hidden_size, num_labels):
        super().__init__()
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, hidden_states):
        return self.classifier(hidden_states)

ner_head = NERHead(model.config.hidden_size, len(LABELS))
print(f"  [OK] NER head added (hidden_size={model.config.hidden_size}, num_labels={len(LABELS)})")

print()

# Apply LoRA
print("Applying LoRA...")
try:
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    print(f"  [OK] LoRA applied")
except Exception as e:
    print(f"  [FAIL] Failed to apply LoRA: {e}")
    sys.exit(1)

print()

# Load data
print("Loading data...")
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

train_sents, train_labels = load_conll(train_file)
dev_sents, dev_labels = load_conll(dev_file)
test_sents, test_labels = load_conll(test_file)

print(f"  Train: {len(train_sents)} sentences")
print(f"  Dev: {len(dev_sents)} sentences")
print(f"  Test: {len(test_sents)} sentences")
print()

# Prepare datasets
print("Preparing datasets...")
class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, sentences, labels, tokenizer, max_length):
        self.sentences = sentences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        # Join sentence
        text = ''.join(self.sentences[idx])
        labels = self.labels[idx]

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Convert labels to IDs
        label_ids = [LABEL2ID.get(l, 0) for l in labels]
        # Pad to max_length
        if len(label_ids) < self.max_length:
            label_ids += [0] * (self.max_length - len(label_ids))
        else:
            label_ids = label_ids[:self.max_length]

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label_ids, dtype=torch.long)
        }

train_dataset = SimpleDataset(train_sents, train_labels, tokenizer, MAX_LENGTH)
dev_dataset = SimpleDataset(dev_sents, dev_labels, tokenizer, MAX_LENGTH)
test_dataset = SimpleDataset(test_sents, test_labels, tokenizer, MAX_LENGTH)

print(f"  [OK] Datasets prepared")
print()

# Training arguments
print("Setting up training...")
os.makedirs(OUTPUT_DIR, exist_ok=True)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE * 2,
    learning_rate=LEARNING_RATE,
    warmup_ratio=0.03,
    weight_decay=0.01,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_total_limit=2,
    fp16=True,
    dataloader_num_workers=0,
    remove_unused_columns=False,
)

print(f"  [OK] Training arguments set")
print()

# Create trainer
print("Creating trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
)

print(f"  [OK] Trainer created")
print()

# Start training
print("=" * 60)
print("STARTING TRAINING")
print("=" * 60)
print()
print("This will take 1-3 hours...")
print("Monitor progress in: models/qwen3.5-27b-lora-ner/logs/")
print()

try:
    trainer.train()
    print()
    print("=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print()

    # Save model
    print("Saving model...")
    model.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))
    print(f"  [OK] Model saved to {OUTPUT_DIR}/final_model")
    print()

    print("=" * 60)
    print("ALL DONE!")
    print("=" * 60)
    print(f"Model location: {OUTPUT_DIR}/final_model")
    print()

except Exception as e:
    print()
    print("=" * 60)
    print("TRAINING FAILED!")
    print("=" * 60)
    print(f"Error: {e}")
    print()
    import traceback
    traceback.print_exc()
    sys.exit(1)
