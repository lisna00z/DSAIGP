"""
Fast retraining for Financial NER with Qwen2.5-14B + QLoRA (Token Classification).

This script is designed for quick, stable re-training on the existing CoNLL data.
It uses:
1. Qwen2.5-14B-Instruct base model
2. 4-bit quantization (NF4)
3. LoRA adapters on attention projections
4. Token classification objective (instead of CausalLM generation objective)
"""

import argparse
import json
import os
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_conll_data(path: str) -> Tuple[List[List[str]], List[List[str]]]:
    sentences: List[List[str]] = []
    labels: List[List[str]] = []
    cur_tokens: List[str] = []
    cur_labels: List[str] = []

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                if cur_tokens:
                    sentences.append(cur_tokens)
                    labels.append(cur_labels)
                    cur_tokens, cur_labels = [], []
                continue

            parts = line.split("\t")
            if len(parts) < 2:
                continue
            cur_tokens.append(parts[0])
            cur_labels.append(parts[-1])

    if cur_tokens:
        sentences.append(cur_tokens)
        labels.append(cur_labels)

    return sentences, labels


def build_label_mappings(all_labels: List[List[str]]) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    counter = Counter()
    for seq in all_labels:
        counter.update(seq)

    unique = sorted(counter.keys())
    if "O" in unique:
        unique.remove("O")
        unique = ["O"] + unique

    label2id = {l: i for i, l in enumerate(unique)}
    id2label = {i: l for l, i in label2id.items()}
    return unique, label2id, id2label


def to_dataset(tokens: List[List[str]], labels: List[List[str]]) -> Dataset:
    return Dataset.from_dict({"tokens": tokens, "labels": labels})


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Token Classification retraining with QLoRA")
    parser.add_argument(
        "--base-model",
        type=str,
        default=r"D:\hf_cache\hub\models--Qwen--Qwen2.5-14B-Instruct\snapshots\cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    )
    parser.add_argument("--train-file", type=str, default=r"D:\projects\DSAIGP\fine-tune\data\raw\train.conll")
    parser.add_argument("--dev-file", type=str, default=r"D:\projects\DSAIGP\fine-tune\data\raw\dev.conll")
    parser.add_argument("--test-file", type=str, default=r"D:\projects\DSAIGP\fine-tune\data\raw\test.conll")
    parser.add_argument("--output-dir", type=str, default=r"D:\projects\DSAIGP\fine-tune\models\qwen2.5-14b-qlora-tokencls-fast")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--max-train-samples", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    print("=" * 80)
    print("Fast Retraining: Qwen2.5-14B + QLoRA + TokenClassification")
    print("=" * 80)
    print(f"Base model: {args.base_model}")
    print(f"Output dir: {args.output_dir}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.train_batch_size} (grad_accum={args.grad_accum})")
    print(f"Max length: {args.max_length}")
    print(f"Learning rate: {args.learning_rate}")

    train_tokens, train_labels = load_conll_data(args.train_file)
    dev_tokens, dev_labels = load_conll_data(args.dev_file)
    test_tokens, test_labels = load_conll_data(args.test_file)

    if args.max_train_samples and args.max_train_samples > 0:
        train_tokens = train_tokens[: args.max_train_samples]
        train_labels = train_labels[: args.max_train_samples]

    all_label_sequences = train_labels + dev_labels + test_labels
    label_list, label2id, id2label = build_label_mappings(all_label_sequences)
    print(f"Labels ({len(label_list)}): {label_list}")
    print(f"Train/Dev/Test: {len(train_tokens)}/{len(dev_tokens)}/{len(test_tokens)}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = to_dataset(train_tokens, train_labels)
    dev_ds = to_dataset(dev_tokens, dev_labels)
    test_ds = to_dataset(test_tokens, test_labels)

    def tokenize_and_align_labels(batch: Dict[str, List[List[str]]]) -> Dict[str, List[List[int]]]:
        tokenized = tokenizer(
            batch["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=args.max_length,
        )

        aligned_labels: List[List[int]] = []
        for i, word_labels in enumerate(batch["labels"]):
            word_ids = tokenized.word_ids(batch_index=i)
            prev_word_id = None
            label_ids: List[int] = []
            for word_id in word_ids:
                if word_id is None:
                    label_ids.append(-100)
                elif word_id != prev_word_id:
                    label_ids.append(label2id[word_labels[word_id]])
                else:
                    label = word_labels[word_id]
                    if label.startswith("B-"):
                        i_label = f"I-{label[2:]}"
                        label_ids.append(label2id.get(i_label, label2id[label]))
                    else:
                        label_ids.append(label2id[label])
                prev_word_id = word_id
            aligned_labels.append(label_ids)

        tokenized["labels"] = aligned_labels
        return tokenized

    train_ds = train_ds.map(tokenize_and_align_labels, batched=True, remove_columns=["tokens", "labels"])
    dev_ds = dev_ds.map(tokenize_and_align_labels, batched=True, remove_columns=["tokens", "labels"])
    test_ds = test_ds.map(tokenize_and_align_labels, batched=True, remove_columns=["tokens", "labels"])

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="auto",
        local_files_only=args.local_files_only,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        task_type=TaskType.TOKEN_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        modules_to_save=["classifier"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer, pad_to_multiple_of=8)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        true_preds = []
        true_labels = []
        for pred_seq, label_seq in zip(preds, labels):
            cur_preds = []
            cur_labels = []
            for p, l in zip(pred_seq, label_seq):
                if l == -100:
                    continue
                cur_preds.append(id2label[int(p)])
                cur_labels.append(id2label[int(l)])
            true_preds.append(cur_preds)
            true_labels.append(cur_labels)

        return {
            "precision": precision_score(true_labels, true_preds),
            "recall": recall_score(true_labels, true_preds),
            "f1": f1_score(true_labels, true_preds),
        }

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=0.03,
        weight_decay=0.01,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        logging_steps=20,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        report_to=[],
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    train_result = trainer.train()
    dev_metrics = trainer.evaluate(eval_dataset=dev_ds)
    test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")

    final_dir = os.path.join(args.output_dir, "final_model")
    os.makedirs(final_dir, exist_ok=True)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    metrics = {
        "timestamp": datetime.now().isoformat(),
        "train_samples": len(train_tokens),
        "dev_samples": len(dev_tokens),
        "test_samples": len(test_tokens),
        "labels": label_list,
        "args": vars(args),
        "train_result": train_result.metrics,
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
    }

    metrics_path = os.path.join(args.output_dir, "metrics_summary.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("Training finished")
    print("=" * 80)
    print(f"Final model dir: {final_dir}")
    print(f"Metrics file: {metrics_path}")
    print(f"Dev F1: {dev_metrics.get('eval_f1', 'N/A')}")
    print(f"Test F1: {test_metrics.get('test_f1', 'N/A')}")


if __name__ == "__main__":
    main()
