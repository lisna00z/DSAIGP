"""
Fast Financial NER retraining with Qwen2.5-14B + QLoRA (SFT style).

Why this script:
1. Avoids TokenClassification + 4bit compatibility issues on this environment.
2. Uses instruction-style supervised fine-tuning on the existing CoNLL data.
3. Produces quick, directly testable extraction behavior.
"""

import argparse
import json
import os
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_conll(path: str) -> Tuple[List[List[str]], List[List[str]]]:
    sentences: List[List[str]] = []
    labels: List[List[str]] = []
    cur_tokens: List[str] = []
    cur_labels: List[str] = []

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                if cur_tokens:
                    sentences.append(cur_tokens)
                    labels.append(cur_labels)
                    cur_tokens = []
                    cur_labels = []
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


def merge_entities(tokens: List[str], labels: List[str]) -> List[Dict[str, str]]:
    """
    Merge contiguous entity tokens for the same entity type.
    Dataset mostly has B-* tags, so we also merge repeated B-* blocks.
    """
    entities: List[Dict[str, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tag = labels[i]
        if not tag.startswith(("B-", "I-")):
            i += 1
            continue
        ent_type = tag.split("-", 1)[1]
        ent_tokens = [tokens[i]]
        j = i + 1
        while j < n:
            t = labels[j]
            if t == f"I-{ent_type}" or t == f"B-{ent_type}":
                ent_tokens.append(tokens[j])
                j += 1
                continue
            break
        entities.append({"text": "".join(ent_tokens), "type": ent_type})
        i = j
    return entities


def extract_entity_types(label_sequences: List[List[str]]) -> List[str]:
    types = set()
    for seq in label_sequences:
        for tag in seq:
            if tag.startswith(("B-", "I-")) and "-" in tag:
                types.add(tag.split("-", 1)[1])
    return sorted(types)


def build_sft_sample(tokens: List[str], labels: List[str], allowed_types: List[str]) -> Tuple[str, str]:
    text = "".join(tokens)
    entities = merge_entities(tokens, labels)
    type_str = ", ".join(allowed_types)
    prompt = (
        "你是命名实体识别助手。\n"
        f"请从给定文本中抽取实体，只允许以下类型：{type_str}。\n"
        "请严格输出 JSON 数组，元素格式为 {\"text\": \"实体\", \"type\": \"类型\"}，不要输出解释。\n"
        f"文本：{text}\n"
        "答案："
    )
    answer = json.dumps(entities, ensure_ascii=False)
    return prompt, answer


def extract_json_array(raw: str) -> List[Dict[str, str]]:
    m = re.search(r"\[.*\]", raw.strip(), flags=re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
    except Exception:
        return []
    return []


def normalize_entity_list(entities: List[Dict[str, str]], valid_types: List[str]) -> List[Tuple[str, str]]:
    out = []
    valid_type_map: Dict[str, str] = {t.lower(): t for t in valid_types}
    for e in entities:
        text = str(e.get("text", "")).strip()
        typ_raw = str(e.get("type", "")).strip()
        canon_type = valid_type_map.get(typ_raw.lower())
        if text and canon_type:
            out.append((text, canon_type))
    return out


class CausalSFTCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            length = len(f["input_ids"])
            pad_len = max_len - length
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append([1] * length + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast SFT retraining for financial NER")
    parser.add_argument(
        "--base-model",
        type=str,
        default=r"D:\hf_cache\hub\models--Qwen--Qwen2.5-14B-Instruct\snapshots\cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    )
    parser.add_argument("--train-file", type=str, default=r"D:\projects\DSAIGP\fine-tune\data\raw\train.conll")
    parser.add_argument("--dev-file", type=str, default=r"D:\projects\DSAIGP\fine-tune\data\raw\dev.conll")
    parser.add_argument("--test-file", type=str, default=r"D:\projects\DSAIGP\fine-tune\data\raw\test.conll")
    parser.add_argument("--output-dir", type=str, default=r"D:\projects\DSAIGP\fine-tune\models\qwen2.5-14b-qlora-sft-ner-fast")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-gen-samples", type=int, default=200)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print("Fast Retraining: Qwen2.5-14B + QLoRA + SFT NER")
    print("=" * 80)
    print(f"Base model: {args.base_model}")
    print(f"Output dir: {args.output_dir}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.train_batch_size} (grad_accum={args.grad_accum})")
    print(f"Max length: {args.max_length}")

    train_tokens, train_labels = load_conll(args.train_file)
    dev_tokens, dev_labels = load_conll(args.dev_file)
    test_tokens, test_labels = load_conll(args.test_file)

    if args.max_train_samples and args.max_train_samples > 0:
        train_tokens = train_tokens[: args.max_train_samples]
        train_labels = train_labels[: args.max_train_samples]

    all_label_sequences = train_labels + dev_labels + test_labels
    entity_types = extract_entity_types(all_label_sequences)
    if not entity_types:
        raise ValueError("No entity labels found in dataset. Expected B-/I- tags.")
    print(f"Detected entity types ({len(entity_types)}): {entity_types}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def make_dataset(tokens_list: List[List[str]], labels_list: List[List[str]]) -> Dataset:
        prompts = []
        answers = []
        for t, l in zip(tokens_list, labels_list):
            p, a = build_sft_sample(t, l, entity_types)
            prompts.append(p)
            answers.append(a)
        return Dataset.from_dict({"prompt": prompts, "answer": answers})

    train_ds = make_dataset(train_tokens, train_labels)
    dev_ds = make_dataset(dev_tokens, dev_labels)

    def preprocess(batch):
        all_input_ids = []
        all_labels = []
        for prompt, answer in zip(batch["prompt"], batch["answer"]):
            full_text = prompt + answer
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=True, truncation=True, max_length=args.max_length)["input_ids"]
            prompt_len = min(len(prompt_ids), len(full_ids))
            labels = full_ids.copy()
            for i in range(prompt_len):
                labels[i] = -100
            all_input_ids.append(full_ids)
            all_labels.append(labels)
        return {"input_ids": all_input_ids, "labels": all_labels}

    train_ds = train_ds.map(preprocess, batched=True, remove_columns=["prompt", "answer"])
    dev_ds = dev_ds.map(preprocess, batched=True, remove_columns=["prompt", "answer"])

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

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
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        report_to=[],
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=CausalSFTCollator(tokenizer),
    )

    train_result = trainer.train()
    dev_metrics = trainer.evaluate(eval_dataset=dev_ds)

    final_dir = os.path.join(args.output_dir, "final_model")
    os.makedirs(final_dir, exist_ok=True)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    # Quick generation-based evaluation on sampled test set
    sample_n = min(args.max_eval_gen_samples, len(test_tokens))
    rng = np.random.default_rng(args.seed)
    sample_indices = rng.choice(len(test_tokens), size=sample_n, replace=False)

    def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        return p, r, f1

    overall_tp = overall_fp = overall_fn = 0
    per_case = []

    model.eval()
    for idx in sample_indices:
        tokens = test_tokens[idx]
        labels = test_labels[idx]
        prompt, _ = build_sft_sample(tokens, labels, entity_types)
        gold = normalize_entity_list(merge_entities(tokens, labels), entity_types)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                top_p=1.0,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        pred = normalize_entity_list(extract_json_array(generated), entity_types)

        gs = set(gold)
        ps = set(pred)
        tp = len(gs & ps)
        fp = len(ps - gs)
        fn = len(gs - ps)
        overall_tp += tp
        overall_fp += fp
        overall_fn += fn
        per_case.append(
            {
                "idx": int(idx),
                "text": "".join(tokens),
                "gold": sorted(list(gs)),
                "pred": sorted(list(ps)),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    p, r, f1 = prf(overall_tp, overall_fp, overall_fn)
    gen_eval = {
        "sample_size": int(sample_n),
        "tp": int(overall_tp),
        "fp": int(overall_fp),
        "fn": int(overall_fn),
        "precision": p,
        "recall": r,
        "f1": f1,
    }

    summary = {
        "timestamp": datetime.now().isoformat(),
        "args": vars(args),
        "train_result": train_result.metrics,
        "dev_metrics": dev_metrics,
        "generation_eval": gen_eval,
        "generation_cases": per_case[:30],
    }

    summary_path = os.path.join(args.output_dir, "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("Training finished")
    print("=" * 80)
    print(f"Final model dir: {final_dir}")
    print(f"Metrics summary: {summary_path}")
    print(f"Dev loss: {dev_metrics.get('eval_loss', 'N/A')}")
    print(
        f"Generation Eval (sample={sample_n}) -> "
        f"P={p:.4f}, R={r:.4f}, F1={f1:.4f}, TP={overall_tp}, FP={overall_fp}, FN={overall_fn}"
    )


if __name__ == "__main__":
    main()
