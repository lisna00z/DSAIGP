"""
Comprehensive evaluation + system test for Bank NER SFT model.

This version focuses on three practical concerns:
1) Lower online latency through shorter, stricter generation and chat-template prompting.
2) Better F1 through robust parsing/normalization and optional lexicon recall boost.
3) Better text stability on Windows through UTF-8 stdio + mojibake repair heuristics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ----------------------------
# Environment / text utilities
# ----------------------------

_MOJIBAKE_HINTS = (
    "锛",
    "銆",
    "鈥",
    "鏈",
    "鍙",
    "鎬",
    "璇",
    "浠",
    "鎷",
    "闄",
    "Ã",
    "Â",
)


def configure_stdio_utf8() -> None:
    """Force UTF-8 stdout/stderr on Windows terminals when supported."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _cjk_count(text: str) -> int:
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def _mojibake_penalty(text: str) -> int:
    return sum(text.count(h) for h in _MOJIBAKE_HINTS)


def _looks_mojibake(text: str) -> bool:
    if not text:
        return False
    if "\ufffd" in text:
        return True
    return _mojibake_penalty(text) >= 2


def _best_text_candidate(candidates: Sequence[str], original_len: int) -> str:
    def score(s: str) -> Tuple[int, int, int]:
        # more CJK chars is better; fewer mojibake hints is better; closer length is better
        return (
            _cjk_count(s),
            -_mojibake_penalty(s),
            -abs(len(s) - original_len),
        )

    return max(candidates, key=score)


def maybe_repair_text(text: str, enabled: bool = True) -> str:
    if not enabled or not text or not _looks_mojibake(text):
        return text

    candidates = [text]
    # Common reverse paths for mojibake text
    for src in ("latin1", "cp1252", "gbk", "gb18030"):
        try:
            candidates.append(text.encode(src, errors="ignore").decode("utf-8", errors="ignore"))
        except Exception:
            continue

    best = _best_text_candidate(candidates, len(text))
    # Avoid replacing with empty/degenerate strings
    if best and _cjk_count(best) >= _cjk_count(text):
        return best
    return text


def normalize_text_for_match(text: str, repair_text: bool = True) -> str:
    text = maybe_repair_text(text, enabled=repair_text)
    text = unicodedata.normalize("NFKC", text)
    text = text.strip().strip('"\'`[]{}()<>')
    text = re.sub(r"\s+", "", text)
    return text


def read_text_with_fallback(path: str) -> str:
    encodings = ("utf-8", "utf-8-sig", "gb18030", "gbk")
    last_err: Exception | None = None
    for enc in encodings:
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError as e:
            last_err = e
            continue
    if last_err is not None:
        raise last_err
    raise RuntimeError(f"Unable to read file: {path}")


# ----------------------------
# Core data/model logic
# ----------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_conll(path: str, repair_text: bool = True) -> Tuple[List[List[str]], List[List[str]]]:
    sentences: List[List[str]] = []
    labels: List[List[str]] = []
    cur_tokens: List[str] = []
    cur_labels: List[str] = []

    raw = read_text_with_fallback(path)
    for raw_line in raw.splitlines():
        line = raw_line.strip()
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

        token = maybe_repair_text(parts[0], enabled=repair_text)
        label = parts[-1].strip()
        cur_tokens.append(token)
        cur_labels.append(label)

    if cur_tokens:
        sentences.append(cur_tokens)
        labels.append(cur_labels)

    return sentences, labels


def extract_entity_types(label_sequences: List[List[str]]) -> List[str]:
    types = set()
    for seq in label_sequences:
        for tag in seq:
            if tag.startswith(("B-", "I-")) and "-" in tag:
                types.add(tag.split("-", 1)[1])
    return sorted(types)


def merge_entities(tokens: List[str], labels: List[str]) -> List[Dict[str, str]]:
    """
    Merge contiguous entity tokens for the same type.
    Keeps compatibility with datasets where repeated B- tags are used on adjacent chars.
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


def build_entity_lexicon(train_file: str, repair_text: bool = True) -> Counter:
    train_tokens, train_labels = load_conll(train_file, repair_text=repair_text)
    counter = Counter()
    for tokens, labels in zip(train_tokens, train_labels):
        ents = merge_entities(tokens, labels)
        for e in ents:
            counter[(e["text"], e["type"])] += 1
    return counter


def build_prompt(text: str, allowed_types: List[str]) -> str:
    type_str = ", ".join(allowed_types)
    return (
        "请做命名实体识别，只提取文本中真实出现的实体。\n"
        f"实体类型仅限：{type_str}。\n"
        "请严格输出 JSON 数组，每项格式为 {\"text\":\"实体\",\"type\":\"类型\"}。\n"
        "如果没有实体，请输出 []。不要输出额外解释。\n"
        f"文本：{text}"
    )


def _try_json_arrays(raw: str) -> Tuple[bool, List[Dict[str, str]]]:
    cleaned = raw.replace("```json", "").replace("```", "").strip()

    # 1) direct parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, list):
            return True, [x for x in obj if isinstance(x, dict)]
    except Exception:
        pass

    # 2) shortest bracketed arrays first
    candidates = re.findall(r"\[[\s\S]*?\]", cleaned)
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, list):
                return True, [x for x in obj if isinstance(x, dict)]
        except Exception:
            continue

    # 3) relaxed json: single quotes + trailing commas
    for c in candidates:
        relaxed = c.replace("'", '"')
        relaxed = re.sub(r",\s*([}\]])", r"\1", relaxed)
        try:
            obj = json.loads(relaxed)
            if isinstance(obj, list):
                return True, [x for x in obj if isinstance(x, dict)]
        except Exception:
            continue

    # 4) fallback lines: text | type
    line_entities: List[Dict[str, str]] = []
    for line in cleaned.splitlines():
        line = line.strip()
        if not line or "|" not in line:
            continue
        left, right = line.split("|", 1)
        ent_text = left.strip().strip("-• ")
        ent_type = right.strip()
        if ent_text and ent_type:
            line_entities.append({"text": ent_text, "type": ent_type})
    if line_entities:
        return False, line_entities

    return False, []


def normalize_entity_list(
    entities: List[Dict[str, str]],
    valid_types: List[str],
    repair_text: bool = True,
) -> Tuple[List[Tuple[str, str]], int]:
    valid_type_map = {t.lower(): t for t in valid_types}
    normalized: List[Tuple[str, str]] = []
    invalid_type_count = 0
    seen = set()

    for e in entities:
        raw_text = str(e.get("text", ""))
        raw_type = str(e.get("type", ""))

        text = normalize_text_for_match(raw_text, repair_text=repair_text)
        typ_raw = normalize_text_for_match(raw_type, repair_text=repair_text)
        canon = valid_type_map.get(typ_raw.lower())

        if text and canon:
            item = (text, canon)
            if item not in seen:
                normalized.append(item)
                seen.add(item)
        elif text:
            invalid_type_count += 1

    return normalized, invalid_type_count


def filter_entities_by_lexicon(
    entities: List[Tuple[str, str]],
    lexicon_counter: Counter,
    min_freq_by_type: Dict[str, int],
    adj_min_length: int,
) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for text, typ in entities:
        if typ == "COMMENTS_ADJ" and len(text) < adj_min_length:
            continue

        need = int(min_freq_by_type.get(typ, 1))
        if need <= 1:
            out.append((text, typ))
            continue

        if lexicon_counter.get((text, typ), 0) >= need:
            out.append((text, typ))

    return out


def build_lexicon_by_type(lexicon_counter: Counter) -> Dict[str, List[Tuple[str, int]]]:
    by_type: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for (text, typ), freq in lexicon_counter.items():
        by_type[typ].append((text, int(freq)))

    for typ in by_type:
        by_type[typ].sort(key=lambda x: x[1], reverse=True)

    return by_type


def boost_entities_by_lexicon(
    text: str,
    entities: List[Tuple[str, str]],
    lexicon_by_type: Dict[str, List[Tuple[str, int]]],
    min_freq_by_type: Dict[str, int],
    boost_enabled: bool,
    boost_max_per_type: int = 2,
) -> List[Tuple[str, str]]:
    if not boost_enabled:
        return entities

    out = list(entities)
    existing = set(out)

    # Only boost stable types by default (avoid adjective over-trigger)
    preferred_types = ("BANK", "PRODUCT", "COMMENTS_N")

    for typ in preferred_types:
        cands = lexicon_by_type.get(typ, [])
        if not cands:
            continue

        added = 0
        min_freq = max(int(min_freq_by_type.get(typ, 1)), 2)
        for cand_text, freq in cands:
            if freq < min_freq:
                break
            if len(cand_text) < 2:
                continue
            if cand_text in text and (cand_text, typ) not in existing:
                out.append((cand_text, typ))
                existing.add((cand_text, typ))
                added += 1
                if added >= boost_max_per_type:
                    break

    return out


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f1


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def _prepare_model_inputs(tokenizer, prompt: str, use_chat_template: bool, device):
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": "你是一个严谨的金融文本实体抽取助手。只输出 JSON。"},
            {"role": "user", "content": prompt},
        ]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        rendered = prompt

    inputs = tokenizer(rendered, return_tensors="pt")
    return {k: v.to(device) for k, v in inputs.items()}


def run_inference(
    model,
    tokenizer,
    text: str,
    allowed_types: List[str],
    max_new_tokens: int,
    lexicon_counter: Counter,
    lexicon_by_type: Dict[str, List[Tuple[str, int]]],
    min_freq_by_type: Dict[str, int],
    adj_min_length: int,
    repair_text: bool,
    use_chat_template: bool,
    boost_enabled: bool,
) -> Dict:
    text = maybe_repair_text(text, enabled=repair_text)
    prompt = build_prompt(text, allowed_types)
    inputs = _prepare_model_inputs(
        tokenizer=tokenizer,
        prompt=prompt,
        use_chat_template=use_chat_template,
        device=model.device,
    )

    # Adaptive cap: short texts do not need large generation windows
    adaptive_cap = min(max_new_tokens, max(28, min(64, 20 + len(text) // 8)))

    eos_ids = [tokenizer.eos_token_id]
    rb = tokenizer.convert_tokens_to_ids("]")
    if isinstance(rb, int) and rb >= 0:
        eos_ids.append(rb)
    eos_ids = list(dict.fromkeys([x for x in eos_ids if x is not None]))

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=adaptive_cap,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
            pad_token_id=tokenizer.eos_token_id,
        )
    latency_s = time.perf_counter() - t0

    completion = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1] :],
        skip_special_tokens=True,
    ).strip()

    # If there is trailing content after first JSON array, keep only the first array segment
    m = re.search(r"\[[\s\S]*?\]", completion)
    if m:
        completion_for_parse = m.group(0)
    else:
        completion_for_parse = completion

    parse_ok, raw_entities = _try_json_arrays(completion_for_parse)
    pred_entities, invalid_types = normalize_entity_list(
        raw_entities,
        allowed_types,
        repair_text=repair_text,
    )

    pred_entities = filter_entities_by_lexicon(
        entities=pred_entities,
        lexicon_counter=lexicon_counter,
        min_freq_by_type=min_freq_by_type,
        adj_min_length=adj_min_length,
    )
    pred_entities = boost_entities_by_lexicon(
        text=text,
        entities=pred_entities,
        lexicon_by_type=lexicon_by_type,
        min_freq_by_type=min_freq_by_type,
        boost_enabled=boost_enabled,
    )

    return {
        "prompt": prompt,
        "completion": completion,
        "parse_ok": parse_ok,
        "raw_entities": raw_entities,
        "pred_entities": pred_entities,
        "invalid_type_count": invalid_types,
        "latency_s": latency_s,
    }


def evaluate_dataset(
    model,
    tokenizer,
    test_tokens: List[List[str]],
    test_labels: List[List[str]],
    entity_types: List[str],
    max_new_tokens: int,
    max_samples: int,
    seed: int,
    lexicon_counter: Counter,
    lexicon_by_type: Dict[str, List[Tuple[str, int]]],
    min_freq_by_type: Dict[str, int],
    adj_min_length: int,
    repair_text: bool,
    use_chat_template: bool,
    boost_enabled: bool,
) -> Dict:
    total = len(test_tokens)
    if max_samples > 0 and max_samples < total:
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(total, size=max_samples, replace=False).tolist())
    else:
        indices = list(range(total))

    overall_tp = overall_fp = overall_fn = 0
    per_type = {t: {"tp": 0, "fp": 0, "fn": 0} for t in entity_types}
    latencies: List[float] = []
    parse_ok_count = 0
    invalid_type_count = 0
    non_empty_count = 0
    cases = []

    n = len(indices)
    for k, idx in enumerate(indices, start=1):
        tokens = [maybe_repair_text(t, enabled=repair_text) for t in test_tokens[idx]]
        labels = test_labels[idx]
        text = "".join(tokens)

        gold = set(
            normalize_entity_list(
                merge_entities(tokens, labels),
                entity_types,
                repair_text=repair_text,
            )[0]
        )

        out = run_inference(
            model=model,
            tokenizer=tokenizer,
            text=text,
            allowed_types=entity_types,
            max_new_tokens=max_new_tokens,
            lexicon_counter=lexicon_counter,
            lexicon_by_type=lexicon_by_type,
            min_freq_by_type=min_freq_by_type,
            adj_min_length=adj_min_length,
            repair_text=repair_text,
            use_chat_template=use_chat_template,
            boost_enabled=boost_enabled,
        )
        pred = set(out["pred_entities"])

        tp_set = gold & pred
        fp_set = pred - gold
        fn_set = gold - pred

        tp = len(tp_set)
        fp = len(fp_set)
        fn = len(fn_set)
        overall_tp += tp
        overall_fp += fp
        overall_fn += fn

        for _, t in tp_set:
            per_type[t]["tp"] += 1
        for _, t in fp_set:
            per_type[t]["fp"] += 1
        for _, t in fn_set:
            per_type[t]["fn"] += 1

        latencies.append(out["latency_s"])
        parse_ok_count += int(out["parse_ok"])
        invalid_type_count += int(out["invalid_type_count"])
        if len(pred) > 0:
            non_empty_count += 1

        if len(cases) < 30:
            cases.append(
                {
                    "idx": int(idx),
                    "text": text,
                    "gold": sorted(list(gold)),
                    "pred": sorted(list(pred)),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "parse_ok": out["parse_ok"],
                    "latency_s": round(out["latency_s"], 4),
                }
            )

        if k % 20 == 0 or k == n:
            p, r, f1 = prf(overall_tp, overall_fp, overall_fn)
            print(
                f"[Eval {k}/{n}] P={p:.4f} R={r:.4f} F1={f1:.4f} "
                f"parse_ok={parse_ok_count/k:.3f} avg_latency={statistics.mean(latencies):.2f}s"
            )

    p, r, f1 = prf(overall_tp, overall_fp, overall_fn)

    per_type_metrics = {}
    for t, v in per_type.items():
        tp, fp, fn = v["tp"], v["fp"], v["fn"]
        pt, rt, ft = prf(tp, fp, fn)
        per_type_metrics[t] = {
            "precision": pt,
            "recall": rt,
            "f1": ft,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return {
        "sample_size": n,
        "tp": overall_tp,
        "fp": overall_fp,
        "fn": overall_fn,
        "precision": p,
        "recall": r,
        "f1": f1,
        "json_parse_rate": parse_ok_count / n if n else 0.0,
        "invalid_type_count": invalid_type_count,
        "non_empty_prediction_rate": non_empty_count / n if n else 0.0,
        "latency": {
            "avg_s": statistics.mean(latencies) if latencies else 0.0,
            "p50_s": percentile(latencies, 50),
            "p95_s": percentile(latencies, 95),
            "p99_s": percentile(latencies, 99),
            "max_s": max(latencies) if latencies else 0.0,
        },
        "per_type_metrics": per_type_metrics,
        "sample_cases": cases,
    }


def run_system_smoke_tests(
    model,
    tokenizer,
    entity_types: List[str],
    max_new_tokens: int,
    lexicon_counter: Counter,
    lexicon_by_type: Dict[str, List[Tuple[str, int]]],
    min_freq_by_type: Dict[str, int],
    adj_min_length: int,
    repair_text: bool,
    use_chat_template: bool,
    boost_enabled: bool,
    latency_threshold_s: float,
) -> Dict:
    cases = [
        {"id": "finance_1", "text": "招商银行信用卡分期手续费太高了。"},
        {"id": "finance_2", "text": "平安银行的贷款产品审批很快。"},
        {"id": "finance_3", "text": "这个理财产品收益一般，但体验不错。"},
        {"id": "finance_4", "text": "中信银行APP操作复杂，客服响应慢。"},
        {"id": "non_finance_1", "text": "今天天气很好，我们去公园散步。"},
        {"id": "non_finance_2", "text": "这部电影剧情紧凑，演员表现出色。"},
        {"id": "edge_empty", "text": ""},
        {"id": "edge_short", "text": "好"},
    ]

    results = []
    parse_ok = 0
    error_count = 0
    latencies = []

    for c in cases:
        try:
            out = run_inference(
                model=model,
                tokenizer=tokenizer,
                text=c["text"],
                allowed_types=entity_types,
                max_new_tokens=max_new_tokens,
                lexicon_counter=lexicon_counter,
                lexicon_by_type=lexicon_by_type,
                min_freq_by_type=min_freq_by_type,
                adj_min_length=adj_min_length,
                repair_text=repair_text,
                use_chat_template=use_chat_template,
                boost_enabled=boost_enabled,
            )
            parse_ok += int(out["parse_ok"])
            latencies.append(out["latency_s"])
            results.append(
                {
                    "id": c["id"],
                    "text": c["text"],
                    "parse_ok": out["parse_ok"],
                    "pred_entities": out["pred_entities"],
                    "invalid_type_count": out["invalid_type_count"],
                    "latency_s": round(out["latency_s"], 4),
                    "completion_preview": out["completion"][:220],
                }
            )
        except Exception as e:
            error_count += 1
            results.append(
                {
                    "id": c["id"],
                    "text": c["text"],
                    "parse_ok": False,
                    "error": str(e),
                }
            )

    parse_rate = parse_ok / len(cases) if cases else 0.0
    avg_latency = statistics.mean(latencies) if latencies else 0.0
    pass_flags = {
        "no_runtime_error": error_count == 0,
        "json_parse_rate_ge_0_95": parse_rate >= 0.95,
        "avg_latency_le_threshold": avg_latency <= latency_threshold_s,
    }
    system_pass = all(pass_flags.values())

    return {
        "case_count": len(cases),
        "error_count": error_count,
        "json_parse_rate": parse_rate,
        "avg_latency_s": avg_latency,
        "latency_threshold_s": latency_threshold_s,
        "pass_flags": pass_flags,
        "system_pass": system_pass,
        "cases": results,
    }


def write_markdown_report(report: Dict, out_md: str) -> None:
    dset = report["dataset_eval"]
    smoke = report["system_smoke_test"]
    lines = [
        "# Bank NER System Test Report",
        "",
        f"- Timestamp: `{report['timestamp']}`",
        f"- Adapter: `{report['adapter_dir']}`",
        f"- Test file: `{report['test_file']}`",
        f"- Entity types: `{', '.join(report['entity_types'])}`",
        "",
        "## Dataset Evaluation",
        "",
        f"- Sample size: `{dset['sample_size']}`",
        f"- Precision: `{dset['precision']:.4f}`",
        f"- Recall: `{dset['recall']:.4f}`",
        f"- F1: `{dset['f1']:.4f}`",
        f"- JSON parse rate: `{dset['json_parse_rate']:.4f}`",
        f"- Invalid type count: `{dset['invalid_type_count']}`",
        f"- Avg latency (s): `{dset['latency']['avg_s']:.3f}`",
        f"- P95 latency (s): `{dset['latency']['p95_s']:.3f}`",
        "",
        "## System Smoke Test",
        "",
        f"- System pass: `{smoke['system_pass']}`",
        f"- JSON parse rate: `{smoke['json_parse_rate']:.4f}`",
        f"- Avg latency (s): `{smoke['avg_latency_s']:.3f}`",
        f"- Latency threshold (s): `{smoke['latency_threshold_s']:.3f}`",
        f"- Runtime errors: `{smoke['error_count']}`",
        "",
        "### Pass Flags",
        "",
    ]
    for k, v in smoke["pass_flags"].items():
        lines.append(f"- {k}: `{v}`")

    lines.extend(
        [
            "",
            "## Per-Type Metrics",
            "",
            "| Type | P | R | F1 | TP | FP | FN |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for t, m in sorted(dset["per_type_metrics"].items()):
        lines.append(
            f"| {t} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"{m['tp']} | {m['fp']} | {m['fn']} |"
        )

    Path(out_md).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    configure_stdio_utf8()

    parser = argparse.ArgumentParser(description="Evaluate Bank NER model and run system tests")
    parser.add_argument(
        "--base-model",
        type=str,
        default=r"D:\hf_cache\hub\models--Qwen--Qwen2.5-14B-Instruct\snapshots\cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default=r"D:\projects\DSAIGP\fine-tune\models\qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156\final_model",
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default=r"D:\projects\DSAIGP\fine-tune\data\normal\bank_finance\test.conll",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default=r"D:\projects\DSAIGP\fine-tune\data\normal\bank_finance\train.conll",
    )
    parser.add_argument("--adj-min-freq", type=int, default=20)
    parser.add_argument("--n-min-freq", type=int, default=1)
    parser.add_argument("--bank-min-freq", type=int, default=1)
    parser.add_argument("--product-min-freq", type=int, default=1)
    parser.add_argument("--adj-min-length", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latency-threshold-s", type=float, default=15.0)
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--no-text-repair", action="store_true")
    parser.add_argument("--disable-lexicon-boost", action="store_true")
    parser.add_argument(
        "--report-json",
        type=str,
        default=r"D:\projects\DSAIGP\fine-tune\models\qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156\system_eval_report.json",
    )
    parser.add_argument(
        "--report-md",
        type=str,
        default=r"D:\projects\DSAIGP\fine-tune\models\qwen2.5-14b-qlora-sft-bank-3gpu-20260411_212156\system_eval_report.md",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(str(Path(args.report_json).parent), exist_ok=True)

    repair_text = not args.no_text_repair
    use_chat_template = not args.no_chat_template
    boost_enabled = not args.disable_lexicon_boost

    print("=" * 80)
    print("Bank NER System Evaluation")
    print("=" * 80)
    print(f"Adapter: {args.adapter_dir}")
    print(f"Test file: {args.test_file}")
    print(f"Train file: {args.train_file}")
    print(f"Max samples: {args.max_samples}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Use chat template: {use_chat_template}")
    print(f"Text repair: {repair_text}")
    print(f"Lexicon boost: {boost_enabled}")

    test_tokens, test_labels = load_conll(args.test_file, repair_text=repair_text)
    entity_types = extract_entity_types(test_labels)
    if not entity_types:
        raise ValueError("No entity types found from test labels.")
    print(f"Entity types: {entity_types}")

    lexicon_counter = build_entity_lexicon(args.train_file, repair_text=repair_text)
    lexicon_by_type = build_lexicon_by_type(lexicon_counter)
    min_freq_by_type = {
        "COMMENTS_ADJ": args.adj_min_freq,
        "COMMENTS_N": args.n_min_freq,
        "BANK": args.bank_min_freq,
        "PRODUCT": args.product_min_freq,
    }
    print(
        "Lexicon filter: "
        f"COMMENTS_ADJ>={args.adj_min_freq}, COMMENTS_N>={args.n_min_freq}, "
        f"BANK>={args.bank_min_freq}, PRODUCT>={args.product_min_freq}, "
        f"adj_min_length>={args.adj_min_length}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        trust_remote_code=True,
        local_files_only=True,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model.eval()

    # Warm-up to avoid counting one-time CUDA/init overhead in reported latency
    _ = run_inference(
        model=model,
        tokenizer=tokenizer,
        text="测试",
        allowed_types=entity_types,
        max_new_tokens=min(16, args.max_new_tokens),
        lexicon_counter=lexicon_counter,
        lexicon_by_type=lexicon_by_type,
        min_freq_by_type=min_freq_by_type,
        adj_min_length=args.adj_min_length,
        repair_text=repair_text,
        use_chat_template=use_chat_template,
        boost_enabled=False,
    )

    print("\n[1/2] Running dataset evaluation...")
    dataset_eval = evaluate_dataset(
        model=model,
        tokenizer=tokenizer,
        test_tokens=test_tokens,
        test_labels=test_labels,
        entity_types=entity_types,
        max_new_tokens=args.max_new_tokens,
        max_samples=args.max_samples,
        seed=args.seed,
        lexicon_counter=lexicon_counter,
        lexicon_by_type=lexicon_by_type,
        min_freq_by_type=min_freq_by_type,
        adj_min_length=args.adj_min_length,
        repair_text=repair_text,
        use_chat_template=use_chat_template,
        boost_enabled=boost_enabled,
    )

    print("\n[2/2] Running system smoke tests...")
    smoke = run_system_smoke_tests(
        model=model,
        tokenizer=tokenizer,
        entity_types=entity_types,
        max_new_tokens=args.max_new_tokens,
        lexicon_counter=lexicon_counter,
        lexicon_by_type=lexicon_by_type,
        min_freq_by_type=min_freq_by_type,
        adj_min_length=args.adj_min_length,
        repair_text=repair_text,
        use_chat_template=use_chat_template,
        boost_enabled=boost_enabled,
        latency_threshold_s=args.latency_threshold_s,
    )

    report = {
        "timestamp": datetime.now().isoformat(),
        "base_model": args.base_model,
        "adapter_dir": args.adapter_dir,
        "test_file": args.test_file,
        "entity_types": entity_types,
        "settings": {
            "max_new_tokens": args.max_new_tokens,
            "use_chat_template": use_chat_template,
            "repair_text": repair_text,
            "lexicon_boost": boost_enabled,
            "latency_threshold_s": args.latency_threshold_s,
        },
        "lexicon_filter": {
            "min_freq_by_type": min_freq_by_type,
            "adj_min_length": args.adj_min_length,
            "lexicon_size": len(lexicon_counter),
        },
        "dataset_eval": dataset_eval,
        "system_smoke_test": smoke,
    }

    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_markdown_report(report, args.report_md)

    print("\n" + "=" * 80)
    print("Evaluation done")
    print("=" * 80)
    print(f"Dataset F1: {dataset_eval['f1']:.4f}")
    print(f"Avg latency: {dataset_eval['latency']['avg_s']:.2f}s")
    print(f"System pass: {smoke['system_pass']}")
    print(f"JSON report: {args.report_json}")
    print(f"Markdown report: {args.report_md}")


if __name__ == "__main__":
    main()
