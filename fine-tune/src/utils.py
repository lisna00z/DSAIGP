"""
Utility functions for Qwen3.5-27B Financial NER Fine-tuning
"""

import os
import random
import logging
import torch
import numpy as np
from typing import Optional, List, Dict, Any
from datetime import datetime


def setup_logger(
    name: str = "qwen3.5_ner",
    log_dir: str = "logs/training_logs",
    level: int = logging.INFO
) -> logging.Logger:
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # File handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_formatter = logging.Formatter('%(levelname)s: %(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    return logger


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # For deterministic behavior (optional, may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        return device
    else:
        print("Warning: No GPU available, using CPU")
        return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Count total trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Count only trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_size(num_params: int) -> str:
    """Format parameter count to human-readable string"""
    if num_params < 1e3:
        return f"{num_params:.0f}"
    elif num_params < 1e6:
        return f"{num_params/1e3:.1f}K"
    elif num_params < 1e9:
        return f"{num_params/1e6:.1f}M"
    else:
        return f"{num_params/1e9:.2f}B"


def save_json(data: Dict[str, Any], filepath: str):
    """Save dictionary to JSON file"""
    import json
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved to {filepath}")


def load_json(filepath: str) -> Dict[str, Any]:
    """Load dictionary from JSON file"""
    import json
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def print_gpu_memory():
    """Print current GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        cached = torch.cuda.memory_reserved(0) / 1024**3
        print(f"\nGPU Memory Usage:")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Cached:    {cached:.2f} GB")


def cleanup_memory():
    """Clean up GPU memory"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print("GPU cache cleared")


def split_entities_from_bio(
    labels: List[str],
    id2label: Dict[int, str]
) -> List[Dict[str, Any]]:
    """
    Convert BIO labels to entity spans
    Example: ['B-ORG', 'I-ORG', 'I-ORG', 'O', 'B-MONEY', 'I-MONEY', 'O']
    -> [{'text': '阿里巴巴', 'type': 'ORG', 'start': 0, 'end': 4}]
    """
    entities = []
    i = 0
    while i < len(labels):
        label = labels[i]

        if label.startswith("B-"):
            # Start of entity
            entity_type = label[2:]
            entity_text = ""

            # Get full entity text
            i += 1
            while i < len(labels) and labels[i].startswith(f"I-{entity_type}"):
                i += 1

            # Get the entity span
            entities.append({
                "type": entity_type,
                "start": i - len(entity_text) - 1,  # Will be filled with token positions
                "end": i,
                "text": entity_text
            })

        i += 1

    return entities


def align_labels_with_tokens(
    word_labels: List[str],
    word_ids: List[List[int]],
    word_start_indices: List[int]
) -> List[str]:
    """
    Align word-level labels with token-level labels
    This handles the case where one word splits into multiple tokens
    """
    token_labels = []

    for word_idx, word_label in enumerate(word_labels):
        num_tokens = len(word_ids[word_idx])

        if num_tokens == 1:
            token_labels.append(word_label)
        else:
            # First token gets B- label
            token_labels.append(word_label)
            # Remaining tokens get I- label (or O)
            for _ in range(num_tokens - 1):
                if word_label == "O":
                    token_labels.append("O")
                else:
                    token_labels.append(word_label.replace("B-", "I-"))

    return token_labels


def compute_entity_level_metrics(
    predictions: List[List[str]],
    references: List[List[str]],
    id2label: Dict[int, str]
) -> Dict[str, float]:
    """
    Compute entity-level precision, recall, and F1
    """
    from collections import defaultdict

    # Convert to entity spans
    pred_entities = [split_entities_from_bio(pred, id2label) for pred in predictions]
    true_entities = [split_entities_from_bio(ref, id2label) for ref in references]

    # Flatten
    pred_entities_flat = [(e['type'], e['start'], e['end']) for entities in pred_entities for e in entities]
    true_entities_flat = [(e['type'], e['start'], e['end']) for entities in true_entities for e in entities]

    # Compute precision, recall, F1
    pred_set = set(pred_entities_flat)
    true_set = set(true_entities_flat)

    correct = len(pred_set & true_set)
    total_pred = len(pred_set)
    total_true = len(true_set)

    precision = correct / total_pred if total_pred > 0 else 0.0
    recall = correct / total_true if total_true > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
        "correct": correct,
        "total_pred": total_pred,
        "total_true": total_true,
    }


# Global logger instance
logger = setup_logger()
