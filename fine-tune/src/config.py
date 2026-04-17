"""
Configuration for Qwen3.5-27B LoRA Fine-tuning for Financial NER
"""

import os
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class ModelConfig:
    """Model configuration"""
    # Model
    model_name_or_path: str = "Qwen/Qwen3.5-27B"
    trust_remote_code: bool = True

    # LoRA Configuration
    use_lora: bool = True
    lora_r: int = 16  # LoRA rank
    lora_alpha: int = 32  # LoRA alpha
    lora_dropout: float = 0.05
    target_modules: Optional[List[str]] = None  # Auto-detect for Qwen

    # Training
    max_length: int = 512  # Increased from 128 for longer financial texts
    pad_to_max_length: bool = True

    # Data
    train_file: str = "data/raw/train.conll"
    val_file: str = "data/raw/dev.conll"
    test_file: str = "data/raw/test.conll"

    # NER Labels
    label_list: List[str] = field(default_factory=list)  # Will be initialized dynamically
    num_labels: int = 0  # Will be set based on label_list

    # Training Hyperparameters
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4  # Reduced for 27B model with LoRA
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 8  # Increase effective batch size
    learning_rate: float = 2e-4  # Lower LR for LoRA
    warmup_ratio: float = 0.03  # 3% warmup
    weight_decay: float = 0.01

    # Optimization
    fp16: bool = True  # Use mixed precision to save VRAM
    bf16: bool = False  # Prefer FP16 for RTX 20xx

    # Multi-GPU
    num_processes: int = 1  # Will be set by accelerate launch
    process_index: int = 0  # Will be set by accelerate launch

    # Evaluation
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "entity_f1"
    greater_is_better: bool = True

    # Output
    output_dir: str = "models/qwen3.5-27b-lora-ner"
    logging_dir: str = "logs/training_logs"
    logging_steps: int = 10

    # Early Stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001

    # Random Seed
    seed: int = 42


@dataclass
class DataConfig:
    """Data processing configuration"""
    max_length: int = 512
    label_all_tokens: bool = False  # Use first subtoken for label
    return_attention_mask: bool = True
    return_token_type_ids: bool = True
    padding: str = "max_length"  # 'longest' or 'max_length'


@dataclass
class LoraConfig:
    """LoRA specific configuration"""
    # Target modules for Qwen
    # Qwen uses q_proj, v_proj, k_proj, o_proj for attention
    # And gate_proj, up_proj, down_proj for MLP
    attention_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])
    mlp_target_modules: List[str] = field(default_factory=lambda: ["gate_proj", "up_proj", "down_proj"])

    # LoRA parameters
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"  # Don't train bias
    task_type: str = "CAUSAL_LM"


# Default configurations for Qwen3.5-27B Financial NER
DEFAULT_MODEL_CONFIG = ModelConfig(
    model_name_or_path="Qwen/Qwen3.5-27B",
    max_length=512,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_ratio=0.03,
    weight_decay=0.01,
    fp16=True,
    early_stopping_patience=3,
)

DEFAULT_LORA_CONFIG = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
)

# Financial NER entity labels
NER_LABELS = [
    "O",           # Outside
    "B-ORG", "I-ORG",        # Organization
    "B-MONEY", "I-MONEY",    # Money
    "B-PERCENT", "I-PERCENT",  # Percentage
    "B-DATE", "I-DATE",        # Date
    "B-STOCK", "I-STOCK",      # Stock
    "B-PRODUCT", "I-PRODUCT",  # Product
]

NUM_NER_LABELS = len(NER_LABELS)

# Label to ID mapping (will be created dynamically)
LABEL2ID = {label: idx for idx, label in enumerate(NER_LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(NER_LABELS)}
