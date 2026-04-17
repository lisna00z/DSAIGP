"""
Qwen3.5-27B Model with LoRA for Financial NER
"""

import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoConfig,
    AutoTokenizer,
    PreTrainedModel,
)
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
    PeftModel,
)

from .config import ModelConfig, LoraConfig, DEFAULT_LORA_CONFIG
from .utils import logger, count_parameters, count_trainable_parameters, format_size


class Qwen3NERForTokenClassification(nn.Module):
    """
    Qwen3.5 model with custom NER classification head
    Wraps the base Qwen model and adds a token classification head
    """

    def __init__(
        self,
        base_model: PreTrainedModel,
        num_labels: int,
        hidden_dropout: float = 0.1,
    ):
        super().__init__()
        self.num_labels = num_labels

        # Qwen base model (freeze parameters)
        self.base_model = base_model
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Get hidden size from config
        hidden_size = base_model.config.hidden_size

        # NER classification head
        self.dropout = nn.Dropout(hidden_dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

        logger.info(f"NER head: Linear({hidden_size}, {num_labels})")

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        return_dict=None,
    ):
        """
        Forward pass
        """
        # Get base model outputs (hidden states)
        outputs = self.base_model(
            input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,  # Get hidden states instead of logits
            return_dict=return_dict,
        )

        # Use last hidden state (for token classification)
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden_size)

        # Apply dropout
        hidden_states = self.dropout(hidden_states)

        # Classification
        logits = self.classifier(hidden_states)  # (batch, seq_len, num_labels)

        loss = None
        if labels is not None:
            # Move labels to same device
            labels = labels.to(logits.device)

            # Compute loss (ignore padding tokens with label -100)
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                logits.view(-1, self.num_labels),
                labels.view(-1),
            )

        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': hidden_states,
        }


def apply_lora_to_model(
    model: PreTrainedModel,
    lora_config: LoraConfig = DEFAULT_LORA_CONFIG,
) -> PeftModel:
    """
    Apply LoRA to Qwen3.5 model
    """
    logger.info("Applying LoRA to model...")

    # Create PEFT config for transformers
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_config.r,
        lora_alpha=lora_config.lora_alpha,
        lora_dropout=lora_config.lora_dropout,
        target_modules=lora_config.attention_target_modules + lora_config.mlp_target_modules,
        bias=lora_config.bias,
        inference_mode=False,  # Training mode
    )

    # Apply LoRA
    model = get_peft_model(model, peft_config)

    # Print trainable parameters
    total_params = count_parameters(model)
    trainable_params = count_trainable_parameters(model)

    logger.info(f"Total parameters: {format_size(total_params)}")
    logger.info(f"Trainable parameters: {format_size(trainable_params)}")
    logger.info(f"Trainable ratio: {trainable_params / total_params * 100:.2f}%")

    return model


def load_model(config: ModelConfig) -> PeftModel:
    """
    Load Qwen3.5-27B model with LoRA for NER
    """
    logger.info(f"Loading model: {config.model_name_or_path}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
        padding_side='left',
        truncation=True,
    )

    # Add padding token for labels
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'[PAD]': 0})
        tokenizer.pad_token_id = 0

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
        torch_dtype=torch.float16 if config.fp16 else torch.float32,
    )

    logger.info(f"Base model loaded. Config: {base_model.config}")

    # Add NER classification head
    model_with_head = Qwen3NERForTokenClassification(
        base_model=base_model,
        num_labels=config.num_labels,
        hidden_dropout=0.1,
    )

    # Apply LoRA
    if config.use_lora:
        model = apply_lora_to_model(model_with_head, config)
    else:
        model = model_with_head
        logger.warning("Training without LoRA - this will require more VRAM!")

    return model, tokenizer


def load_model_for_inference(model_path: str, use_lora: bool = True):
    """
    Load trained model for inference
    """
    logger.info(f"Loading model for inference: {model_path}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'[PAD]': 0})
        tokenizer.pad_token_id = 0

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
    )

    # Add NER head (load from checkpoint)
    ner_head = Qwen3NERForTokenClassification(
        base_model=base_model,
        num_labels=len(tokenizer.get_vocab_size()),  # Will be overridden by loaded weights
    )

    # Load NER head weights
    head_path = f"{model_path}/pytorch_model_ner_head.bin"
    if use_lora:
        # For LoRA, load PEFT model
        from peft import PeftModel
        model = PeftModel.from_pretrained(model_path)
        logger.info(f"Loaded LoRA model")
    else:
        # Load full model with NER head
        try:
            ner_head.load_state_dict(torch.load(head_path))
            model = ner_head
            logger.info(f"Loaded NER head from {head_path}")
        except FileNotFoundError:
            logger.warning(f"NER head not found at {head_path}, using base model only")
            model = base_model

    return model, tokenizer
