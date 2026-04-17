"""
Multi-GPU trainer for Qwen3.5-27B LoRA Financial NER
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback, get_scheduler
from accelerate import Accelerator
from accelerate.utils import set_seed
from typing import Dict, Optional, List, Callable

from .config import ModelConfig, DEFAULT_MODEL_CONFIG, NER_LABELS, LABEL2ID, ID2LABEL, NUM_NER_LABELS
from .model import load_model
from .evaluator import NEREvaluator, print_evaluation_summary
from .utils import (
    logger,
    setup_logger,
    set_seed,
    get_device,
    count_trainable_parameters,
    format_size,
    print_gpu_memory,
    cleanup_memory,
    save_json,
)
from .data_loader import CoNLLDataLoader, prepare_datasets


class EntityLevelF1Callback(TrainerCallback):
    """Custom callback for entity-level F1 evaluation"""

    def __init__(self, eval_dataset, evaluator: NEREvaluator, id2label: Dict[int, str]):
        self.eval_dataset = eval_dataset
        self.evaluator = evaluator
        self.id2label = id2label

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        """Called at end of evaluation"""
        # Full evaluation with entity-level metrics
        logger.info("Running full entity-level evaluation...")
        entity_metrics = self.evaluator.evaluate(
            self.eval_dataset, batch_size=args.per_device_eval_batch_size
        )

        # Add entity-level metrics to state
        for key, value in entity_metrics.items():
            if key not in metrics:
                metrics[key] = value

        print_evaluation_summary(entity_metrics)


class MultiGPUNERTrainer:
    """Multi-GPU trainer for Qwen3.5-27B LoRA NER"""

    def __init__(
        self,
        model_config: ModelConfig = DEFAULT_MODEL_CONFIG,
    ):
        self.config = model_config

        # Setup logger
        self.logger = setup_logger(
            name="qwen3.5_ner",
            log_dir=model_config.logging_dir,
        )

        # Setup directories
        os.makedirs(model_config.output_dir, exist_ok=True)
        os.makedirs(model_config.logging_dir, exist_ok=True)

        # Set seed
        set_seed(model_config.seed)

        # Get device
        self.device = get_device()

        # Load tokenizer
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_config.model_name_or_path,
            trust_remote_code=model_config.trust_remote_code,
            padding_side='left',
            truncation=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({'[PAD]': 0})
            self.tokenizer.pad_token_id = 0

        # Create dynamic label mapping from data (if provided)
        if model_config.label_list is None:
            # Use default NER labels
            self.config.label_list = NER_LABELS
            self.config.num_labels = NUM_NER_LABELS
            self.config.label2id = LABEL2ID
            self.config.id2label = ID2LABEL
        else:
            # Use custom labels
            self.config.label_list = model_config.label_list
            self.config.num_labels = len(model_config.label_list)
            self.config.label2id = {label: idx for idx, label in enumerate(model_config.label_list)}
            self.config.id2label = {idx: label for idx, label in enumerate(model_config.label_list)}

        self.logger.info(f"NER Labels: {self.config.label_list}")
        self.logger.info(f"Number of labels: {self.config.num_labels}")

    def prepare_data(self):
        """Load and prepare datasets"""
        # Initialize data loader
        data_loader = CoNLLDataLoader(
            self.tokenizer,
            max_length=self.config.max_length,
        )

        # Load datasets
        train_dataset, val_dataset, test_dataset, raw_data = prepare_datasets(
            data_loader,
            self.config.train_file,
            self.config.val_file,
            self.config.test_file,
        )

        return train_dataset, val_dataset, test_dataset, raw_data

    def train(self):
        """Main training function"""
        self.logger.info("Starting training...")
        self.logger.info(f"Model: {self.config.model_name_or_path}")
        self.logger.info(f"Device: {self.device}")

        # Prepare data
        train_dataset, val_dataset, test_dataset, raw_data = self.prepare_data()

        # Load model
        model, tokenizer = load_model(self.config)
        self.tokenizer = tokenizer

        self.logger.info("Model loaded successfully")

        # Print model info
        if hasattr(model, 'print_trainable_parameters'):
            model.print_trainable_parameters()
        else:
            trainable_params = count_trainable_parameters(model)
            total_params = sum(p.numel() for p in model.parameters())
            self.logger.info(f"Total parameters: {format_size(total_params)}")
            self.logger.info(f"Trainable parameters: {format_size(trainable_params)}")

        # Setup training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            weight_decay=self.config.weight_decay,
            logging_dir=self.config.logging_dir,
            logging_steps=self.config.logging_steps,
            eval_strategy=self.config.eval_strategy,
            save_strategy=self.config.save_strategy,
            save_total_limit=self.config.save_total_limit,
            load_best_model_at_end=self.config.load_best_model_at_end,
            metric_for_best_model=self.config.metric_for_best_model,
            greater_is_better=self.config.greater_is_better,
            fp16=self.config.fp16,
            bf16=self.config.bf16,
            dataloader_num_workers=4,
            remove_unused_columns=False,
            push_to_hub=False,
            report_to=["none"],  # Disable default reporting
            save_safetensors=False,
            ddp_find_unused_parameters=False,
        )

        # Create evaluator
        evaluator = NEREvaluator(model, self.tokenizer, self.config.id2label, self.device)

        # Create entity-level F1 callback
        entity_callback = EntityLevelF1Callback(val_dataset, evaluator, self.config.id2label)

        # Create trainer with custom compute_metrics
        from transformers import DataCollatorForTokenClassification

        data_collator = DataCollatorForTokenClassification(
            tokenizer=self.tokenizer,
            padding=True,
            max_length=self.config.max_length,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
            callbacks=[entity_callback],
        )

        # Train
        self.logger.info("Starting training...")
        self.logger.info(f"Training samples: {len(train_dataset)}")
        self.logger.info(f"Validation samples: {len(val_dataset)}")

        train_result = trainer.train()

        # Save final model
        self.save_final_model(trainer.model, train_result)

        # Final evaluation
        self.logger.info("\nFinal evaluation on test set...")
        test_metrics = evaluator.evaluate(test_dataset, batch_size=self.config.per_device_eval_batch_size)
        print_evaluation_summary(test_metrics)

        # Save test metrics
        metrics_path = os.path.join(self.config.output_dir, "test_metrics.json")
        save_json(test_metrics, metrics_path)

        return train_result, test_metrics

    def compute_metrics(self, eval_pred):
        """Compute metrics for Trainer"""
        # Only compute simple accuracy here
        # Entity-level metrics are computed in callback
        predictions = eval_pred.predictions
        labels = eval_pred.label_ids

        # Token-level accuracy
        correct = (predictions == labels[None, :]).float().mean().item()
        return {"accuracy": correct}

    def save_final_model(self, model, train_result):
        """Save final model weights"""
        output_dir = self.config.output_dir

        # Save LoRA model
        if self.config.use_lora:
            lora_path = os.path.join(output_dir, "final_lora_model")
            model.save_pretrained(lora_path)
            self.logger.info(f"LoRA model saved to {lora_path}")

            # Save NER head separately
            if hasattr(model, 'base_model'):
                ner_head_path = os.path.join(output_dir, "pytorch_model_ner_head.bin")
                torch.save(model.base_model.classifier.state_dict(), ner_head_path)
                self.logger.info(f"NER head saved to {ner_head_path}")
        else:
            model.save_pretrained(output_dir)
            self.logger.info(f"Model saved to {output_dir}")

        # Save config
        config_path = os.path.join(output_dir, "training_config.json")
        save_json({
            'model_name': self.config.model_name_or_path,
            'num_labels': self.config.num_labels,
            'label_list': self.config.label_list,
            'training_args': self.config.__dict__,
        }, config_path)

        self.logger.info(f"Config saved to {config_path}")

    def resume_training(self, checkpoint_path: str):
        """Resume training from checkpoint"""
        self.logger.info(f"Resuming from checkpoint: {checkpoint_path}")

        # Load model
        model, tokenizer = load_model(self.config)
        self.tokenizer = tokenizer

        # Load LoRA weights
        if self.config.use_lora:
            from peft import PeftModel
            model = PeftModel.from_pretrained(checkpoint_path)
        else:
            model = load_model(self.config)

        # Continue training
        return self.train()


def train_with_accelerate():
    """Train using Accelerate for multi-GPU support"""
    from accelerate import Accelerator

    # Initialize accelerator
    accelerator = Accelerator(
        mixed_precision='fp16',
        gradient_accumulation_steps=DEFAULT_MODEL_CONFIG.gradient_accumulation_steps,
    )

    # Use accelerator's device
    device = accelerator.device

    print(f"Training on: {device}")
    print(f"Number of processes: {accelerator.num_processes}")

    # The actual training logic will be called by accelerate launch
    # This is a wrapper that will be invoked via accelerate


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Train Qwen3.5-27B for Financial NER")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--train-file", type=str, default="data/raw/train.conll", help="Training data file")
    parser.add_argument("--val-file", type=str, default="data/raw/dev.conll", help="Validation data file")
    parser.add_argument("--test-file", type=str, default="data/raw/test.conll", help="Test data file")
    parser.add_argument("--output-dir", type=str, default="models/qwen3.5-27b-lora-ner", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size per device")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--no-lora", action="store_true", help="Disable LoRA (use full fine-tuning)")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")

    args = parser.parse_args()

    # Update config
    config = DEFAULT_MODEL_CONFIG
    config.train_file = args.train_file
    config.val_file = args.val_file
    config.test_file = args.test_file
    config.output_dir = args.output_dir
    config.num_train_epochs = args.epochs
    config.per_device_train_batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.use_lora = not args.no_lora

    if config.use_lora:
        print("Using LoRA fine-tuning")
    else:
        print("WARNING: Using full fine-tuning without LoRA - this requires more VRAM!")

    # Initialize trainer
    trainer = MultiGPUNERTrainer(config)

    # Resume if requested
    if args.resume:
        trainer.resume_training(args.resume)
    else:
        # Train from scratch
        trainer.train()

    print("\nTraining completed!")
    print(f"Model saved to: {config.output_dir}")


if __name__ == "__main__":
    main()
