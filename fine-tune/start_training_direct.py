"""
Start training directly (without accelerate)
"""

import os
import sys

# Change to project directory
os.chdir(r'D:\projects\DSAIGP\fine-tune')

# Set Python path
sys.path.insert(0, os.getcwd())

print("=" * 60)
print("Starting Qwen3.5-27B Financial NER Training")
print("=" * 60)
print()

# Import trainer
try:
    from src.trainer import MultiGPUNERTrainer
    from src.config import DEFAULT_MODEL_CONFIG

    print("✓ Modules imported successfully")
    print()

    # Update config for single GPU testing
    config = DEFAULT_MODEL_CONFIG
    config.train_file = r'D:\projects\DSAIGP\fine-tune\data\raw\train.conll'
    config.val_file = r'D:\projects\DSAIGP\fine-tune\data\raw\dev.conll'
    config.test_file = r'D:\projects\DSAIGP\fine-tune\data\raw\test.conll'
    config.output_dir = r'D:\projects\DSAIGP\fine-tune\models\qwen3.5-27b-lora-ner'
    config.num_train_epochs = 3
    config.per_device_train_batch_size = 4
    config.use_lora = True

    print(f"Configuration:")
    print(f"  Model: {config.model_name_or_path}")
    print(f"  Train file: {config.train_file}")
    print(f"  Val file: {config.val_file}")
    print(f"  Test file: {config.test_file}")
    print(f"  Output dir: {config.output_dir}")
    print(f"  Epochs: {config.num_train_epochs}")
    print(f"  Batch size: {config.per_device_train_batch_size}")
    print(f"  Use LoRA: {config.use_lora}")
    print()

    print("=" * 60)
    print("Starting training...")
    print("=" * 60)
    print()

    # Create trainer
    trainer = MultiGPUNERTrainer(config)

    # Start training
    trainer.train()

    print()
    print("=" * 60)
    print("Training completed successfully!")
    print("=" * 60)

except Exception as e:
    print()
    print("=" * 60)
    print(f"ERROR: {e}")
    print("=" * 60)
    import traceback
    traceback.print_exc()
    sys.exit(1)
