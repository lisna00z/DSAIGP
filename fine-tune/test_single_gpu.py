"""
Single GPU training test (without accelerate)
"""

import sys
import os

# Add project root to path
sys.path.insert(0, r'D:\projects\DSAIGP\fine-tune')

print("=" * 60)
print("Single GPU Training Test")
print("=" * 60)
print()

# Change to project directory
os.chdir(r'D:\projects\DSAIGP\fine-tune')

# Import after changing directory
from src.trainer import main

# Run training with single GPU
sys.argv = [
    'trainer.py',
    '--train-file', r'D:\projects\DSAIGP\fine-tune\data\raw\train.conll',
    '--val-file', r'D:\projects\DSAIGP\fine-tune\data\raw\dev.conll',
    '--test-file', r'D:\projects\DSAIGP\fine-tune\data\raw\test.conll',
    '--output-dir', r'D:\projects\DSAIGP\fine-tune\models\qwen3.5-27b-lora-ner',
    '--epochs', '1',  # Just 1 epoch for testing
    '--batch-size', '2',  # Smaller batch for testing
    '--no-lora',  # Test without LoRA first (faster)
]

print("Starting training with single GPU...")
print(f"Arguments: {' '.join(sys.argv)}")
print()

# Run training
main()
