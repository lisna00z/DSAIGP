"""
Simple Python script to start Qwen3.5-27B LoRA training
"""

import os
import subprocess
import sys

print("=" * 60)
print("Starting Qwen3.5-27B Financial NER Training")
print("=" * 60)
print()

# Check data files
data_dir = r"D:\projects\DSAIGP\fine-tune\data\raw"
train_file = os.path.join(data_dir, "train.conll")
dev_file = os.path.join(data_dir, "dev.conll")
test_file = os.path.join(data_dir, "test.conll")

print(f"Data directory: {data_dir}")
print(f"Checking data files...")

if not os.path.exists(train_file):
    print(f"[ERROR] {train_file} not found!")
    sys.exit(1)

if not os.path.exists(dev_file):
    print(f"[ERROR] {dev_file} not found!")
    sys.exit(1)

print("[OK] All data files found")
print()

# Check models directory
models_dir = r"D:\projects\DSAIGP\fine-tune\models"
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

print(f"Models directory: {models_dir}")
print(f"[OK] Ready to save models")
print()

# Configuration
print("Configuration:")
print(f"  Model:        Qwen3.5-27B")
print(f"  Method:       LoRA Fine-tuning")
print(f"  Epochs:      3")
print(f"  Batch Size:   4 per GPU")
print(f"  GPUs:         3")
print(f"  Precision:    FP16")
print()
print("=" * 60)
print("Starting training with 3 GPUs...")
print("=" * 60)
print()
print("This will take 1-3 hours to complete.")
print()
print("Training is running...")
print()
print("=" * 60)
print()

# Change to project directory
os.chdir(r"D:\projects\DSAIGP\fine-tune")

# Build accelerate command
accel_cmd = [
    "accelerate",
    "launch",
    "--num_processes=3",
    "--mixed_precision=fp16",
    "python",
    "-m",
    "src.trainer",
    "--train-file", train_file,
    "--val-file", dev_file,
    "--test-file", test_file,
    "--output-dir", models_dir,
    "--epochs", "3",
    "--batch-size", "4",
]

print(f"Running: {' '.join(accel_cmd)}")

# Start training process
try:
    process = subprocess.Popen(
        accel_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        encoding='utf-8',
    )

    print(f"Training process started with PID: {process.pid}")
    print()
    print("Training is running in background...")
    print()
    print("You can monitor:")
    print(f"  1. Check models/{os.path.basename(models_dir)} for saved model")
    print(f"  2. Check logs/ for progress")
    print()
    print("=" * 60)

    # Process will run in background
    # Wait a bit to see if it starts
    import time
    time.sleep(2)

    # Check if process is still running
    if process.poll() is None:
        print("Training appears to be starting successfully!")
        print()
    else:
        print(f"Process exited with code: {process.returncode}")

except Exception as e:
    print(f"[ERROR] Failed to start training: {e}")
    sys.exit(1)
