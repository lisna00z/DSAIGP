"""
Monitor training progress
Checks training output and provides status updates
"""

import os
import time
import subprocess
import sys

PROJECT_DIR = r"D:\projects\DSAIGP\fine-tune"
TRAINING_SCRIPT = os.path.join(PROJECT_DIR, "train_simple.py")
LOG_FILE = os.path.join(PROJECT_DIR, "training_output.log")
MODELS_DIR = os.path.join(PROJECT_DIR, "models", "qwen3.5-27b-lora-ner")

print("=" * 60)
print("Qwen3.5-27B LoRA Training Monitor")
print("=" * 60)
print()

# Check if training is already running
print("Checking for running training process...")
result = subprocess.run(
    ["tasklist", "/FI", "IMAGENAME", "eq", "python.exe"],
    capture_output=True,
    text=True,
    encoding='utf-8',
    errors='ignore'
)

python_processes = [line for line in result.stdout.split('\n') if 'python' in line.lower()]
if python_processes:
    print(f"Found {len(python_processes)} Python process(es)")
    for proc in python_processes[:5]:  # Show first 5
        print(f"  {proc}")
else:
    print("No Python processes found")
print()

# Check log file
if os.path.exists(LOG_FILE):
    print(f"Training log found: {LOG_FILE}")
    with open(LOG_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        lines = content.split('\n')
        print(f"  Log size: {len(content)} bytes, {len(lines)} lines")
        print()
        print("  Last 20 lines:")
        for line in lines[-20:]:
            print(f"    {line}")
else:
    print("No training log found yet")
print()

# Check models directory
if os.path.exists(MODELS_DIR):
    print(f"Models directory found: {MODELS_DIR}")
    items = os.listdir(MODELS_DIR)
    print(f"  Contents: {len(items)} items")
    for item in items[:10]:
        print(f"    - {item}")
else:
    print("Models directory not yet created")
print()

print("=" * 60)
print("To start training, run:")
print(f"  D:\\software\\conda\\python.exe {TRAINING_SCRIPT}")
print()
print("Training will output to:")
print(f"  {LOG_FILE}")
print("=" * 60)
