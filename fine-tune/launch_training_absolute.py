import subprocess
import sys
import os

# Start training in background
print("Starting Qwen3.5-27B Financial NER training...")
print("This will run in background.")
print()

# Change to project directory
os.chdir(r"D:\projects\DSAIGP\fine-tune")

# Command to run with absolute paths
cmd = [
    sys.executable,
    "-m",
    "src.trainer",
    "--train-file", r"D:\projects\DSAIGP\fine-tune\data\raw\train.conll",
    "--val-file", r"D:\projects\DSAIGP\fine-tune\data\raw\dev.conll",
    "--test-file", r"D:\projects\DSAIGP\fine-tune\data\raw\test.conll",
    "--output-dir", r"models\qwen3.5-27b-lora-ner",
    "--epochs", "3",
    "--batch-size", "4",
]

# Create output file
with open("training_output.log", "w", encoding="utf-8") as f:
    f.write(f"Training started at: {subprocess.datetime.now()}\n")
    f.write(f"Process ID: {os.getpid()}\n")
    f.write(f"Command: {' '.join(cmd)}\n")
    f.write("\n" + "="*60 + "\n")

# Start process
process = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    encoding='utf-8',
)

print(f"\nTraining process started with PID: {process.pid}")
print("\n" + "="*60)
print("Training is running in background!")
print("="*60)
print("\nLogs will be saved to: logs/training_logs/")
print("\nYou can monitor progress by checking:")
print("1. training_output.log - for general output")
print("2. logs/training_logs/ - for detailed training logs")
print("\nThe model will be saved to: models/qwen3.5-27b-lora-ner/")
print("\nPress Ctrl+C to stop monitoring (training will continue in background)")
