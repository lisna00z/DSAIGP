"""
Training launcher with logging - runs in background
"""
import subprocess
import sys
import os
from datetime import datetime

log_file = r"D:\projects\DSAIGP\fine-tune\training_output.log"

# Set HuggingFace cache to D: drive
env = os.environ.copy()
env['HF_HOME'] = r'D:\hf_cache'
env['HF_HUB_CACHE'] = r'D:\hf_cache\hub'
env['TRANSFORMERS_CACHE'] = r'D:\hf_cache\transformers'

with open(log_file, 'w', encoding='utf-8') as f:
    f.write(f"Training started at {datetime.now()}\n")
    f.write("=" * 60 + "\n\n")
    f.flush()

    process = subprocess.Popen(
        [r"D:\software\conda\python.exe", r"D:\projects\DSAIGP\fine-tune\train_simple.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
        cwd=r"D:\projects\DSAIGP\fine-tune",
        env=env
    )

    try:
        for line in process.stdout:
            # Replace problematic characters
            safe_line = line.replace('\ufffd', '?').encode('ascii', errors='replace').decode('ascii')
            print(safe_line, end='')
            f.write(line)
            f.flush()
    except Exception as e:
        f.write(f"\n\nError reading output: {e}\n")

    process.wait()
    f.write(f"\n\nTraining ended at {datetime.now()} with code {process.returncode}\n")
