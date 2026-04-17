import os
import glob

root = r'D:\projects\DSAIGP\fine-tune'

print("=" * 60)
print("Training Status Check")
print("=" * 60)
print()

# Check if models directory exists and has content
models_path = os.path.join(root, 'models')
if os.path.exists(models_path):
    items = os.listdir(models_path)
    print(f"Models directory: {len(items)} items")
    for item in items:
        print(f"  - {item}")
else:
    print("Models directory: NOT FOUND")

print()

# Check logs directory
logs_path = os.path.join(root, 'logs', 'training_logs')
if os.path.exists(logs_path):
    items = os.listdir(logs_path)
    print(f"Training logs directory: {len(items)} files")
    for item in items:
        print(f"  - {item}")
else:
    print("Training logs directory: NOT FOUND")

print()

# Check for any log files in root
log_files = glob.glob(os.path.join(root, '*.log'))
print(f"Log files in root: {len(log_files)}")
for f in log_files:
    print(f"  - {os.path.basename(f)}")

print()

# Check for training_output.log
output_log = os.path.join(root, 'training_output.log')
if os.path.exists(output_log):
    print(f"Training output log found: {output_log}")
    with open(output_log, 'r', encoding='utf-8') as f:
        content = f.read()
        print(f"  Size: {len(content)} bytes")
        print(f"  First 500 chars:")
        print("  " + content[:500])
else:
    print("No training_output.log found")

print()
print("=" * 60)
