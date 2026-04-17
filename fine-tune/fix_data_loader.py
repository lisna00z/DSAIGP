"""
Append missing functions to data_loader.py
"""

# Read current data_loader.py
with open(r'D:\projects\DSAIGP\fine-tune\src\data_loader.py', 'r', encoding='utf-8') as f:
    current_content = f.read()

# Read backup
with open(r'D:\projects\DSAIGP\fine-tune\src\data_loader_backup.py', 'r', encoding='utf-8') as f:
    backup_content = f.read()

# Find the starting index for missing functions
start_marker = '    def tokenize_and_align_labels'
start_idx = backup_content.find(start_marker)

if start_idx > 0:
    # Append missing content
    with open(r'D:\projects\DSAIGP\fine-tune\src\data_loader.py', 'w', encoding='utf-8') as f:
        f.write(current_content)
        f.write('\n\n')
        f.write(backup_content[start_idx:])
    print('✓ data_loader.py updated successfully')
else:
    print('✗ Could not find starting marker')
