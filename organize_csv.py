import os
import shutil

# 1. Define folder name
target_folder = 'csv_reports'

# 2. Create folder if it doesn't exist
if not os.path.exists(target_folder):
    os.makedirs(target_folder)
    print(f"Created folder: {target_folder}")

# 3. Move all CSV files
files = [f for f in os.listdir('.') if f.endswith('.csv')]

for file in files:
    shutil.move(file, os.path.join(target_folder, file))
    print(f"Moved: {file}")

print(f"\nDone! All {len(files)} CSV files are now in /{target_folder}")