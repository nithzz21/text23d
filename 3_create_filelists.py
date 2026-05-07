# 3_create_filelists.py
import os
import glob

# Get all wav files with their relative paths
wav_folder = "wavs_22k"
wav_files = glob.glob(os.path.join(wav_folder, "**", "*.wav"), recursive=True)

# Create base names that match the mel files (using the same naming convention)
base_names = []
for wav_path in wav_files:
    # Get relative path from wavs_22k
    rel_path = os.path.relpath(wav_path, wav_folder)
    # Replace path separators with underscores (same as in mel generation)
    base_name = rel_path.replace('\\', '_').replace('/', '_').replace('.wav', '')
    base_names.append(base_name)

print(f"Total files found: {len(base_names)}")

# Shuffle for random distribution
import random
random.seed(42)
random.shuffle(base_names)

# Split into training (90%) and validation (10%)
split_point = int(len(base_names) * 0.9)
training = base_names[:split_point]
validation = base_names[split_point:]

# Save training.txt
with open('training.txt', 'w') as f:
    for name in training:
        f.write(name + '\n')

# Save validation.txt
with open('validation.txt', 'w') as f:
    for name in validation:
        f.write(name + '\n')

print(f"Training files: {len(training)}")
print(f"Validation files: {len(validation)}")
print("Created training.txt and validation.txt")