# resample_all.py
import os
import librosa
import soundfile as sf
from tqdm import tqdm
import glob

# Settings
TARGET_SR = 22050

# Folders
input_folder = "wavs_22k"
output_folder = "wavs_22k_resampled"

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Get all wav files recursively
wav_files = glob.glob(os.path.join(input_folder, "**", "*.wav"), recursive=True)
print(f"Found {len(wav_files)} audio files to resample")

# Process each file
for input_path in tqdm(wav_files, desc="Resampling to 22kHz"):
    try:
        # Get relative path to preserve folder structure
        rel_path = os.path.relpath(input_path, input_folder)
        output_path = os.path.join(output_folder, rel_path)
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Load and resample
        audio, sr = librosa.load(input_path, sr=TARGET_SR)
        
        # Save
        sf.write(output_path, audio, TARGET_SR)
        
    except Exception as e:
        print(f"Error processing {input_path}: {e}")

print(f"Done! Resampled files saved to {output_folder}")

# Count files
output_count = len(glob.glob(os.path.join(output_folder, "**", "*.wav"), recursive=True))
print(f"Total resampled files: {output_count}")