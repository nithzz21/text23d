# 1_resample.py
import os
import librosa
import soundfile as sf

# Your folders
input_folder = "wavs"
output_folder = "wavs_22k"

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Get all wav files
files = os.listdir(input_folder)
wav_files = [f for f in files if f.endswith('.wav')]

print(f"Found {len(wav_files)} files to resample")

# Process each file
for i, filename in enumerate(wav_files):
    input_path = os.path.join(input_folder, filename)
    output_path = os.path.join(output_folder, filename)
    
    # Load and resample to 22050 Hz
    audio, sr = librosa.load(input_path, sr=22050)
    
    # Save
    sf.write(output_path, audio, 22050)
    
    print(f"Resampled {i+1}/{len(wav_files)}: {filename}")

print("Done! Check 'wavs_22k' folder")