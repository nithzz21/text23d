# 2_generate_mels.py - Updated for Unicode handling
import os
import numpy as np
import librosa
from tqdm import tqdm
import glob

# Settings
SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80

# Folders
input_folder = "wavs_22k"
output_folder = "ft_dataset"

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Get all wav files recursively
wav_files = glob.glob(os.path.join(input_folder, "**", "*.wav"), recursive=True)
print(f"Found {len(wav_files)} audio files to process")

# Create mel filter once
mel_filter = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS)

# Process each file
for input_path in tqdm(wav_files, desc="Generating mel-spectrograms"):
    try:
        # Create unique output name (handle Unicode by ignoring special chars)
        rel_path = os.path.relpath(input_path, input_folder)
        rel_path = rel_path.replace('\\', '_').replace('/', '_')
        output_name = rel_path.replace('.wav', '.npy')
        # Remove any non-ASCII characters for filename
        output_name = output_name.encode('ascii', 'ignore').decode('ascii')
        output_path = os.path.join(output_folder, output_name)
        
        # Load and process audio
        audio, sr = librosa.load(input_path, sr=SAMPLE_RATE)
        
        # Normalize
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        # Compute STFT
        stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
        magnitude = np.abs(stft)
        
        # Convert to mel
        mel = np.dot(mel_filter, magnitude)
        
        # Convert to log scale
        mel_log = np.log(mel + 1e-9)
        
        # Save
        np.save(output_path, mel_log)
        
    except Exception as e:
        print(f"Error processing {input_path}: {e}")

print(f"Done! Saved {len(os.listdir(output_folder))} mel files to ft_dataset")