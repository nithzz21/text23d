# prepare_mels.py
import os
import torch
import numpy as np
import librosa
from meldataset import mel_spectrogram
from tqdm import tqdm

# Configuration
SAMPLE_RATE = 22050
N_FFT = 1024
HOP_SIZE = 256
WIN_SIZE = 1024
NUM_MELS = 80
FMIN = 0
FMAX = 8000

# Paths
wav_dir = "wavs_22k"
output_dir = "ft_dataset"

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Get all wav files
wav_files = [f for f in os.listdir(wav_dir) if f.endswith('.wav')]
print(f"Found {len(wav_files)} audio files")

# Process each file
for wav_file in tqdm(wav_files, desc="Converting to mel-spectrograms"):
    try:
        # Load audio
        audio_path = os.path.join(wav_dir, wav_file)
        audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
        
        # Normalize
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        # Convert to tensor
        audio_tensor = torch.FloatTensor(audio).unsqueeze(0)
        
        # Generate mel-spectrogram
        mel = mel_spectrogram(
            audio_tensor, N_FFT, NUM_MELS, SAMPLE_RATE, 
            HOP_SIZE, WIN_SIZE, FMIN, FMAX, center=False
        )
        
        # Save as .npy file
        output_name = os.path.splitext(wav_file)[0] + '.npy'
        output_path = os.path.join(output_dir, output_name)
        np.save(output_path, mel.cpu().numpy())
        
    except Exception as e:
        print(f"Error processing {wav_file}: {e}")

print(f"Done! Saved {len(os.listdir(output_dir))} mel-spectrograms to {output_dir}")