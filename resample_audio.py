# resample_audio.py
import os
import librosa
import soundfile as sf
from tqdm import tqdm

# Paths
input_dir = "wavs"
output_dir = "wavs_22k"
target_sr = 22050

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Get all wav files
wav_files = [f for f in os.listdir(input_dir) if f.endswith('.wav')]
print(f"Found {len(wav_files)} audio files")

# Resample each file
for wav_file in tqdm(wav_files, desc="Resampling to 22050 Hz"):
    input_path = os.path.join(input_dir, wav_file)
    output_path = os.path.join(output_dir, wav_file)
    
    try:
        # Load and resample
        audio, sr = librosa.load(input_path, sr=target_sr)
        
        # Save
        sf.write(output_path, audio, target_sr)
        
    except Exception as e:
        print(f"Error processing {wav_file}: {e}")

print(f"Done! Resampled files saved to {output_dir}")

# Count files
count = len(os.listdir(output_dir))
print(f"Total resampled files: {count}")