# quick_swap.py - Run this and enter voice file path when prompted
import torch
import librosa
import soundfile as sf
import tempfile
import os

# Load model once (it stays loaded)
print("Loading model (first time may take a moment)...")
knn_vc = torch.hub.load('bshall/knn-vc', 'knn_vc', 
                        prematched=True, trust_repo=True, 
                        pretrained=True)
print("Model ready!\n")

def to_16k_wav(file_path):
    audio, sr = librosa.load(file_path, sr=16000)
    temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(temp.name, audio, 16000)
    return temp.name

# Your fixed source song
SOURCE_SONG = r"D:\Workspace\Mtech\Sem2\DL\Project\nallaru po.wav"

while True:
    print("\n" + "="*50)
    voice_path = input("Enter path to target voice file (or 'quit' to exit): ").strip()
    
    if voice_path.lower() == 'quit':
        print("Goodbye!")
        break
    
    if not os.path.exists(voice_path):
        print(f"File not found: {voice_path}")
        continue
    
    output_name = input("Output filename (default: output.wav): ").strip()
    if not output_name:
        output_name = "output.wav"
    
    try:
        src_wav = to_16k_wav(SOURCE_SONG)
        ref_wav = to_16k_wav(voice_path)
        
        print("Extracting features...")
        query_seq = knn_vc.get_features(src_wav)
        matching_set = knn_vc.get_matching_set([ref_wav])
        
        print("Converting voice...")
        out_wav = knn_vc.match(query_seq, matching_set, topk=4)
        
        sf.write(output_name, out_wav.cpu().numpy(), 16000)
        print(f"✅ Saved to: {output_name}")
        
        os.unlink(src_wav)
        os.unlink(ref_wav)
    except Exception as e:
        print(f"Error: {e}")