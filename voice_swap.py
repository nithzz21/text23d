# voice_swap_final.py - Complete Voice Swapping Script
import torch
import librosa
import soundfile as sf
import tempfile
import os
import argparse

def convert_voice(source_song, target_voice, output_path="converted_song.wav", topk=4):
    """
    Convert any source song to sound like the target voice
    
    Args:
        source_song: Path to source song (WAV, MP3, OGG, etc.)
        target_voice: Path to target voice sample (WAV, MP3, OGG, etc.)
        output_path: Where to save the converted audio
        topk: Number of nearest neighbors (default 4 works well)
    
    Returns:
        output_path: Path to the converted audio file
    """
    
    print("="*60)
    print("🎤 Voice Swapping with kNN-VC")
    print("="*60)
    
    # Helper function: Convert any audio to 16kHz WAV
    def to_16k_wav(file_path):
        print(f"  Loading: {os.path.basename(file_path)}")
        audio, sr = librosa.load(file_path, sr=16000)
        temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(temp.name, audio, 16000)
        return temp.name
    
    # Load kNN-VC model (downloads once, then caches)
    print("\n📥 Loading kNN-VC model (first time may take a few minutes)...")
    knn_vc = torch.hub.load('bshall/knn-vc', 'knn_vc', 
                            prematched=True, trust_repo=True, 
                            pretrained=True)
    print("   Model loaded!\n")
    
    # Process audio files
    print("📁 Processing audio files...")
    src_wav = to_16k_wav(source_song)
    ref_wav = to_16k_wav(target_voice)
    
    # Extract features using WavLM
    print("\n🔍 Extracting features from source song...")
    query_seq = knn_vc.get_features(src_wav)
    
    print("🔍 Extracting features from target voice...")
    matching_set = knn_vc.get_matching_set([ref_wav])
    
    # Perform voice conversion
    print("\n⚡ Converting voice (k={})...".format(topk))
    out_wav = knn_vc.match(query_seq, matching_set, topk=topk)
    
    # Save the result
    sf.write(output_path, out_wav.cpu().numpy(), 16000)
    print(f"\n✅ Conversion complete! Saved to: {output_path}")
    
    # Clean up temporary files
    try:
        os.unlink(src_wav)
        os.unlink(ref_wav)
    except:
        pass
    
    print("\n" + "="*60)
    print("🎵 The song now sounds like the target voice!")
    print("="*60)
    
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Swap voices using kNN-VC")
    parser.add_argument("--song", "-s", required=True, help="Path to source song")
    parser.add_argument("--voice", "-v", required=True, help="Path to target voice")
    parser.add_argument("--output", "-o", default="converted_song.wav", help="Output path")
    parser.add_argument("--topk", "-k", type=int, default=4, help="Number of neighbors (default: 4)")
    
    args = parser.parse_args()
    
    convert_voice(args.song, args.voice, args.output, args.topk)