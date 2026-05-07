# voice_swap_ready.py - Complete working voice swap using pre-trained kNN-VC
import torch
import librosa
import soundfile as sf
import tempfile
import os

# ============================================
# YOUR FILE PATHS - UPDATE THESE
# ============================================
FRIEND_VOICE = r"D:\Workspace\Mtech\Sem2\DL\Project\test_voice.ogg"
SOURCE_SONG = r"D:\Workspace\Mtech\Sem2\DL\Project\HIFI-GAN\wavs_22k\EN-Tenor-1\Pharyngeal\Always Remember Us This Way\Control_Group\0000.wav"

# ============================================
# CONVERSION FUNCTION
# ============================================

def convert_voice(source_song, target_voice, output_path="converted_output.wav", topk=4):
    """
    Convert any source song to sound like the target voice
    
    Args:
        source_song: Path to source song (WAV, MP3, OGG, etc.)
        target_voice: Path to target voice sample (WAV, MP3, OGG, etc.)
        output_path: Where to save the converted audio
        topk: Number of nearest neighbors (default 4 works well)
    """
    
    print("="*60)
    print("🎤 Voice Swapping with kNN-VC")
    print("="*60)
    
    # Helper: Convert any audio to 16kHz WAV
    def to_16k_wav(file_path):
        print(f"  Loading: {os.path.basename(file_path)}")
        audio, sr = librosa.load(file_path, sr=16000)
        temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(temp.name, audio, 16000)
        return temp.name
    
    # Load kNN-VC model (downloads once, then uses cached version)
    print("\n📥 Loading kNN-VC model (using pre-trained vocoder)...")
    knn_vc = torch.hub.load('bshall/knn-vc', 'knn_vc', 
                            prematched=True, trust_repo=True, 
                            pretrained=True)
    print("   ✅ Model loaded! (Using pre-trained prematch_g_02500000.pt)")
    
    # Process audio files
    print("\n📁 Processing audio files...")
    src_wav = to_16k_wav(source_song)
    ref_wav = to_16k_wav(target_voice)
    
    # Extract features using WavLM
    print("\n🔍 Extracting features from source song...")
    query_seq = knn_vc.get_features(src_wav)
    
    print("🔍 Extracting features from target voice...")
    matching_set = knn_vc.get_matching_set([ref_wav])
    
    # Perform voice conversion using kNN matching
    print(f"\n⚡ Converting voice (k={topk})...")
    print("   This uses the pre-trained HiFi-GAN vocoder")
    print("   (prematch_g_02500000.pt - adapted for WavLM features)")
    out_wav = knn_vc.match(query_seq, matching_set, topk=topk)
    
    # Save the result
    sf.write(output_path, out_wav.cpu().numpy(), 16000)
    print(f"\n✅ Conversion complete!")
    print(f"   Saved to: {output_path}")
    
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


# ============================================
# RUN THE CONVERSION
# ============================================

if __name__ == "__main__":
    print("\n" + "🎯"*30)
    print("\nConverting: Tenor Song → Friend's Voice")
    print("🎯"*30 + "\n")
    
    result = convert_voice(
        source_song=SOURCE_SONG,
        target_voice=FRIEND_VOICE,
        output_path="friend_sings_tenor.wav",
        topk=4
    )
    
    print(f"\n🎉 Done! Listen to: {result}")