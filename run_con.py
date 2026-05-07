# run_my_conversion.py - Run with your specific files
from voice_swap import convert_voice

# Your files
FRIEND_VOICE = r"D:\Workspace\Mtech\Sem2\DL\Project\test_voice.ogg"
SOURCE_SONG = r"D:\Workspace\Mtech\Sem2\DL\Project\HIFI-GAN\wavs_22k\EN-Alto-2\Pharyngeal\All of Me\Pharyngeal_Group\0001.wav"

# Convert!
convert_voice(
    source_song=SOURCE_SONG,
    target_voice=FRIEND_VOICE,
    output_path="friend_sings_tenor.wav",
    topk=4
)

print("\n🎉 Done! Listen to 'friend_sings_tenor.wav'")