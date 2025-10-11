"""
Use your custom voice with XTTS voice cloning!
No training needed - instant results!
"""

from TTS.api import TTS

print("Loading XTTS model...")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")

# Your text - CHANGE THIS!
text = """
Hello! This is my custom voice. I can say anything you want me to say.
The quick brown fox jumps over the lazy dog.
This is absolutely amazing!
"""

print("Generating speech with your voice...")
tts.tts_to_file(
    text=text.strip(),
    speaker_wav="tts_dataset\wavs\audio_00000.wav",  # Your voice sample
    language="en",
    file_path="my_voice_output.wav"
)

print("✅ Done! Check: my_voice_output.wav")

# Want to try different voice samples? Use any file from:
# tts_dataset\wavs/
