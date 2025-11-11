from TTS.api import TTS

print("Initializing VITS model...")
tts = TTS(model_name="tts_models/en/vctk/vits")

print("Available speakers:")
print(tts.speakers)

print("\nGenerating speech with speaker p267...")
tts.tts_to_file(
    text="The quick brown fox jumps over the lazy dog. This is a test of voice quality.",
    speaker="p267",
    file_path="vits_p267.wav"
)

print("Done! Check vits_p267.wav")

# Try another voice
print("\nGenerating speech with speaker p230...")
tts.tts_to_file(
    text="The quick brown fox jumps over the lazy dog. This is a test of voice quality.",
    speaker="p230",
    file_path="vits_p230.wav"
)

print("Done! Check vits_p230.wav")