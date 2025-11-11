from TTS.api import TTS
import os

# Create output directory for samples
output_dir = "voice_samples"
os.makedirs(output_dir, exist_ok=True)

# Test text - make it interesting to hear different voices
test_text = "Hello! This is a sample of my voice. The quick brown fox jumps over the lazy dog. How do I sound?"

print("Loading VITS multi-speaker model...")
tts = TTS(model_name="tts_models/en/vctk/vits")

print(f"\nFound {len(tts.speakers)} speakers!")
print("\nGenerating samples for all voices...")
print("=" * 60)

# Generate a sample for each speaker
for i, speaker in enumerate(tts.speakers, 1):
    print(f"[{i}/{len(tts.speakers)}] Generating sample for speaker: {speaker}")
    
    output_file = os.path.join(output_dir, f"{speaker}.wav")
    
    try:
        tts.tts_to_file(
            text=test_text,
            speaker=speaker,
            file_path=output_file
        )
        print(f"    ✓ Saved: {output_file}")
    except Exception as e:
        print(f"    ✗ Error with {speaker}: {e}")

print("\n" + "=" * 60)
print(f"✅ Done! All samples saved to '{output_dir}' folder")
print("\nListen to the samples and note your favorite speaker IDs!")
print("\n📝 RECOMMENDED VOICES TO TRY FIRST:")
print("   - p267 (male, clear)")
print("   - p230 (female, natural)")
print("   - p260 (male, deep)")
print("   - p243 (female, expressive)")
print("   - p245 (male, smooth)")
