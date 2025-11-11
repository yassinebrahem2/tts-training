from TTS.api import TTS
import os

# Create output directory
output_dir = "best_voice_samples"
os.makedirs(output_dir, exist_ok=True)

# Test text
test_text = "Hello! This is a sample of my voice. The quick brown fox jumps over the lazy dog. I hope you enjoy listening to this."

print("Loading VITS model...")
tts = TTS(model_name="tts_models/en/vctk/vits")

# Curated list of the BEST quality voices
# Format: (speaker_id, description)
best_voices = [
    # Male voices - excellent quality
    ("p267", "Male - Clear, professional, news anchor style"),
    ("p260", "Male - Deep, authoritative, documentary style"),
    ("p245", "Male - Smooth, warm, storytelling style"),
    ("p264", "Male - Young, energetic, casual"),
    ("p274", "Male - Mature, calm, audiobook narrator"),
    
    # Female voices - excellent quality  
    ("p230", "Female - Natural, conversational, friendly"),
    ("p243", "Female - Expressive, dynamic, engaging"),
    ("p244", "Female - Professional, clear, corporate"),
    ("p250", "Female - Warm, pleasant, customer service"),
    ("p225", "Female - Young, bright, enthusiastic"),
    
    # Additional great options
    ("p262", "Female - Mature, elegant, sophisticated"),
    ("p293", "Female - Energetic, upbeat, commercial"),
    ("p272", "Male - British, distinguished, classic"),
    ("p304", "Male - American, versatile, general purpose"),
]

print(f"\nGenerating samples for {len(best_voices)} carefully selected voices...")
print("=" * 70)

for i, (speaker, description) in enumerate(best_voices, 1):
    print(f"\n[{i}/{len(best_voices)}] {speaker}: {description}")
    
    output_file = os.path.join(output_dir, f"{speaker}_{description.split('-')[0].strip().replace(' ', '_')}.wav")
    
    try:
        tts.tts_to_file(
            text=test_text,
            speaker=speaker,
            file_path=output_file
        )
        print(f"    ✓ Saved: {output_file}")
    except Exception as e:
        print(f"    ✗ Error: {e}")

print("\n" + "=" * 70)
print(f"✅ Done! Samples saved to '{output_dir}' folder")
print("\n🎧 QUICK RECOMMENDATIONS:")
print("   📻 News/Professional: p267, p244, p260")
print("   📖 Audiobook/Storytelling: p274, p245, p230")
print("   🎬 Commercial/Ads: p293, p264, p225")
print("   🎙️ Podcast/Conversational: p230, p243, p267")
print("\n💡 TIP: Listen in order and note which ones you like best!")
