"""Sample voices from pretrained models"""

import os
from pathlib import Path
from TTS.api import TTS


def sample_all_voices(
    test_text: str = "Hello! This is a sample of my voice. The quick brown fox jumps over the lazy dog. How do I sound?",
    output_dir: str = "data/samples/all",
    model_name: str = "tts_models/en/vctk/vits"
) -> None:
    """
    Generate samples for all available voices in a multi-speaker model.
    
    Args:
        test_text: Text to use for sampling
        output_dir: Directory to save samples
        model_name: Model to use
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("Loading VITS multi-speaker model...")
    tts = TTS(model_name=model_name)
    
    print(f"\nFound {len(tts.speakers)} speakers!")
    print("\nGenerating samples for all voices...")
    print("=" * 60)
    
    # Generate a sample for each speaker
    for i, speaker in enumerate(tts.speakers, 1):
        print(f"[{i}/{len(tts.speakers)}] Generating sample for speaker: {speaker}")
        
        output_file = output_path / f"{speaker}.wav"
        
        try:
            tts.tts_to_file(
                text=test_text,
                speaker=speaker,
                file_path=str(output_file)
            )
            print(f"    ✓ Saved: {output_file}")
        except Exception as e:
            print(f"    ✗ Error with {speaker}: {e}")
    
    print("\n" + "=" * 60)
    print(f"✅ Done! All samples saved to '{output_dir}' folder")
    print("\nListen to the samples and note your favorite speaker IDs!")


def sample_best_voices(
    test_text: str = "Hello! This is a sample of my voice. The quick brown fox jumps over the lazy dog. I hope you enjoy listening to this.",
    output_dir: str = "data/samples/best",
    model_name: str = "tts_models/en/vctk/vits"
) -> None:
    """
    Generate samples for a curated list of high-quality voices.
    
    Args:
        test_text: Text to use for sampling
        output_dir: Directory to save samples
        model_name: Model to use
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Curated list of the BEST quality voices
    best_voices = [
        # Male voices
        ("p267", "Male - Clear, professional, news anchor style"),
        ("p260", "Male - Deep, authoritative, documentary style"),
        ("p245", "Male - Smooth, warm, storytelling style"),
        ("p264", "Male - Young, energetic, casual"),
        ("p274", "Male - Mature, calm, audiobook narrator"),
        
        # Female voices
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
    
    print("Loading VITS model...")
    tts = TTS(model_name=model_name)
    
    print(f"\nGenerating samples for {len(best_voices)} carefully selected voices...")
    print("=" * 70)
    
    for i, (speaker, description) in enumerate(best_voices, 1):
        print(f"\n[{i}/{len(best_voices)}] {speaker}: {description}")
        
        output_file = output_path / f"{speaker}_{description.split('-')[0].strip().replace(' ', '_')}.wav"
        
        try:
            tts.tts_to_file(
                text=test_text,
                speaker=speaker,
                file_path=str(output_file)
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

