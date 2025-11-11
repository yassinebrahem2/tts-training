#!/usr/bin/env python3
"""Clone voice using XTTS zero-shot voice cloning"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference import clone_voice


def main():
    parser = argparse.ArgumentParser(description="Clone voice using XTTS zero-shot mode")
    
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Text to synthesize"
    )
    parser.add_argument(
        "--speaker-wav",
        type=str,
        required=True,
        help="Path to speaker voice sample (.wav file)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/audio/cloned_voice.wav",
        help="Output audio file path (default: outputs/audio/cloned_voice.wav)"
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Language code (default: en)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="tts_models/multilingual/multi-dataset/xtts_v2",
        help="XTTS model name"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Voice Cloning with XTTS")
    print("=" * 70 + "\n")
    
    # Validate speaker file exists
    if not Path(args.speaker_wav).exists():
        print(f"❌ Speaker file not found: {args.speaker_wav}")
        sys.exit(1)
    
    print(f"Text: {args.text}")
    print(f"Speaker sample: {args.speaker_wav}")
    print(f"Output: {args.output}\n")
    
    try:
        output_file = clone_voice(
            text=args.text,
            speaker_wav=args.speaker_wav,
            output_path=args.output,
            language=args.language,
            model_name=args.model
        )
        
        print(f"\n✅ Success! Audio saved to: {output_file}")
        print("\n💡 Tip: You can use any audio file from your dataset:")
        print("   python scripts/clone_voice.py --text 'Your text here' --speaker-wav data/datasets/my_dataset/wavs/audio_00000.wav")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

