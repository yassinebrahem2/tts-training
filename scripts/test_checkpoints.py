#!/usr/bin/env python3
"""Test multiple checkpoints with the same text"""

import sys
import argparse
import torch
from pathlib import Path
from TTS.utils.synthesizer import Synthesizer


def generate_audio_from_checkpoint(checkpoint_path: str, config_path: str, text: str, output_path: str) -> bool:
    """Generate audio from a specific checkpoint"""
    try:
        print(f"\nLoading checkpoint: {Path(checkpoint_path).name}")
        use_cuda = torch.cuda.is_available()
        synthesizer = Synthesizer(
            tts_checkpoint=checkpoint_path,
            tts_config_path=config_path,
            use_cuda=use_cuda
        )
        
        print(f"  Generating audio...")
        wav = synthesizer.tts(text=text)
        
        # Save to file
        synthesizer.save_wav(wav=wav, path=output_path)
        print(f"  ✓ Saved: {output_path}")
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Test multiple checkpoints with the same text")
    
    parser.add_argument(
        "--text",
        type=str,
        default="Hello, this is a test of my fine-tuned voice model at different training stages.",
        help="Text to synthesize"
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        help="Checkpoint numbers (e.g., 30000 31000 32000)"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="backup/finetune_custom-November-15-2025_01+23AM-774d5f4",
        help="Directory containing checkpoints and config"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/checkpoint_comparison",
        help="Output directory for audio files"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Checkpoint Comparison Test")
    print("=" * 70 + "\n")
    
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    config_path = model_dir / "config.json"
    
    if not config_path.exists():
        print(f"❌ Config not found: {config_path}")
        sys.exit(1)
    
    print(f"Model directory: {model_dir}")
    print(f"Config: {config_path}")
    print(f"Output directory: {output_dir}")
    print(f"Text: {args.text}")
    print(f"\nDevice: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("\n" + "=" * 70)
    
    success_count = 0
    total_count = 0
    
    for checkpoint_num in args.checkpoints:
        total_count += 1
        checkpoint_path = model_dir / f"checkpoint_{checkpoint_num}.pth"
        
        if not checkpoint_path.exists():
            print(f"\n❌ Checkpoint not found: {checkpoint_path}")
            continue
        
        output_file = output_dir / f"checkpoint_{checkpoint_num}.wav"
        
        if generate_audio_from_checkpoint(
            str(checkpoint_path),
            str(config_path),
            args.text,
            str(output_file)
        ):
            success_count += 1
    
    print("\n" + "=" * 70)
    print(f"Completed: {success_count}/{total_count} checkpoints processed")
    print("=" * 70)
    print(f"\n✅ Audio files saved to: {output_dir}/")
    print("\nYou can now compare the audio quality across different training stages!")


if __name__ == "__main__":
    main()
