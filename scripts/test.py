#!/usr/bin/env python3
"""Test fine-tuned TTS model"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference import find_latest_model, test_model


def main():
    parser = argparse.ArgumentParser(description="Test fine-tuned TTS model")
    
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models/finetuned",
        help="Directory containing trained models (default: models/finetuned)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/audio",
        help="Directory to save test outputs (default: outputs/audio)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Specific model checkpoint path (optional, auto-detects if not provided)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Specific config path (optional, auto-detects if not provided)"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("TTS Model Testing Script")
    print("=" * 70 + "\n")
    
    # Find or use specified model
    if args.model and args.config:
        model_path = args.model
        config_path = args.config
        training_dir = None
        print(f"Using specified model: {model_path}")
        print(f"Using specified config: {config_path}")
    else:
        model_path, config_path, training_dir = find_latest_model(args.model_dir)
        
        if not model_path:
            print("Failed to find model")
            return
    
    print()
    
    # Test model
    success = test_model(model_path, config_path, output_dir=args.output_dir)
    
    if success:
        print("\n" + "=" * 70)
        print("Testing completed!")
        print("=" * 70)
        print(f"\nGenerated audio files are in: {args.output_dir}/")
        print("You can now listen to them to evaluate model quality")
        print("\nTips for evaluation:")
        print("  - Check for naturalness and clarity")
        print("  - Listen for pronunciation accuracy")
        print("  - Note any artifacts or robotic sound")
        print("  - Compare similarity to your training voice")
    else:
        print("\nTesting encountered errors - check output above")


if __name__ == "__main__":
    main()

