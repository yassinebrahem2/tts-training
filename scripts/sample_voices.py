#!/usr/bin/env python3
"""Sample voices from pretrained multi-speaker models"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference import sample_all_voices, sample_best_voices


def main():
    parser = argparse.ArgumentParser(description="Sample voices from pretrained models")
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["all", "best"],
        default="best",
        help="Sample all voices or only best ones (default: best)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: data/samples/all or data/samples/best)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="tts_models/en/vctk/vits",
        help="Model name to use"
    )
    
    args = parser.parse_args()
    
    # Set default output dir based on mode
    if args.output_dir is None:
        args.output_dir = f"data/samples/{args.mode}"
    
    print("=" * 70)
    print("Voice Sampling")
    print("=" * 70 + "\n")
    
    if args.mode == "all":
        sample_all_voices(output_dir=args.output_dir, model_name=args.model)
    else:
        sample_best_voices(output_dir=args.output_dir, model_name=args.model)


if __name__ == "__main__":
    main()

