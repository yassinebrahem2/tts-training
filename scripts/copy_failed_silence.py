#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copy audio files that failed silence verification to a folder for manual review.
"""

import sys
import argparse
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.audio_verification import verify_dataset_silence
import shutil


def main():
    parser = argparse.ArgumentParser(
        description="Copy failed silence verification files for manual review"
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/datasets/my_dataset",
        help="Path to dataset directory (default: data/datasets/my_dataset)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/datasets/my_dataset/failed_silence_review",
        help="Output directory for failed files (default: data/datasets/my_dataset/failed_silence_review)"
    )
    parser.add_argument(
        "--silence-thresh",
        type=int,
        default=-60,
        help="Silence threshold in dB (default: -60)"
    )
    parser.add_argument(
        "--min-silence-len",
        type=int,
        default=20,
        help="Minimum silence length to detect in ms (default: 20)"
    )
    parser.add_argument(
        "--min-expected",
        type=int,
        default=50,
        help="Minimum expected silence for validation in ms (default: 50)"
    )
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset)
    output_path = Path(args.output)
    
    if not dataset_path.exists():
        print(f"\n❌ ERROR: Dataset directory not found: {dataset_path}")
        sys.exit(1)
    
    # Read metadata.csv to get transcripts
    metadata_path = dataset_path / "metadata.csv"
    transcripts = {}
    if metadata_path.exists():
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if '|' in line:
                    parts = line.split('|', 1)
                    if len(parts) == 2:
                        filename, text = parts
                        transcripts[filename] = text
    
    print("\n🔍 Verifying silence in audio chunks...")
    
    # Run verification
    stats = verify_dataset_silence(
        dataset_dir=dataset_path,
        silence_thresh_db=args.silence_thresh,
        min_silence_len_ms=args.min_silence_len,
        min_expected_silence_ms=args.min_expected
    )
    
    # Find failed files
    failed_files = [
        r for r in stats.get("results", [])
        if not r.get("meets_minimum", False) or r.get("error")
    ]
    
    if not failed_files:
        print("\n✅ All files passed! No files to copy.")
        return
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Copy failed files
    wavs_dir = dataset_path / "wavs"
    copied = 0
    
    print(f"\n📋 Found {len(failed_files)} files that failed verification")
    print(f"📁 Copying to: {output_path}")
    
    for result in failed_files:
        filename = result["file"]
        src_file = wavs_dir / filename
        
        if not src_file.exists():
            print(f"⚠️  File not found: {filename}")
            continue
        
        dst_file = output_path / filename
        shutil.copy2(src_file, dst_file)
        copied += 1
        
        # Get transcript from metadata
        transcript = transcripts.get(filename, "Transcript not found")
        
        # Get issues (whether it starts with sound or ends with sound)
        issues = result.get("issues", [])
        issue_description = ", ".join(issues) if issues else "none"
        
        # Also create a text file with the verification details
        info_file = output_path / f"{filename}.info.txt"
        with open(info_file, 'w', encoding='utf-8') as f:
            f.write(f"File: {filename}\n")
            f.write(f"Transcript: {transcript}\n")
            f.write(f"Duration: {result['duration_ms']}ms\n")
            f.write(f"Leading silence: {result.get('leading_silence_ms', 0)}ms\n")
            f.write(f"Trailing silence: {result.get('trailing_silence_ms', 0)}ms\n")
            f.write(f"Issues: {issue_description}\n")
            f.write(f"Meets minimum (≥{args.min_expected}ms): {result['meets_minimum']}\n")
            if result.get("error"):
                f.write(f"Error: {result['error']}\n")
    
    print(f"\n✅ Copied {copied} files to {output_path}")
    print(f"\n💡 Review these files manually to determine if they should pass:")
    print(f"   1. Listen to each file")
    print(f"   2. Check if they end naturally or are cut off")
    print(f"   3. Update detection logic if needed")


if __name__ == "__main__":
    main()

