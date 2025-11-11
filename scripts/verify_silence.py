#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verify that dataset audio chunks end with trailing silence.

This script checks that audio files in the dataset have proper trailing silence,
which is important for natural-sounding TTS training data.
"""

import sys
import argparse
import json
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.audio_verification import verify_dataset_silence


def format_report(stats: dict, verbose: bool = False) -> str:
    """Format verification statistics into a readable report."""
    lines = []
    
    lines.append("\n" + "="*70)
    lines.append("  SILENCE VERIFICATION REPORT")
    lines.append("="*70)
    
    if stats.get("error"):
        lines.append(f"\n❌ Error: {stats['error']}")
        return "\n".join(lines)
    
    lines.append(f"\n📊 Statistics:")
    lines.append(f"   Total files checked: {stats['checked_files']}")
    lines.append(f"   Passed (starts & ends with silence ≥50ms): {stats['passed']}")
    lines.append(f"   Failed (missing/inadequate silence): {stats['failed']}")
    lines.append(f"   Pass rate: {stats['pass_rate']:.1f}%")
    
    if verbose and stats.get("results"):
        lines.append("\n📋 Detailed Results (first 10):")
        for i, result in enumerate(stats["results"][:10]):
            status = "✅" if result["meets_minimum"] else "❌"
            error_mark = f" [Error: {result['error']}]" if result.get("error") else ""
            issues = ", ".join(result.get("issues", [])) if result.get("issues") else "none"
            lines.append(
                f"   {status} {result['file']}: "
                f"leading={result.get('leading_silence_ms', 0)}ms, "
                f"trailing={result.get('trailing_silence_ms', 0)}ms "
                f"({result['duration_ms']}ms total, issues: {issues}){error_mark}"
            )
        
        if len(stats["results"]) > 10:
            lines.append(f"   ... and {len(stats['results']) - 10} more files")
    
    # Show failures if not verbose
    if not verbose and stats.get("results"):
        failures = [r for r in stats["results"] if not r.get("meets_minimum") and not r.get("error")]
        if failures:
            lines.append(f"\n⚠️  Files with inadequate silence ({len(failures)}):")
            for result in failures[:10]:
                issues = ", ".join(result.get("issues", []))
                lines.append(
                    f"   • {result['file']}: {issues} "
                    f"(leading: {result.get('leading_silence_ms', 0)}ms, "
                    f"trailing: {result.get('trailing_silence_ms', 0)}ms)"
                )
            if len(failures) > 10:
                lines.append(f"   ... and {len(failures) - 10} more")
    
    lines.append("\n" + "="*70)
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Verify that dataset audio chunks start and end with silence"
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/datasets/my_dataset",
        help="Path to dataset directory (default: data/datasets/my_dataset)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dataset.json",
        help="Path to dataset config file (default: configs/dataset.json)"
    )
    parser.add_argument(
        "--silence-thresh",
        type=int,
        default=None,
        help="Silence threshold in dB (default: read from config)"
    )
    parser.add_argument(
        "--min-silence-len",
        type=int,
        default=None,
        help="Minimum silence length to detect in ms (default: read from config)"
    )
    parser.add_argument(
        "--min-expected",
        type=int,
        default=50,
        help="Minimum expected silence for validation in ms (default: 50)"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Only check first N files (for quick testing)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed results for all files"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON"
    )
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset)
    
    if not dataset_path.exists():
        print(f"\n❌ ERROR: Dataset directory not found: {dataset_path}")
        sys.exit(1)
    
    # Load config file to get silence detection parameters
    config_path = Path(args.config)
    silence_thresh_db = args.silence_thresh
    min_silence_len_ms = args.min_silence_len
    
    if config_path.exists():
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # Use config values if not overridden by command line
            if silence_thresh_db is None:
                silence_thresh_db = config.get("silence_thresh_db", -60)
            if min_silence_len_ms is None:
                min_silence_len_ms = config.get("min_silence_len_ms", 20)
            
            print(f"✓ Loaded config from: {config_path}")
        except Exception as e:
            print(f"⚠️  Warning: Could not load config file: {e}")
            print(f"   Using default values")
            if silence_thresh_db is None:
                silence_thresh_db = -60
            if min_silence_len_ms is None:
                min_silence_len_ms = 20
    else:
        print(f"⚠️  Config file not found: {config_path}")
        print(f"   Using default values")
        if silence_thresh_db is None:
            silence_thresh_db = -60
        if min_silence_len_ms is None:
            min_silence_len_ms = 20
    
    print("\n🔍 Verifying silence in audio chunks...")
    print(f"   Dataset: {dataset_path}")
    print(f"   Silence threshold: {silence_thresh_db}dB")
    print(f"   Min silence length: {min_silence_len_ms}ms")
    
    if args.sample:
        print(f"   Sample size: {args.sample} files")
    
    # Run verification
    stats = verify_dataset_silence(
        dataset_dir=dataset_path,
        silence_thresh_db=silence_thresh_db,
        min_silence_len_ms=min_silence_len_ms,
        min_expected_silence_ms=args.min_expected,
        sample_size=args.sample
    )
    
    # Output results
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        report = format_report(stats, verbose=args.verbose)
        print(report)
        
        # Exit with error code if failures found
        if stats.get("failed", 0) > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()

