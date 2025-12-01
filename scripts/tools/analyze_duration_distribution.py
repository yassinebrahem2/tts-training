#!/usr/bin/env python3
"""
Analyze audio duration distribution for TTS training.
Checks if dataset meets optimal VITS distribution requirements.
"""

import os
from pathlib import Path
from pydub import AudioSegment
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


def analyze_duration_distribution(dataset_dir):
    """Analyze duration distribution of audio files"""
    wavs_dir = Path(dataset_dir) / "wavs"
    
    if not wavs_dir.exists():
        print(f"❌ Error: Directory not found: {wavs_dir}")
        return
    
    wav_files = sorted(list(wavs_dir.glob("*.wav")))
    
    if not wav_files:
        print(f"❌ Error: No WAV files found in {wavs_dir}")
        return
    
    print("="*80)
    print("AUDIO DURATION DISTRIBUTION ANALYSIS")
    print("="*80)
    print(f"\nDataset: {dataset_dir}")
    print(f"Total files: {len(wav_files)}")
    print("\nAnalyzing durations...\n")
    
    # Duration buckets (in seconds)
    buckets = {
        "0-2s": (0, 2),
        "2-4s": (2, 4),
        "4-7s": (4, 7),
        "7-10s": (7, 10),
        "10-15s": (10, 15),
        "15+s": (15, float('inf'))
    }
    
    bucket_counts = defaultdict(int)
    durations = []
    
    # Analyze each file
    for wav_path in wav_files:
        try:
            audio = AudioSegment.from_wav(str(wav_path))
            duration_sec = len(audio) / 1000.0
            durations.append(duration_sec)
            
            # Classify into bucket
            for bucket_name, (min_dur, max_dur) in buckets.items():
                if min_dur <= duration_sec < max_dur:
                    bucket_counts[bucket_name] += 1
                    break
        except Exception as e:
            print(f"⚠️  Error reading {wav_path.name}: {e}")
            continue
    
    if not durations:
        print("❌ No valid audio files analyzed")
        return
    
    total_files = len(durations)
    
    # Calculate statistics
    avg_duration = sum(durations) / len(durations)
    min_duration = min(durations)
    max_duration = max(durations)
    total_duration_sec = sum(durations)
    total_hours = int(total_duration_sec // 3600)
    total_minutes = int((total_duration_sec % 3600) // 60)
    total_seconds = int(total_duration_sec % 60)
    
    print("="*80)
    print("DURATION STATISTICS")
    print("="*80)
    print(f"\nTotal clips analyzed: {total_files}")
    print(f"Total dataset length: {total_hours}h {total_minutes}m {total_seconds}s ({total_duration_sec:.1f} seconds)")
    print(f"Average duration: {avg_duration:.2f} seconds")
    print(f"Shortest clip: {min_duration:.2f} seconds")
    print(f"Longest clip: {max_duration:.2f} seconds")
    
    # Print distribution
    print("\n" + "="*80)
    print("DURATION DISTRIBUTION")
    print("="*80)
    print(f"\n{'Duration Range':<15} {'Count':<10} {'Percentage':<12} {'Bar':<30}")
    print("-" * 80)
    
    for bucket_name in ["0-2s", "2-4s", "4-7s", "7-10s", "10-15s", "15+s"]:
        count = bucket_counts[bucket_name]
        percentage = (count / total_files) * 100
        bar_length = int(percentage / 2)  # Scale to fit
        bar = "█" * bar_length
        print(f"{bucket_name:<15} {count:<10} {percentage:>6.1f}%      {bar}")
    
    # VITS Optimal Distribution
    print("\n" + "="*80)
    print("COMPARISON WITH VITS OPTIMAL DISTRIBUTION")
    print("="*80)
    
    # Define optimal ranges
    vits_optimal = {
        "2-4s": 30,
        "4-7s": 40,
        "7-10s": 25,
        "10-15s": 5
    }
    
    print(f"\n{'Range':<15} {'Your %':<12} {'Optimal %':<12} {'Difference':<15} {'Status'}")
    print("-" * 80)
    
    issues = []
    warnings_list = []
    
    for range_name, optimal_pct in vits_optimal.items():
        actual_count = bucket_counts[range_name]
        actual_pct = (actual_count / total_files) * 100
        diff = actual_pct - optimal_pct
        
        # Determine status
        if abs(diff) <= 5:
            status = "✅ Good"
        elif abs(diff) <= 10:
            status = "⚠️  Acceptable"
            warnings_list.append(f"{range_name}: {actual_pct:.1f}% (optimal: {optimal_pct}%)")
        else:
            status = "❌ Issue"
            issues.append(f"{range_name}: {actual_pct:.1f}% (optimal: {optimal_pct}%)")
        
        diff_str = f"{diff:+.1f}%"
        print(f"{range_name:<15} {actual_pct:>6.1f}%      {optimal_pct:>6.1f}%      {diff_str:<15} {status}")
    
    # Check for clips outside optimal range
    short_clips = bucket_counts["0-2s"]
    long_clips = bucket_counts["15+s"]
    
    if short_clips > 0:
        short_pct = (short_clips / total_files) * 100
        print(f"\n⚠️  Found {short_clips} clips < 2s ({short_pct:.1f}%) - Too short for optimal training")
    
    if long_clips > 0:
        long_pct = (long_clips / total_files) * 100
        print(f"⚠️  Found {long_clips} clips > 15s ({long_pct:.1f}%) - May be too long")
    
    # Overall assessment
    print("\n" + "="*80)
    print("OVERALL ASSESSMENT")
    print("="*80)
    
    if not issues and not warnings_list:
        print("\n✅ EXCELLENT DISTRIBUTION")
        print("   Your dataset closely matches VITS optimal distribution!")
    elif not issues:
        print("\n⚠️  ACCEPTABLE DISTRIBUTION")
        print("   Minor deviations from optimal, but should work well:")
        for warning in warnings_list:
            print(f"   • {warning}")
    else:
        print("\n❌ DISTRIBUTION ISSUES DETECTED")
        print("   Significant deviations from optimal distribution:")
        for issue in issues:
            print(f"   • {issue}")
    
    # Recommendations
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    # Check if heavily skewed
    if bucket_counts["2-4s"] < total_files * 0.2:
        print("\n📌 Too few 2-4s clips (need ~30%)")
        print("   → Consider splitting longer clips or adjusting segmentation params")
    
    if bucket_counts["4-7s"] < total_files * 0.3:
        print("\n📌 Too few 4-7s clips (need ~40%)")
        print("   → This is the core range for VITS - adjust max_phrase_length_ms")
    
    if bucket_counts["7-10s"] > total_files * 0.35:
        print("\n📌 Too many 7-10s clips (need ~25%)")
        print("   → Consider reducing max_phrase_length_ms in dataset.json")
    
    if short_clips > total_files * 0.1:
        print("\n📌 Too many clips < 2s")
        print("   → Increase min_phrase_length_ms in dataset.json")
    
    if long_clips > total_files * 0.1:
        print("\n📌 Too many clips > 15s")
        print("   → Decrease max_phrase_length_ms in dataset.json")
    
    # Current config info
    print("\n📋 Your current dataset.json settings:")
    try:
        import json
        config_path = Path("configs/dataset.json")
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
                print(f"   min_phrase_length_ms: {config.get('min_phrase_length_ms', 'N/A')}")
                print(f"   max_phrase_length_ms: {config.get('max_phrase_length_ms', 'N/A')}")
    except:
        pass
    
    print("\n" + "="*80)


def main():
    import sys
    
    dataset_dir = "data/datasets/my_dataset"
    
    if len(sys.argv) > 1:
        dataset_dir = sys.argv[1]
    
    analyze_duration_distribution(dataset_dir)


if __name__ == "__main__":
    main()
