#!/usr/bin/env python3
"""
Analyze phoneme coverage in the dataset to identify gaps.
"""
import os
import json
from collections import Counter
from phonemizer import phonemize
from pathlib import Path

# Path to metadata file
METADATA_PATH = "data/datasets/my_dataset/metadata.csv"
OUTPUT_FILE = "phoneme_coverage.txt"

def load_transcriptions():
    """Load transcriptions from metadata.csv"""
    transcriptions = []
    
    if not os.path.exists(METADATA_PATH):
        print(f"Error: {METADATA_PATH} not found")
        return transcriptions
    
    with open(METADATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) >= 2:
                # Format: wavs/filename.wav|text
                text = parts[1]
                transcriptions.append(text)
    
    print(f"Loaded {len(transcriptions)} transcriptions")
    return transcriptions

def analyze_phoneme_coverage(transcriptions):
    """Analyze phoneme coverage from transcriptions"""
    print("\nAnalyzing phoneme coverage...")
    
    # Phonemize all text
    all_text = " ".join(transcriptions)
    
    # Convert to phonemes
    phonemes = phonemize(
        all_text,
        language='en-us',
        backend='espeak',
        strip=True,
        preserve_punctuation=False
    )
    
    # Count individual phonemes
    phoneme_counter = Counter()
    for char in phonemes:
        if char != ' ':  # Skip spaces
            phoneme_counter[char] += 1
    
    return phoneme_counter

def write_report(phoneme_counter):
    """Write phoneme coverage report"""
    # Sort by frequency (most common first)
    sorted_phonemes = phoneme_counter.most_common()
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write("PHONEME COVERAGE ANALYSIS\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total unique phonemes: {len(sorted_phonemes)}\n")
        f.write(f"Total phoneme occurrences: {sum(phoneme_counter.values())}\n\n")
        
        # Write sorted list
        f.write("COUNT\tPHONEME\n")
        f.write("-" * 50 + "\n")
        for phoneme, count in sorted_phonemes:
            f.write(f"{count}\t{phoneme}\n")
        
        # Identify gaps (phonemes with < 20 occurrences)
        f.write("\n" + "=" * 50 + "\n")
        f.write("PHONEMES WITH < 20 OCCURRENCES (GAPS):\n")
        f.write("=" * 50 + "\n")
        
        gaps = [(phoneme, count) for phoneme, count in sorted_phonemes if count < 20]
        
        if gaps:
            for phoneme, count in gaps:
                f.write(f"{count}\t{phoneme}\n")
        else:
            f.write("No gaps found! All phonemes have >= 20 occurrences.\n")
    
    print(f"\nReport written to: {OUTPUT_FILE}")
    
    # Print summary to console
    print(f"\nSUMMARY:")
    print(f"  Total unique phonemes: {len(sorted_phonemes)}")
    print(f"  Total phoneme occurrences: {sum(phoneme_counter.values())}")
    
    gaps = [(phoneme, count) for phoneme, count in sorted_phonemes if count < 20]
    if gaps:
        print(f"  ⚠️  Phonemes with < 20 occurrences: {len(gaps)}")
        print(f"\n  Gap phonemes:")
        for phoneme, count in gaps:
            print(f"    {phoneme}: {count} occurrences")
    else:
        print(f"  ✓ No gaps found! All phonemes have >= 20 occurrences.")

def main():
    print("=" * 50)
    print("PHONEME COVERAGE ANALYZER")
    print("=" * 50)
    
    # Load transcriptions
    transcriptions = load_transcriptions()
    
    if not transcriptions:
        print("No transcriptions found. Exiting.")
        return
    
    # Analyze phoneme coverage
    phoneme_counter = analyze_phoneme_coverage(transcriptions)
    
    # Write report
    write_report(phoneme_counter)

if __name__ == "__main__":
    main()
