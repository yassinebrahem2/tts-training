#!/usr/bin/env python3
"""
Test script for audio concatenation functionality.
Tests the concatenation module with sample audio files.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.concatenate import (
    get_audio_files,
    concatenate_audio_chunks,
    validate_concatenation_config,
    cleanup_concatenated_files
)


def test_config_validation():
    """Test configuration validation"""
    print("="*70)
    print("TEST 1: Configuration Validation")
    print("="*70)
    
    # Test valid config
    valid_config = {
        "input_dir": "data/raw",
        "temp_output_dir": "data/raw/concatenated",
        "target_chunk_duration_minutes": 60,
        "silence_between_files_ms": 500
    }
    
    print("\n✓ Testing valid config...")
    result = validate_concatenation_config(valid_config)
    print(f"  Result: {'PASS' if result else 'FAIL'}")
    
    # Test invalid config (missing field)
    invalid_config = {
        "input_dir": "data/raw"
        # Missing temp_output_dir
    }
    
    print("\n✓ Testing invalid config (missing field)...")
    result = validate_concatenation_config(invalid_config)
    print(f"  Result: {'FAIL (expected)' if not result else 'PASS (unexpected)'}")
    
    # Test invalid config (non-existent directory)
    nonexistent_config = {
        "input_dir": "nonexistent_directory",
        "temp_output_dir": "data/raw/concatenated",
        "target_chunk_duration_minutes": 60
    }
    
    print("\n✓ Testing invalid config (non-existent directory)...")
    result = validate_concatenation_config(nonexistent_config)
    print(f"  Result: {'FAIL (expected)' if not result else 'PASS (unexpected)'}")
    
    print("\n" + "="*70)
    print("✅ Configuration validation tests complete\n")


def test_get_audio_files():
    """Test audio file discovery"""
    print("="*70)
    print("TEST 2: Audio File Discovery")
    print("="*70)
    
    test_dir = Path("data/raw")
    
    if not test_dir.exists():
        print(f"\n⚠️  Test directory does not exist: {test_dir}")
        print("   Skipping file discovery test")
        return
    
    print(f"\n✓ Searching for audio files in: {test_dir}")
    
    try:
        # Test with WAV files
        wav_files = get_audio_files(str(test_dir), "*.wav", "filename")
        print(f"\n  Found {len(wav_files)} WAV file(s)")
        for f in wav_files[:3]:
            print(f"    • {f.name}")
        if len(wav_files) > 3:
            print(f"    ... and {len(wav_files) - 3} more")
        
        # Test with MP3 files
        mp3_files = get_audio_files(str(test_dir), "*.mp3", "filename")
        print(f"\n  Found {len(mp3_files)} MP3 file(s)")
        for f in mp3_files[:3]:
            print(f"    • {f.name}")
        if len(mp3_files) > 3:
            print(f"    ... and {len(mp3_files) - 3} more")
        
    except Exception as e:
        print(f"\n  Error: {e}")
    
    print("\n" + "="*70)
    print("✅ File discovery tests complete\n")


def test_concatenation_dry_run():
    """Test concatenation with sample files (dry run info only)"""
    print("="*70)
    print("TEST 3: Concatenation Dry Run")
    print("="*70)
    
    test_dir = Path("data/raw")
    
    if not test_dir.exists():
        print(f"\n⚠️  Test directory does not exist: {test_dir}")
        print("   Skipping concatenation test")
        return
    
    print("\nThis test would concatenate files from:")
    print(f"  Input: {test_dir}")
    print(f"  Output: data/raw/test_concatenated")
    print(f"  Pattern: *.wav")
    print(f"  Duration: 10 minutes per chunk")
    print(f"  Silence: 500ms between files")
    print()
    
    response = input("Run actual concatenation test? (y/N): ").strip().lower()
    
    if response in ['y', 'yes']:
        print("\n✓ Running concatenation...")
        
        try:
            chunks = concatenate_audio_chunks(
                input_dir=str(test_dir),
                output_dir="data/raw/test_concatenated",
                file_pattern="*.wav",
                target_duration_minutes=10,  # Short duration for testing
                silence_duration_ms=500,
                sort_order="filename",
                chunk_prefix="test_chunk"
            )
            
            print(f"\n✅ Created {len(chunks)} test chunk(s):")
            for chunk in chunks:
                print(f"  • {chunk}")
            
            # Offer to clean up
            cleanup = input("\nClean up test chunks? (Y/n): ").strip().lower()
            if cleanup != 'n':
                cleanup_concatenated_files(
                    output_dir="data/raw/test_concatenated",
                    chunk_prefix="test_chunk"
                )
        
        except Exception as e:
            print(f"\n❌ Error during concatenation: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("  Skipped actual concatenation")
    
    print("\n" + "="*70)
    print("✅ Concatenation tests complete\n")


def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("AUDIO CONCATENATION MODULE - TEST SUITE")
    print("="*70 + "\n")
    
    test_config_validation()
    test_get_audio_files()
    test_concatenation_dry_run()
    
    print("="*70)
    print("✅ ALL TESTS COMPLETE")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
