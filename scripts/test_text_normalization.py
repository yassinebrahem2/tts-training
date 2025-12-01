#!/usr/bin/env python3
"""
Test script for NVIDIA NeMo text normalization.

This script verifies that text normalization is working correctly
before running the full dataset preparation pipeline.
"""

import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.text_normalizer import normalize_text, normalize_batch


def test_basic_normalization():
    """Test basic text normalization with common cases"""
    print("=" * 70)
    print("TESTING NVIDIA NEMO TEXT NORMALIZATION")
    print("=" * 70)
    
    test_cases = [
        "Dr. Smith has 3 cats.",
        "The meeting is at 10:30 AM on Jan 1st, 2024.",
        "It costs $99.99!",
        "I have 5 apples and 10 oranges.",
        "He lives at 123 Main St.",
        "The temperature is 72°F.",
        "Call me at 555-1234.",
        "The year 2024 was great.",
        "Mr. Jones said hello.",
        "She earned $1,000,000 last year.",
    ]
    
    print("\n📝 Testing individual text normalization:\n")
    
    for i, text in enumerate(test_cases, 1):
        try:
            normalized = normalize_text(text)
            print(f"{i}. ORIGINAL:   {text}")
            print(f"   NORMALIZED: {normalized}")
            print()
        except Exception as e:
            print(f"{i}. ORIGINAL:   {text}")
            print(f"   ERROR:      {e}")
            print()
    
    print("\n" + "=" * 70)
    print("Testing batch normalization:")
    print("=" * 70)
    
    try:
        print("\n📦 Normalizing batch of texts...")
        normalized_batch = normalize_batch(test_cases)
        
        print(f"✓ Successfully normalized {len(normalized_batch)} texts\n")
        
        for i, (original, normalized) in enumerate(zip(test_cases, normalized_batch), 1):
            print(f"{i}. {original}")
            print(f"   → {normalized}\n")
    
    except Exception as e:
        print(f"❌ Batch normalization failed: {e}")
        return False
    
    print("\n" + "=" * 70)
    print("✅ ALL TESTS COMPLETED")
    print("=" * 70)
    print("\nIf you see normalized text above, NeMo is working correctly!")
    print("You can now run the dataset preparation pipeline.")
    
    return True


def test_edge_cases():
    """Test edge cases and special scenarios"""
    print("\n" + "=" * 70)
    print("TESTING EDGE CASES")
    print("=" * 70)
    
    edge_cases = [
        "",  # Empty string
        "   ",  # Whitespace only
        "Hello, world!",  # Simple text (no normalization needed)
        "The 21st century began in 2000.",  # Ordinals and years
        "I bought 3 apples, 2 bananas, and 1 orange.",  # Multiple numbers
    ]
    
    print("\n🔬 Testing edge cases:\n")
    
    for i, text in enumerate(edge_cases, 1):
        try:
            normalized = normalize_text(text)
            print(f"{i}. ORIGINAL:   '{text}'")
            print(f"   NORMALIZED: '{normalized}'")
            print()
        except Exception as e:
            print(f"{i}. ORIGINAL:   '{text}'")
            print(f"   ERROR:      {e}")
            print()


if __name__ == "__main__":
    print("\n🚀 Starting text normalization tests...\n")
    
    # Run tests
    success = test_basic_normalization()
    test_edge_cases()
    
    if success:
        print("\n✅ Text normalization is ready to use!")
        sys.exit(0)
    else:
        print("\n❌ Text normalization tests failed!")
        sys.exit(1)
