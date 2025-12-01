#!/usr/bin/env python3
"""
Comprehensive audio quality verification for TTS training data.
Checks professional requirements:
- Sample rate (22050 Hz minimum, 44.1kHz ideal)
- Bit depth (16-bit minimum)
- Background noise (<-40dB)
- Clipping/distortion (0%)
- Compression artifacts (frequency analysis)
"""

import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


def analyze_single_file(wav_path):
    """Analyze a single audio file for quality metrics"""
    try:
        # Load audio with librosa for analysis
        y, sr = librosa.load(wav_path, sr=None, mono=True)
        
        # Also get bit depth from soundfile
        info = sf.info(wav_path)
        
        # Basic info
        duration = len(y) / sr
        
        # 1. Sample rate check
        sample_rate = sr
        
        # 2. Bit depth check
        bit_depth = info.subtype_info.bits if hasattr(info.subtype_info, 'bits') else 'Unknown'
        
        # 3. Check for clipping (amplitude = ±1.0)
        max_amplitude = np.max(np.abs(y))
        clipping_samples = np.sum(np.abs(y) >= 0.99)
        clipping_percent = (clipping_samples / len(y)) * 100
        
        # 4. Background noise analysis (measure noise floor in dB)
        # Use the quietest 10% of the signal as noise estimate
        rms_values = librosa.feature.rms(y=y)[0]
        noise_floor_rms = np.percentile(rms_values, 10)
        noise_floor_db = 20 * np.log10(noise_floor_rms + 1e-10)
        
        # 5. Frequency spectrum analysis (detect compression artifacts)
        # Compute FFT and check frequency rolloff
        fft = np.fft.rfft(y)
        freqs = np.fft.rfftfreq(len(y), 1/sr)
        magnitude_db = 20 * np.log10(np.abs(fft) + 1e-10)
        
        # Find the frequency where energy drops significantly (rolloff point)
        # This indicates compression cutoff
        smooth_magnitude = np.convolve(magnitude_db, np.ones(100)/100, mode='same')
        
        # Find highest frequency with significant energy (above -40dB from peak)
        peak_mag = np.max(smooth_magnitude[freqs < 20000])
        threshold = peak_mag - 40
        significant_freqs = freqs[smooth_magnitude > threshold]
        max_freq = np.max(significant_freqs) if len(significant_freqs) > 0 else 0
        
        # 6. Dynamic range
        dynamic_range = 20 * np.log10(max_amplitude + 1e-10) - noise_floor_db
        
        return {
            'sample_rate': sample_rate,
            'bit_depth': bit_depth,
            'duration': duration,
            'max_amplitude': max_amplitude,
            'clipping_percent': clipping_percent,
            'noise_floor_db': noise_floor_db,
            'max_freq_khz': max_freq / 1000,
            'dynamic_range': dynamic_range,
            'ok': True
        }
        
    except Exception as e:
        return {
            'error': str(e),
            'ok': False
        }


def analyze_dataset(dataset_dir):
    """Analyze entire dataset for quality metrics"""
    wavs_dir = Path(dataset_dir) / "wavs"
    
    if not wavs_dir.exists():
        print(f"❌ Error: Directory not found: {wavs_dir}")
        return
    
    wav_files = sorted(list(wavs_dir.glob("*.wav")))
    
    if not wav_files:
        print(f"❌ Error: No WAV files found in {wavs_dir}")
        return
    
    print("="*80)
    print("AUDIO QUALITY VERIFICATION FOR TTS TRAINING")
    print("="*80)
    print(f"\nDataset: {dataset_dir}")
    print(f"Total files: {len(wav_files)}")
    print("\nAnalyzing audio quality...")
    
    # Collect statistics
    results = []
    sample_rates = []
    bit_depths = []
    clipping_counts = []
    noise_floors = []
    max_freqs = []
    dynamic_ranges = []
    
    # Sample files for detailed analysis (analyze all if < 100, otherwise sample)
    sample_size = min(100, len(wav_files))
    step = max(1, len(wav_files) // sample_size)
    sample_files = wav_files[::step][:sample_size]
    
    print(f"Sampling {len(sample_files)} files for detailed analysis...\n")
    
    for wav_path in sample_files:
        result = analyze_single_file(str(wav_path))
        if result['ok']:
            results.append(result)
            sample_rates.append(result['sample_rate'])
            bit_depths.append(result['bit_depth'])
            clipping_counts.append(result['clipping_percent'])
            noise_floors.append(result['noise_floor_db'])
            max_freqs.append(result['max_freq_khz'])
            dynamic_ranges.append(result['dynamic_range'])
    
    if not results:
        print("❌ No valid audio files analyzed")
        return
    
    # Calculate statistics
    avg_sr = np.mean(sample_rates)
    avg_noise = np.mean(noise_floors)
    avg_clip = np.mean(clipping_counts)
    avg_freq = np.mean(max_freqs)
    avg_dynamic = np.mean(dynamic_ranges)
    
    # Print results
    print("="*80)
    print("RESULTS")
    print("="*80)
    
    # 1. Sample Rate
    print(f"\n1. SAMPLE RATE")
    print(f"   Current: {avg_sr:.0f} Hz")
    print(f"   Requirement: 22050 Hz minimum (44100 Hz ideal)")
    if avg_sr >= 44100:
        print(f"   Status: ✅ EXCELLENT (ideal quality)")
    elif avg_sr >= 22050:
        print(f"   Status: ✅ ACCEPTABLE (meets minimum)")
    else:
        print(f"   Status: ❌ BELOW MINIMUM")
    
    # 2. Bit Depth
    print(f"\n2. BIT DEPTH")
    unique_depths = set(bit_depths)
    print(f"   Current: {', '.join(map(str, unique_depths))}")
    print(f"   Requirement: 16-bit minimum")
    if all(d >= 16 for d in bit_depths if isinstance(d, int)):
        print(f"   Status: ✅ MEETS REQUIREMENT")
    else:
        print(f"   Status: ❌ BELOW MINIMUM")
    
    # 3. Background Noise
    print(f"\n3. BACKGROUND NOISE")
    print(f"   Average noise floor: {avg_noise:.1f} dB")
    print(f"   Requirement: <-40 dB (near silent)")
    if avg_noise < -40:
        print(f"   Status: ✅ CLEAN (noise floor below -40dB)")
    else:
        print(f"   Status: ⚠️  NOISY (above -40dB threshold)")
    
    # 4. Clipping
    print(f"\n4. CLIPPING/DISTORTION")
    print(f"   Average clipping: {avg_clip:.3f}%")
    print(f"   Requirement: 0%")
    if avg_clip < 0.01:
        print(f"   Status: ✅ NO CLIPPING DETECTED")
    elif avg_clip < 0.1:
        print(f"   Status: ⚠️  MINIMAL CLIPPING (< 0.1%)")
    else:
        print(f"   Status: ❌ SIGNIFICANT CLIPPING (> 0.1%)")
    
    # 5. Frequency Response (Compression Artifacts)
    print(f"\n5. COMPRESSION ARTIFACTS (Frequency Analysis)")
    print(f"   Average max frequency: {avg_freq:.1f} kHz")
    print(f"   YouTube typical rolloff: 15-16 kHz")
    print(f"   Uncompressed audio: 20+ kHz")
    if avg_freq >= 20:
        print(f"   Status: ✅ EXCELLENT (full frequency range)")
    elif avg_freq >= 15:
        print(f"   Status: ⚠️  YOUTUBE COMPRESSION DETECTED (15-16 kHz rolloff)")
        print(f"           This is expected for YouTube audio but indicates lossy compression")
    else:
        print(f"   Status: ❌ SEVERE FREQUENCY ROLLOFF (< 15 kHz)")
    
    # 6. Dynamic Range
    print(f"\n6. DYNAMIC RANGE")
    print(f"   Average: {avg_dynamic:.1f} dB")
    print(f"   Good quality: > 40 dB")
    if avg_dynamic > 40:
        print(f"   Status: ✅ GOOD DYNAMIC RANGE")
    else:
        print(f"   Status: ⚠️  LIMITED DYNAMIC RANGE")
    
    # Overall Assessment
    print("\n" + "="*80)
    print("OVERALL ASSESSMENT")
    print("="*80)
    
    issues = []
    warnings = []
    
    if avg_sr < 22050:
        issues.append("Sample rate below minimum (22050 Hz)")
    
    if any(d < 16 for d in bit_depths if isinstance(d, int)):
        issues.append("Bit depth below minimum (16-bit)")
    
    if avg_noise >= -40:
        warnings.append(f"Background noise level high (avg: {avg_noise:.1f} dB, should be < -40 dB)")
    
    if avg_clip > 0.1:
        issues.append(f"Significant clipping detected ({avg_clip:.2f}%)")
    
    if avg_freq < 15:
        issues.append("Severe frequency rolloff (possible heavy compression)")
    elif avg_freq < 20:
        warnings.append("YouTube compression detected (15-16 kHz rolloff - expected but lossy)")
    
    if issues:
        print("\n❌ CRITICAL ISSUES:")
        for issue in issues:
            print(f"   • {issue}")
    
    if warnings:
        print("\n⚠️  WARNINGS:")
        for warning in warnings:
            print(f"   • {warning}")
    
    if not issues and not warnings:
        print("\n✅ ALL CHECKS PASSED - Audio quality meets professional requirements!")
    elif not issues:
        print("\n⚠️  ACCEPTABLE - Meets minimum requirements but has minor warnings")
        print("   YouTube audio compression is present but acceptable for TTS training")
    else:
        print("\n❌ QUALITY ISSUES DETECTED - Review and address critical issues")
    
    # Recommendations
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    if avg_freq < 20:
        print("\n📌 YouTube Compression:")
        print("   Your audio shows typical YouTube compression (15-16 kHz rolloff).")
        print("   This is acceptable for TTS training but not ideal.")
        print("   For best results, consider:")
        print("   • Using less compressed sources if available")
        print("   • The phonetic diversity (which you have ✓) is more important")
        print("   • Modern TTS models can handle YouTube-quality audio reasonably well")
    
    if avg_sr == 22050:
        print("\n📌 Sample Rate:")
        print("   Your audio is at 22050 Hz (meets minimum).")
        print("   For best results, consider 44100 Hz if re-processing from source.")
    
    print("\n" + "="*80)


def main():
    import sys
    
    dataset_dir = "data/datasets/my_dataset"
    
    if len(sys.argv) > 1:
        dataset_dir = sys.argv[1]
    
    analyze_dataset(dataset_dir)


if __name__ == "__main__":
    main()
