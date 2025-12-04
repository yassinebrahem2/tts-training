#!/usr/bin/env python3
"""
Analyze and compare spectrograms of different audio datasets.
Shows frequency bandwidth and compression artifacts.
"""

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path

def analyze_audio_sample(audio_path, duration=30, offset=60):
    """
    Load and analyze a sample of audio.
    
    Args:
        audio_path: Path to audio file
        duration: Duration to analyze in seconds (default: 30s)
        offset: Starting point in seconds (default: 60s to skip intro)
    
    Returns:
        tuple: (audio_data, sample_rate, spectrogram_db)
    """
    print(f"\n📊 Analyzing: {Path(audio_path).name}")
    print(f"   Loading {duration}s sample starting at {offset}s...")
    
    # Load audio sample
    y, sr = librosa.load(audio_path, sr=None, duration=duration, offset=offset)
    
    print(f"   ✓ Sample rate: {sr} Hz")
    print(f"   ✓ Duration: {len(y) / sr:.1f} seconds")
    print(f"   ✓ Samples: {len(y):,}")
    
    # Generate spectrogram
    D = librosa.stft(y)
    D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    
    # Analyze frequency content
    frequencies = librosa.fft_frequencies(sr=sr)
    magnitude = np.abs(D)
    
    # Find highest frequency with significant energy
    avg_magnitude = np.mean(magnitude, axis=1)
    threshold = np.max(avg_magnitude) * 0.01  # 1% of peak
    significant_freqs = frequencies[avg_magnitude > threshold]
    max_freq = np.max(significant_freqs) if len(significant_freqs) > 0 else 0
    
    print(f"   ✓ Max frequency with energy: {max_freq/1000:.1f} kHz")
    
    return y, sr, D_db, max_freq


def plot_spectrograms(samples, save_path=None):
    """
    Plot spectrograms side by side for comparison.
    
    Args:
        samples: List of tuples (label, audio_data, sample_rate, spectrogram_db, max_freq)
        save_path: Optional path to save the figure
    """
    n_samples = len(samples)
    fig, axes = plt.subplots(1, n_samples, figsize=(6 * n_samples, 5))
    
    if n_samples == 1:
        axes = [axes]
    
    for idx, (label, y, sr, D_db, max_freq) in enumerate(samples):
        ax = axes[idx]
        
        # Plot spectrogram
        img = librosa.display.specshow(
            D_db, 
            sr=sr, 
            x_axis='time', 
            y_axis='hz', 
            ax=ax,
            cmap='viridis'
        )
        
        # Add colorbar
        plt.colorbar(img, ax=ax, format='%+2.0f dB')
        
        # Set title with frequency info
        ax.set_title(f'{label}\n(Max frequency: {max_freq/1000:.1f} kHz)', fontsize=12)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        
        # Limit y-axis to 20 kHz for better visualization
        ax.set_ylim([0, 20000])
    
    plt.suptitle('Audio Frequency Spectrum Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n💾 Saved plot to: {save_path}")
    
    plt.show()


def main():
    """Main analysis function"""
    print("="*80)
    print("AUDIO SPECTROGRAM ANALYSIS")
    print("="*80)
    
    # Define audio files to analyze
    base_dir = Path("/home/dev/tts-training/data/raw")
    
    # Reddit audio (4 hours - use the first one)
    reddit_audio = base_dir / "01JQXdfPzO4 - 4 HOURS Of Reddit Stories To Fall Asleep To ｜ Reddit Stories Compilation AITA - Best Reddit Stories.wav"
    
    # Matthew dataset audio (pick first one)
    matthew_dir = base_dir / "matthew_dataset"
    matthew_files = sorted(list(matthew_dir.glob("*.mp3")))
    
    if not matthew_files:
        print("❌ No audio files found in matthew_dataset!")
        sys.exit(1)
    
    matthew_audio = matthew_files[0]
    
    # Check files exist
    if not reddit_audio.exists():
        print(f"❌ Reddit audio not found: {reddit_audio}")
        sys.exit(1)
    
    print(f"\n📁 Files to analyze:")
    print(f"   1. Reddit: {reddit_audio.name}")
    print(f"   2. Matthew: {matthew_audio.name}")
    
    # Analyze samples
    samples = []
    
    # Analyze Reddit audio (sample from middle to avoid intro)
    y1, sr1, D1, freq1 = analyze_audio_sample(
        reddit_audio, 
        duration=30, 
        offset=7200  # 2 hours in to get middle content
    )
    samples.append(("Reddit Audio (YouTube)", y1, sr1, D1, freq1))
    
    # Analyze Matthew dataset audio (just first 30 seconds since files are short)
    y2, sr2, D2, freq2 = analyze_audio_sample(
        matthew_audio, 
        duration=min(30, librosa.get_duration(path=str(matthew_audio))),
        offset=0
    )
    samples.append(("Matthew Dataset (101soundboards)", y2, sr2, D2, freq2))
    
    # Summary
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    print(f"\n{'Dataset':<30} {'Sample Rate':<15} {'Max Frequency':<20}")
    print("-"*80)
    print(f"{'Reddit (YouTube)':<30} {sr1:<15} {freq1/1000:.1f} kHz")
    print(f"{'Matthew (101soundboards)':<30} {sr2:<15} {freq2/1000:.1f} kHz")
    
    # Analysis
    print("\n💡 Analysis:")
    if freq1 < 10000:
        print(f"   ⚠️  Reddit audio shows heavy compression (max freq: {freq1/1000:.1f} kHz)")
        print(f"      Typical YouTube compression results in 8-9 kHz bandwidth")
    elif freq1 < 16000:
        print(f"   ✓ Reddit audio shows moderate compression (max freq: {freq1/1000:.1f} kHz)")
    else:
        print(f"   ✓ Reddit audio shows minimal compression (max freq: {freq1/1000:.1f} kHz)")
    
    if freq2 < 10000:
        print(f"   ⚠️  Matthew audio shows compression (max freq: {freq2/1000:.1f} kHz)")
    elif freq2 < 16000:
        print(f"   ✓ Matthew audio shows better quality (max freq: {freq2/1000:.1f} kHz)")
    else:
        print(f"   ✅ Matthew audio shows excellent quality (max freq: {freq2/1000:.1f} kHz)")
    
    # Plot spectrograms
    print("\n📊 Generating spectrograms...")
    output_path = Path("spectrogram_comparison.png")
    plot_spectrograms(samples, save_path=output_path)
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
