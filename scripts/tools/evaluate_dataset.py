#!/usr/bin/env python3
"""
Comprehensive dataset quality evaluation using objective metrics.
Measures PESQ, STOI, spectral analysis, and silence/noise ratios.
"""

import os
import json
import random
import argparse
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

try:
    from pesq import pesq
    PESQ_AVAILABLE = True
except ImportError:
    PESQ_AVAILABLE = False
    print("⚠️  Warning: PESQ not available. Install with: pip install pesq")

try:
    from pystoi import stoi
    STOI_AVAILABLE = True
except ImportError:
    STOI_AVAILABLE = False
    print("⚠️  Warning: STOI not available. Install with: pip install pystoi")

try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    RESEMBLYZER_AVAILABLE = True
except ImportError:
    RESEMBLYZER_AVAILABLE = False
    print("⚠️  Warning: Resemblyzer not available. Install with: pip install resemblyzer")


def load_audio(audio_path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Load audio file and resample to target sample rate."""
    audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
    return audio, sr


def compute_pesq_score(reference: np.ndarray, degraded: np.ndarray, sr: int) -> float:
    """
    Compute PESQ score between reference and degraded audio.
    Note: For dataset evaluation, we compare against a cleaned/enhanced version
    or use wideband mode to assess intrinsic quality.
    """
    if not PESQ_AVAILABLE:
        return None
    
    try:
        # PESQ requires 8kHz or 16kHz
        if sr not in [8000, 16000]:
            reference = librosa.resample(reference, orig_sr=sr, target_sr=16000)
            degraded = librosa.resample(degraded, orig_sr=sr, target_sr=16000)
            sr = 16000
        
        # PESQ score ranges from -0.5 to 4.5
        mode = 'wb' if sr == 16000 else 'nb'
        score = pesq(sr, reference, degraded, mode)
        return float(score)
    except Exception as e:
        print(f"  ⚠️  PESQ calculation failed: {e}")
        return None


def compute_stoi_score(clean: np.ndarray, degraded: np.ndarray, sr: int) -> float:
    """
    Compute STOI (Short-Time Objective Intelligibility) score.
    Ranges from 0 to 1, where higher is better.
    """
    if not STOI_AVAILABLE:
        return None
    
    try:
        # STOI works with 10kHz or higher
        if sr < 10000:
            clean = librosa.resample(clean, orig_sr=sr, target_sr=16000)
            degraded = librosa.resample(degraded, orig_sr=sr, target_sr=16000)
            sr = 16000
        
        # Ensure same length
        min_len = min(len(clean), len(degraded))
        clean = clean[:min_len]
        degraded = degraded[:min_len]
        
        score = stoi(clean, degraded, sr, extended=False)
        return float(score)
    except Exception as e:
        print(f"  ⚠️  STOI calculation failed: {e}")
        return None


def analyze_spectral_quality(audio: np.ndarray, sr: int) -> Dict:
    """
    Perform spectral analysis to detect frequency gaps and artifacts.
    """
    # Compute spectrogram
    D = librosa.stft(audio)
    magnitude = np.abs(D)
    
    # Frequency bins
    freqs = librosa.fft_frequencies(sr=sr)
    
    # Average magnitude per frequency
    avg_magnitude = np.mean(magnitude, axis=1)
    
    # Find frequency rolloff (where energy drops significantly)
    energy_threshold = np.max(avg_magnitude) * 0.01  # 1% of max
    valid_bins = avg_magnitude > energy_threshold
    
    if np.any(valid_bins):
        max_freq = freqs[valid_bins][-1]
    else:
        max_freq = 0
    
    # Check for frequency gaps (bands with very low energy)
    freq_bands = {
        'low': (0, 500),
        'mid_low': (500, 2000),
        'mid': (2000, 4000),
        'mid_high': (4000, 8000),
        'high': (8000, sr//2)
    }
    
    band_energies = {}
    for band_name, (f_low, f_high) in freq_bands.items():
        mask = (freqs >= f_low) & (freqs < f_high)
        if np.any(mask):
            band_energies[band_name] = float(np.mean(avg_magnitude[mask]))
        else:
            band_energies[band_name] = 0.0
    
    # Spectral centroid (brightness)
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))
    
    # Spectral flatness (noisiness)
    spectral_flatness = float(np.mean(librosa.feature.spectral_flatness(y=audio)))
    
    return {
        'max_frequency_hz': float(max_freq),
        'spectral_centroid_hz': spectral_centroid,
        'spectral_flatness': spectral_flatness,
        'band_energies': band_energies
    }


def compute_silence_noise_ratio(audio: np.ndarray, sr: int) -> Dict:
    """
    Analyze silence/noise characteristics.
    """
    # Compute RMS energy
    rms = librosa.feature.rms(y=audio)[0]
    
    # Silence threshold (5% of max RMS)
    silence_threshold = np.max(rms) * 0.05
    
    # Count silence frames
    silence_frames = np.sum(rms < silence_threshold)
    total_frames = len(rms)
    silence_ratio = silence_frames / total_frames
    
    # Noise floor (10th percentile of RMS)
    noise_floor_rms = np.percentile(rms, 10)
    noise_floor_db = 20 * np.log10(noise_floor_rms + 1e-10)
    
    # Signal-to-noise ratio
    signal_rms = np.percentile(rms, 90)  # 90th percentile as signal
    snr_db = 20 * np.log10((signal_rms + 1e-10) / (noise_floor_rms + 1e-10))
    
    # Check for clipping
    clipping_samples = np.sum(np.abs(audio) >= 0.99)
    clipping_ratio = clipping_samples / len(audio)
    
    return {
        'silence_ratio': float(silence_ratio),
        'noise_floor_db': float(noise_floor_db),
        'snr_db': float(snr_db),
        'clipping_ratio': float(clipping_ratio)
    }


def compute_voice_embedding_consistency(audio_files: List[str]) -> Dict:
    """
    Compute voice embedding consistency across samples (speaker verification).
    """
    if not RESEMBLYZER_AVAILABLE or len(audio_files) < 2:
        return None
    
    try:
        encoder = VoiceEncoder()
        embeddings = []
        
        for audio_path in audio_files:
            wav = preprocess_wav(audio_path)
            embedding = encoder.embed_utterance(wav)
            embeddings.append(embedding)
        
        embeddings = np.array(embeddings)
        
        # Compute pairwise cosine similarities
        from scipy.spatial.distance import cosine
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = 1 - cosine(embeddings[i], embeddings[j])
                similarities.append(sim)
        
        return {
            'mean_similarity': float(np.mean(similarities)),
            'std_similarity': float(np.std(similarities)),
            'min_similarity': float(np.min(similarities)),
            'max_similarity': float(np.max(similarities))
        }
    except Exception as e:
        print(f"  ⚠️  Voice embedding analysis failed: {e}")
        return None


def evaluate_single_sample(audio_path: str) -> Dict:
    """
    Evaluate a single audio sample with all available metrics.
    """
    print(f"  Analyzing: {Path(audio_path).name}")
    
    # Load audio
    audio, sr = load_audio(audio_path, target_sr=16000)
    
    results = {
        'file': str(audio_path),
        'duration_sec': float(len(audio) / sr),
        'sample_rate': sr
    }
    
    # For PESQ/STOI, we need reference audio
    # Since we're evaluating dataset quality, we compare against itself
    # (or use intrinsic quality measures)
    # Here we'll use a denoised version as "reference" for relative scoring
    
    # Apply gentle denoising as reference
    try:
        from scipy.ndimage import median_filter
        # Simple noise reduction (not perfect but gives relative measure)
        audio_denoised = median_filter(audio, size=3)
        
        # PESQ (compare original to slightly processed version)
        pesq_score = compute_pesq_score(audio_denoised, audio, sr)
        if pesq_score is not None:
            results['pesq_score'] = pesq_score
        
        # STOI (compare original to slightly processed version)
        stoi_score = compute_stoi_score(audio_denoised, audio, sr)
        if stoi_score is not None:
            results['stoi_score'] = stoi_score
    except:
        pass
    
    # Spectral analysis
    spectral = analyze_spectral_quality(audio, sr)
    results['spectral_analysis'] = spectral
    
    # Silence/noise analysis
    silence_noise = compute_silence_noise_ratio(audio, sr)
    results['silence_noise_analysis'] = silence_noise
    
    return results


def find_audio_files(dataset_path: str) -> List[str]:
    """
    Find all audio files in dataset directory.
    """
    dataset_path = Path(dataset_path)
    wavs_dir = dataset_path / 'wavs'
    
    if wavs_dir.exists():
        audio_files = list(wavs_dir.glob('*.wav'))
    else:
        # Search in root directory
        audio_files = list(dataset_path.glob('*.wav'))
    
    return [str(f) for f in audio_files]


def evaluate_dataset(dataset_path: str, num_samples: int, output_report: str):
    """
    Main evaluation function.
    """
    print("="*80)
    print("DATASET QUALITY EVALUATION")
    print("="*80)
    print(f"\nDataset: {dataset_path}")
    print(f"Samples to evaluate: {num_samples}")
    
    # Find audio files
    print("\n📁 Finding audio files...")
    audio_files = find_audio_files(dataset_path)
    
    if not audio_files:
        print(f"❌ No audio files found in {dataset_path}")
        return
    
    print(f"✓ Found {len(audio_files)} audio files")
    
    # Sample random files
    if num_samples > len(audio_files):
        print(f"⚠️  Requested {num_samples} samples but only {len(audio_files)} available")
        num_samples = len(audio_files)
    
    sampled_files = random.sample(audio_files, num_samples)
    
    print(f"\n🔬 Evaluating {num_samples} samples...\n")
    
    # Evaluate each sample
    sample_results = []
    for i, audio_path in enumerate(sampled_files, 1):
        print(f"[{i}/{num_samples}]")
        result = evaluate_single_sample(audio_path)
        sample_results.append(result)
        print()
    
    # Voice consistency analysis (if available)
    print("🎤 Analyzing voice consistency across samples...")
    voice_consistency = compute_voice_embedding_consistency(sampled_files)
    
    # Aggregate statistics
    print("\n" + "="*80)
    print("AGGREGATED RESULTS")
    print("="*80)
    
    aggregate = {
        'dataset_path': str(dataset_path),
        'total_files': len(audio_files),
        'evaluated_samples': num_samples,
        'sample_results': sample_results
    }
    
    # Compute averages
    avg_metrics = defaultdict(list)
    for result in sample_results:
        if 'pesq_score' in result:
            avg_metrics['pesq_score'].append(result['pesq_score'])
        if 'stoi_score' in result:
            avg_metrics['stoi_score'].append(result['stoi_score'])
        avg_metrics['duration'].append(result['duration_sec'])
        
        # Spectral
        avg_metrics['max_freq'].append(result['spectral_analysis']['max_frequency_hz'])
        avg_metrics['spectral_centroid'].append(result['spectral_analysis']['spectral_centroid_hz'])
        avg_metrics['spectral_flatness'].append(result['spectral_analysis']['spectral_flatness'])
        
        # Silence/Noise
        avg_metrics['silence_ratio'].append(result['silence_noise_analysis']['silence_ratio'])
        avg_metrics['noise_floor_db'].append(result['silence_noise_analysis']['noise_floor_db'])
        avg_metrics['snr_db'].append(result['silence_noise_analysis']['snr_db'])
        avg_metrics['clipping_ratio'].append(result['silence_noise_analysis']['clipping_ratio'])
    
    summary = {}
    for key, values in avg_metrics.items():
        summary[key] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values))
        }
    
    aggregate['summary_statistics'] = summary
    
    if voice_consistency:
        aggregate['voice_consistency'] = voice_consistency
    
    # Print summary
    print("\n📊 Summary Statistics:")
    print(f"\n  Duration:")
    print(f"    Mean: {summary['duration']['mean']:.2f}s")
    print(f"    Range: {summary['duration']['min']:.2f}s - {summary['duration']['max']:.2f}s")
    
    if 'pesq_score' in summary:
        print(f"\n  PESQ Score (3.5+ good, <3.0 issues):")
        print(f"    Mean: {summary['pesq_score']['mean']:.2f}")
        print(f"    Range: {summary['pesq_score']['min']:.2f} - {summary['pesq_score']['max']:.2f}")
        
        # Interpretation
        mean_pesq = summary['pesq_score']['mean']
        if mean_pesq >= 3.5:
            print(f"    ✅ Excellent quality")
        elif mean_pesq >= 3.0:
            print(f"    ⚠️  Acceptable quality")
        else:
            print(f"    ❌ Quality issues detected")
    
    if 'stoi_score' in summary:
        print(f"\n  STOI Score (>0.85 good):")
        print(f"    Mean: {summary['stoi_score']['mean']:.3f}")
        print(f"    Range: {summary['stoi_score']['min']:.3f} - {summary['stoi_score']['max']:.3f}")
        
        # Interpretation
        mean_stoi = summary['stoi_score']['mean']
        if mean_stoi >= 0.85:
            print(f"    ✅ High intelligibility")
        elif mean_stoi >= 0.70:
            print(f"    ⚠️  Moderate intelligibility")
        else:
            print(f"    ❌ Low intelligibility")
    
    print(f"\n  Spectral Analysis:")
    print(f"    Max Frequency: {summary['max_freq']['mean']:.0f} Hz")
    print(f"    Spectral Centroid: {summary['spectral_centroid']['mean']:.0f} Hz")
    print(f"    Spectral Flatness: {summary['spectral_flatness']['mean']:.3f}")
    
    print(f"\n  Silence/Noise:")
    print(f"    Silence Ratio: {summary['silence_ratio']['mean']:.1%}")
    print(f"    Noise Floor: {summary['noise_floor_db']['mean']:.1f} dB")
    print(f"    SNR: {summary['snr_db']['mean']:.1f} dB")
    print(f"    Clipping Ratio: {summary['clipping_ratio']['mean']:.3%}")
    
    if voice_consistency:
        print(f"\n  Voice Consistency:")
        print(f"    Mean Similarity: {voice_consistency['mean_similarity']:.3f}")
        print(f"    Std Similarity: {voice_consistency['std_similarity']:.3f}")
        
        if voice_consistency['mean_similarity'] >= 0.8:
            print(f"    ✅ High consistency (single speaker)")
        elif voice_consistency['mean_similarity'] >= 0.6:
            print(f"    ⚠️  Moderate consistency")
        else:
            print(f"    ❌ Low consistency (multiple speakers or quality issues)")
    
    # Overall assessment
    print("\n" + "="*80)
    print("OVERALL ASSESSMENT")
    print("="*80)
    
    issues = []
    warnings = []
    
    if 'pesq_score' in summary and summary['pesq_score']['mean'] < 3.0:
        issues.append("Low PESQ score indicates audio quality issues")
    elif 'pesq_score' in summary and summary['pesq_score']['mean'] < 3.5:
        warnings.append("PESQ score is acceptable but could be improved")
    
    if 'stoi_score' in summary and summary['stoi_score']['mean'] < 0.70:
        issues.append("Low STOI score indicates poor intelligibility")
    elif 'stoi_score' in summary and summary['stoi_score']['mean'] < 0.85:
        warnings.append("STOI score is acceptable but could be improved")
    
    if summary['max_freq']['mean'] < 8000:
        issues.append(f"Low frequency range ({summary['max_freq']['mean']:.0f} Hz) - heavy compression")
    elif summary['max_freq']['mean'] < 15000:
        warnings.append(f"Moderate frequency range ({summary['max_freq']['mean']:.0f} Hz) - typical for YouTube")
    
    if summary['snr_db']['mean'] < 20:
        issues.append(f"Low SNR ({summary['snr_db']['mean']:.1f} dB) - noisy recordings")
    elif summary['snr_db']['mean'] < 30:
        warnings.append(f"Moderate SNR ({summary['snr_db']['mean']:.1f} dB)")
    
    if summary['clipping_ratio']['mean'] > 0.01:
        issues.append(f"Significant clipping detected ({summary['clipping_ratio']['mean']:.1%})")
    elif summary['clipping_ratio']['mean'] > 0.001:
        warnings.append(f"Minor clipping detected ({summary['clipping_ratio']['mean']:.1%})")
    
    if voice_consistency and voice_consistency['mean_similarity'] < 0.6:
        issues.append("Low voice consistency - possible multiple speakers or quality variance")
    
    if not issues and not warnings:
        print("\n✅ EXCELLENT - Dataset meets all quality criteria!")
    elif not issues:
        print("\n⚠️  ACCEPTABLE - Dataset meets minimum requirements with minor warnings:")
        for w in warnings:
            print(f"   • {w}")
    else:
        print("\n❌ ISSUES DETECTED - Dataset has quality problems:")
        for i in issues:
            print(f"   • {i}")
        if warnings:
            print("\n  Additional warnings:")
            for w in warnings:
                print(f"   • {w}")
    
    aggregate['issues'] = issues
    aggregate['warnings'] = warnings
    
    # Save report
    output_path = Path(output_report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(aggregate, f, indent=2)
    
    print(f"\n💾 Report saved to: {output_report}")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate dataset quality using objective metrics (PESQ, STOI, spectral analysis)"
    )
    parser.add_argument(
        '--dataset_path',
        type=str,
        required=True,
        help='Path to dataset directory (should contain wavs/ folder or .wav files)'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=20,
        help='Number of random samples to evaluate (default: 20)'
    )
    parser.add_argument(
        '--output_report',
        type=str,
        default='dataset_quality_report.json',
        help='Output JSON report path (default: dataset_quality_report.json)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    evaluate_dataset(args.dataset_path, args.num_samples, args.output_report)


if __name__ == '__main__':
    main()
