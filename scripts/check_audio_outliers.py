#!/usr/bin/env python3
"""
Audio Dataset Outlier Checker for VITS TTS Training

Scans WAV files for:
- Clipping (peak amplitude >= 0.99)
- Extreme loudness (RMS > 0.5)
- Extreme quietness (RMS < 0.001)
- NaN/Inf in mel spectrogram
- Corrupted/unreadable files

Outputs a summary report and saves list of problematic files.
"""
import os
import sys
import librosa
import numpy as np
import soundfile as sf

DATASET_DIR = "data/datasets/my_dataset/wavs"
MEL_N_MELS = 80
MEL_FMIN = 0
MEL_FMAX = 10000
SR = 22050
PROGRESS_EVERY = 500
BAD_FILES_TXT = "bad_audio_files.txt"

issue_counts = {
    'clipping': 0,
    'loud': 0,
    'quiet': 0,
    'nan_or_inf_mel': 0,
    'corrupt': 0
}
bad_files = []

def check_audio_file(filepath):
    try:
        y, sr = sf.read(filepath, dtype='float32')
        if y.ndim > 1:
            y = y.mean(axis=1)  # Convert to mono
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    except Exception as e:
        return 'corrupt', str(e)
    # Clipping
    if np.max(np.abs(y)) >= 0.99:
        return 'clipping', None
    # RMS
    rms = np.sqrt(np.mean(y ** 2))
    if rms > 0.5:
        return 'loud', None
    if rms < 0.001:
        return 'quiet', None
    # Mel spectrogram
    try:
        mel = librosa.feature.melspectrogram(
            y=y, sr=SR, n_mels=MEL_N_MELS, fmin=MEL_FMIN, fmax=MEL_FMAX
        )
        if np.isnan(mel).any() or np.isinf(mel).any():
            return 'nan_or_inf_mel', None
    except Exception as e:
        return 'nan_or_inf_mel', str(e)
    return None, None

def main():
    wav_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(DATASET_DIR)
        for f in files if f.lower().endswith('.wav')
    ]
    total = len(wav_files)
    print(f"Found {total} WAV files in {DATASET_DIR}")
    for idx, filepath in enumerate(wav_files, 1):
        issue, detail = check_audio_file(filepath)
        if issue:
            issue_counts[issue] += 1
            bad_files.append(f"{filepath}\t{issue}{'\t'+detail if detail else ''}")
        if idx % PROGRESS_EVERY == 0:
            print(f"Checked {idx}/{total} files...")
    # Report
    print("\n==== Audio Dataset Outlier Report ====")
    print(f"Total files checked: {total}")
    for k, v in issue_counts.items():
        print(f"{k}: {v}")
    print(f"Problematic files: {len(bad_files)}")
    if bad_files:
        print("\nSample problematic files:")
        for line in bad_files[:10]:
            print(line)
    # Save bad files
    with open(BAD_FILES_TXT, 'w') as f:
        for line in bad_files:
            f.write(line + '\n')
    print(f"\nList of problematic files saved to {BAD_FILES_TXT}")

if __name__ == "__main__":
    main()
