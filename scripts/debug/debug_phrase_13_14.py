#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Debug script to extract audio samples around phrase 13 and 14 boundary"""

import json
import sys
import io
from pathlib import Path
from pydub import AudioSegment
from pydub.silence import detect_nonsilent, detect_silence

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

sys.path.insert(0, str(Path(__file__).parent))
from src.pipeline.dataset import find_silence_gap

# Configuration
AUDIO_FILE = "data/raw/downloaded_audio.wav"
TRANSCRIPTION_FILE = "data/raw/whisper_transcription.json"
OUTPUT_DIR = Path("debug_audio_samples")
PADDING_MS = 200  # Extra padding to see context

# Load audio
print("Loading audio...")
audio = AudioSegment.from_file(AUDIO_FILE)
audio = audio.set_channels(1).set_frame_rate(22050).set_sample_width(2)
print(f"[OK] Loaded audio: {len(audio)/1000/60:.1f} minutes\n")

# Load Whisper transcription
print("Loading Whisper transcription...")
with open(TRANSCRIPTION_FILE, 'r', encoding='utf-8') as f:
    whisper_result = json.load(f)
print("[OK] Loaded transcription\n")

# Find phrase 13 and 14 boundaries
print("="*70)
print("Finding Phrase 13 and 14 Boundaries")
print("="*70)

# Phrase 13: "Last year, I was accepted by three Division I universities on full scholarships."
# Phrase 14: "I chose Northwestern..."

# From the transcription file, we know:
# Phrase 13 ends with "scholarships." at 56.6s (56600ms)
# Phrase 14 starts with "I" at 56.6s (56600ms)

# Find the segments
phrase_13_end_ms = None
phrase_14_start_ms = None
phrase_14_end_ms = None

for segment in whisper_result["segments"]:
    words = segment.get("words", [])
    if not words:
        continue
    
    # Check if this is phrase 13 (ends with "scholarships.")
    for i, word_info in enumerate(words):
        word_text = word_info.get("word", "").strip()
        if "scholarships" in word_text.lower() and i == len(words) - 1:
            # This is the end of phrase 13
            phrase_13_end_ms = int(word_info.get("end", 0) * 1000)
            print(f"Phrase 13 ends: {phrase_13_end_ms}ms (word: '{word_text}')")
            break
    
    # Check if this is phrase 14 (starts with "I chose")
    if words and words[0].get("word", "").strip().lower() == "i":
        if len(words) > 1 and words[1].get("word", "").strip().lower().startswith("chose"):
            # This is phrase 14
            phrase_14_start_ms = int(words[0].get("start", 0) * 1000)
            phrase_14_end_ms = int(words[-1].get("end", 0) * 1000)
            print(f"Phrase 14 starts: {phrase_14_start_ms}ms (word: '{words[0].get('word', '')}')")
            print(f"Phrase 14 ends: {phrase_14_end_ms}ms (word: '{words[-1].get('word', '')}')")
            break

if phrase_13_end_ms is None or phrase_14_start_ms is None:
    print("[ERROR] Could not find phrase boundaries!")
    sys.exit(1)

print(f"\nGap between phrases: {phrase_14_start_ms - phrase_13_end_ms}ms")
if phrase_14_start_ms < phrase_13_end_ms:
    print("[WARNING] Phrases OVERLAP!")

# Find silence gap
print("\n" + "="*70)
print("Finding Silence Gap")
print("="*70)
silence_start_ms, silence_end_ms = find_silence_gap(
    audio,
    phrase_13_end_ms,
    phrase_14_start_ms,
    silence_thresh=-60,
    min_silence_len=20
)

print(f"Silence gap found:")
print(f"  silence_start_ms: {silence_start_ms}ms (where phrase 13 sound ENDS)")
print(f"  silence_end_ms: {silence_end_ms}ms (where phrase 14 sound STARTS)")
if silence_start_ms > 0 and silence_end_ms > 0:
    gap_duration = silence_end_ms - silence_start_ms
    print(f"  Gap duration: {gap_duration}ms")
else:
    print("  [WARNING] No silence gap found!")

# Create output directory
OUTPUT_DIR.mkdir(exist_ok=True)

# Extract sample 1: From phrase 13 end - padding to phrase 14 end + padding
print("\n" + "="*70)
print("Extracting Audio Samples")
print("="*70)

sample_1_start = max(0, phrase_13_end_ms - PADDING_MS)
sample_1_end = min(len(audio), phrase_14_end_ms + PADDING_MS)
sample_1 = audio[sample_1_start:sample_1_end]

output_file_1 = OUTPUT_DIR / "sample_phrase13_to_phrase14.wav"
sample_1.export(str(output_file_1), format="wav")
print(f"[OK] Sample 1 saved: {output_file_1}")
print(f"     Time range: {sample_1_start}ms - {sample_1_end}ms ({len(sample_1)}ms)")
print(f"     Covers: phrase 13 end ({phrase_13_end_ms}ms) to phrase 14 end ({phrase_14_end_ms}ms)")

# Extract sample 2: Silence gap (if found)
if silence_start_ms > 0 and silence_end_ms > 0:
    sample_2_start = max(0, silence_start_ms - PADDING_MS)
    sample_2_end = min(len(audio), silence_end_ms + PADDING_MS)
    sample_2 = audio[sample_2_start:sample_2_end]
    
    output_file_2 = OUTPUT_DIR / "sample_silence_gap.wav"
    sample_2.export(str(output_file_2), format="wav")
    print(f"\n[OK] Sample 2 saved: {output_file_2}")
    print(f"     Time range: {sample_2_start}ms - {sample_2_end}ms ({len(sample_2)}ms)")
    print(f"     Covers: silence gap ({silence_start_ms}ms - {silence_end_ms}ms)")
else:
    print("\n[SKIP] Sample 2 not extracted (no silence gap found)")

# Also extract a wider context sample for better debugging
print("\n" + "="*70)
print("Extracting Wide Context Sample")
print("="*70)

wide_start = max(0, phrase_13_end_ms - 500)
wide_end = min(len(audio), phrase_14_end_ms + 500)
wide_sample = audio[wide_start:wide_end]

output_file_wide = OUTPUT_DIR / "sample_wide_context.wav"
wide_sample.export(str(output_file_wide), format="wav")
print(f"[OK] Wide context sample saved: {output_file_wide}")
print(f"     Time range: {wide_start}ms - {wide_end}ms ({len(wide_sample)}ms)")
print(f"     Shows 500ms before phrase 13 end and 500ms after phrase 14 end")

# Create info file
info_file = OUTPUT_DIR / "info.txt"
with open(info_file, 'w', encoding='utf-8') as f:
    f.write("Phrase 13 and 14 Boundary Debug Info\n")
    f.write("="*70 + "\n\n")
    f.write(f"Phrase 13 end (Whisper): {phrase_13_end_ms}ms\n")
    f.write(f"Phrase 14 start (Whisper): {phrase_14_start_ms}ms\n")
    f.write(f"Phrase 14 end (Whisper): {phrase_14_end_ms}ms\n")
    f.write(f"Gap (Whisper): {phrase_14_start_ms - phrase_13_end_ms}ms\n")
    f.write(f"\nSilence gap detection:\n")
    f.write(f"  silence_start_ms: {silence_start_ms}ms\n")
    f.write(f"  silence_end_ms: {silence_end_ms}ms\n")
    if silence_start_ms > 0 and silence_end_ms > 0:
        f.write(f"  Gap duration: {silence_end_ms - silence_start_ms}ms\n")
    f.write(f"\nSamples extracted:\n")
    f.write(f"  1. sample_phrase13_to_phrase14.wav: {sample_1_start}ms - {sample_1_end}ms\n")
    if silence_start_ms > 0 and silence_end_ms > 0:
        f.write(f"  2. sample_silence_gap.wav: {sample_2_start}ms - {sample_2_end}ms\n")
    f.write(f"  3. sample_wide_context.wav: {wide_start}ms - {wide_end}ms\n")

print(f"\n[OK] Info file saved: {info_file}")

print("\n" + "="*70)
print("Debug Samples Ready!")
print("="*70)
print(f"\nOutput directory: {OUTPUT_DIR.absolute()}")
print("\nListen to the samples to check:")
print("  1. Where phrase 13 actually ends")
print("  2. Where phrase 14 actually starts")
print("  3. Where the silence gap is located")

