#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Debug script to investigate audio_00013 and audio_00014 boundary issues"""

import json
from pathlib import Path
from pydub import AudioSegment
from pydub.silence import detect_nonsilent, detect_silence
import sys

# Fix Windows console encoding
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

sys.path.insert(0, str(Path(__file__).parent))
from src.pipeline.dataset import find_silence_gap

# Load audio
audio_file = "data/raw/downloaded_audio.wav"
audio = AudioSegment.from_file(audio_file)
audio = audio.set_channels(1).set_frame_rate(22050).set_sample_width(2)
print(f"[OK] Loaded audio: {len(audio)/1000/60:.1f} minutes\n")

# Load Whisper transcription
transcription_file = "data/raw/downloaded_audio_whisper_transcription.json"
with open(transcription_file, 'r', encoding='utf-8') as f:
    whisper_result = json.load(f)

# Find phrases 13 and 14
print("="*70)
print("Finding Phrase 13 and 14 boundaries from Whisper")
print("="*70)

all_words = []
for seg in whisper_result["segments"]:
    words = seg.get("words", [])
    if words:
        for word_info in words:
            word_text = word_info.get("word", "").strip()
            if word_text:
                all_words.append({
                    "word": word_text,
                    "start": word_info.get("start", 0) * 1000,  # Convert to ms
                    "end": word_info.get("end", 0) * 1000
                })

# Find phrase 13 (should be "Last year, I was accepted by three Division I universities on full scholarships.")
# Find phrase 14 (should be "I chose Northwestern...")

phrase_13_text = "Last year, I was accepted by three Division I universities on full scholarships."
phrase_14_text = "I chose Northwestern"

phrase_13_start_ms = None
phrase_13_end_ms = None
phrase_14_start_ms = None
phrase_14_end_ms = None

# Search for phrase 13
for i in range(len(all_words)):
    # Check if we have enough words for phrase 13
    if i + 15 < len(all_words):
        test_phrase = " ".join([w["word"] for w in all_words[i:i+15]]).strip()
        if phrase_13_text.lower().replace(".", "").replace(",", "") in test_phrase.lower().replace(".", "").replace(",", ""):
            phrase_13_start_ms = int(all_words[i]["start"])
            phrase_13_end_ms = int(all_words[i+14]["end"])
            print(f"\n[OK] Found Phrase 13:")
            print(f"  Text: {test_phrase[:80]}...")
            print(f"  Whisper says: {phrase_13_start_ms}ms - {phrase_13_end_ms}ms")
            print(f"  Last word: '{all_words[i+14]['word']}' ends at {phrase_13_end_ms}ms")
            break

# Search for phrase 14
for i in range(len(all_words)):
    if i + 5 < len(all_words):
        test_phrase = " ".join([w["word"] for w in all_words[i:i+5]]).strip()
        if phrase_14_text.lower() in test_phrase.lower():
            phrase_14_start_ms = int(all_words[i]["start"])
            phrase_14_end_ms = int(all_words[i+4]["end"])
            print(f"\n[OK] Found Phrase 14:")
            print(f"  Text: {test_phrase}")
            print(f"  Whisper says: {phrase_14_start_ms}ms - {phrase_14_end_ms}ms")
            print(f"  First word: '{all_words[i]['word']}' starts at {phrase_14_start_ms}ms")
            break

if phrase_13_end_ms is None or phrase_14_start_ms is None:
    print("\n❌ Could not find phrases in transcription")
    sys.exit(1)

# Check the gap between phrase 13 and 14
gap_start = phrase_13_end_ms
gap_end = phrase_14_start_ms
print(f"\n" + "="*70)
print("Analyzing Gap Between Phrases")
print("="*70)
print(f"Phrase 13 ends: {phrase_13_end_ms}ms")
print(f"Phrase 14 starts: {phrase_14_start_ms}ms")
print(f"Gap size: {gap_end - gap_start}ms")

# Extract the gap region with extended search (500ms)
search_extension = 500
search_start_ms = max(0, phrase_13_end_ms - search_extension)
search_end_ms = min(len(audio), phrase_14_start_ms + search_extension)
gap_audio = audio[search_start_ms:search_end_ms]

print(f"\nSearch region: {search_start_ms}ms - {search_end_ms}ms (extended by ±{search_extension}ms)")

# Use detect_nonsilent to find sound regions
print(f"\n" + "="*70)
print("Finding Sound Regions (detect_nonsilent)")
print("="*70)
sound_ranges = detect_nonsilent(
    gap_audio,
    min_silence_len=20,
    silence_thresh=-60,
    seek_step=10
)

sound_ranges_abs = []
for sound_start_relative, sound_end_relative in sound_ranges:
    sound_start_abs = search_start_ms + sound_start_relative
    sound_end_abs = search_start_ms + sound_end_relative
    sound_ranges_abs.append((sound_start_abs, sound_end_abs))
    duration = sound_end_abs - sound_start_abs
    print(f"  Sound: {sound_start_abs}ms - {sound_end_abs}ms ({duration}ms)")

# Find what find_silence_gap returns
print(f"\n" + "="*70)
print("Testing find_silence_gap() Function")
print("="*70)
silence_start_ms, silence_end_ms = find_silence_gap(
    audio,
    phrase_13_end_ms,
    phrase_14_start_ms,
    silence_thresh=-60,
    min_silence_len=20
)

print(f"find_silence_gap returned:")
print(f"  silence_start_ms: {silence_start_ms}ms (where phrase 13 sound ENDS)")
print(f"  silence_end_ms: {silence_end_ms}ms (where phrase 14 sound STARTS)")

if silence_start_ms > 0 and silence_end_ms > 0:
    gap_duration = silence_end_ms - silence_start_ms
    print(f"  Gap duration: {gap_duration}ms")
    print(f"\n  This means:")
    print(f"    - Phrase 13's sound ends at {silence_start_ms}ms")
    print(f"    - Phrase 14's sound starts at {silence_end_ms}ms")
    print(f"    - Silence gap between them: {gap_duration}ms")
else:
    print(f"  [ERROR] No gap found!")

# Check what the actual audio segments would be with current logic
print(f"\n" + "="*70)
print("Current Chunking Logic Result")
print("="*70)
start_padding_ms = 50
end_padding_ms = 50

if silence_start_ms > 0 and silence_end_ms > 0:
    # Segment 13 end calculation
    silence_gap_duration = silence_end_ms - silence_start_ms
    total_padding_needed = start_padding_ms + end_padding_ms
    
    if silence_gap_duration >= total_padding_needed:
        segment_13_end_ms = min(silence_start_ms + end_padding_ms, silence_end_ms)
    else:
        end_padding_ratio = end_padding_ms / total_padding_needed if total_padding_needed > 0 else 0.5
        actual_end_padding = int(silence_gap_duration * end_padding_ratio)
        segment_13_end_ms = min(silence_start_ms + actual_end_padding, silence_end_ms)
    
    # Segment 14 start calculation
    if silence_gap_duration >= total_padding_needed:
        segment_14_start_ms = max(silence_end_ms - start_padding_ms, silence_start_ms)
    else:
        start_padding_ratio = start_padding_ms / total_padding_needed if total_padding_needed > 0 else 0.5
        actual_start_padding = int(silence_gap_duration * start_padding_ratio)
        segment_14_start_ms = max(silence_end_ms - actual_start_padding, silence_start_ms)
    
    print(f"Segment 13 would end at: {segment_13_end_ms}ms")
    print(f"Segment 14 would start at: {segment_14_start_ms}ms")
    overlap_check = "[ERROR] OVERLAP!" if segment_14_start_ms < segment_13_end_ms else "[OK] No overlap"
    print(f"  Overlap check: {overlap_check}")
    
    # Extract audio at boundaries to check
    print(f"\nChecking audio at boundaries:")
    print(f"  Audio at {segment_13_end_ms-50}ms to {segment_13_end_ms+50}ms (Segment 13 end):")
    check_seg_13 = audio[max(0, segment_13_end_ms-50):min(len(audio), segment_13_end_ms+50)]
    
    print(f"  Audio at {segment_14_start_ms-50}ms to {segment_14_start_ms+50}ms (Segment 14 start):")
    check_seg_14 = audio[max(0, segment_14_start_ms-50):min(len(audio), segment_14_start_ms+50)]
    
else:
    print("[ERROR] Could not calculate segments (no gap found)")

print("\n" + "="*70)
print("Analysis Complete")
print("="*70)

