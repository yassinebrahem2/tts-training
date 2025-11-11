"""
Debug script to analyze silence gap detection for audio_00189
Extracts and saves different stages of the silence gap detection process
"""

import json
from pathlib import Path
from pydub import AudioSegment
from src.pipeline.dataset import find_silence_gap
from src.pipeline.transcription import transcribe_with_whisperx

# Configuration (from dataset.json)
SILENCE_THRESH_DB = -60
MIN_SILENCE_LEN_MS = 20
END_PADDING_MS = 50

# Paths
RAW_AUDIO = "data/raw/downloaded_audio.wav"
TRANSCRIPTION_FILE = "data/raw/downloaded_audio_transcription.json"
DEBUG_OUTPUT = Path("debug_audio_samples")
DEBUG_OUTPUT.mkdir(exist_ok=True)

print("="*70)
print("DEBUG: Silence Gap Detection for audio_00189")
print("="*70)

# Load audio
print("\n📂 Loading audio...")
audio = AudioSegment.from_file(RAW_AUDIO)
audio = audio.set_channels(1).set_frame_rate(22050).set_sample_width(2)

# Load transcription
print("📝 Loading transcription...")
transcription_path = Path(TRANSCRIPTION_FILE)
if transcription_path.exists():
    with open(transcription_path, 'r', encoding='utf-8') as f:
        result = json.load(f)
    print("✓ Loaded existing transcription")
else:
    print("❌ Transcription file not found!")
    exit(1)

# Extract all words
all_words = []
for seg in result["segments"]:
    words = seg.get("words", [])
    if words:
        for word_info in words:
            word_text = word_info.get("word", "").strip()
            if word_text:
                all_words.append({
                    "word": word_text,
                    "start": word_info.get("start", 0),
                    "end": word_info.get("end", 0)
                })

print(f"✓ Extracted {len(all_words)} words")

# Find phrase 189: ends with "previous three years."
print("\n🔍 Finding phrase 189...")
target_ending = "previous three years"

# Search for "previous three years" sequence
phrase_189_words = None
phrase_190_start_word = None

for i in range(len(all_words) - 2):
    word1 = all_words[i]["word"].strip('.,!?;:').lower()
    word2 = all_words[i + 1]["word"].strip('.,!?;:').lower()
    word3 = all_words[i + 2]["word"].strip('.,!?;:').lower()
    
    if word1 == "previous" and word2 == "three" and word3 == "years":
        # Found it! Get context - work backwards to find start
        phrase_start_idx = max(0, i - 15)  # About 15 words before
        phrase_end_idx = i + 3  # Include "years."
        phrase_189_words = all_words[phrase_start_idx:phrase_end_idx]
        
        # Next word should start next phrase
        if phrase_end_idx < len(all_words):
            phrase_190_start_word = all_words[phrase_end_idx]
        break

if not phrase_189_words:
    print("❌ Could not find phrase 189!")
    exit(1)

print(f"✓ Found phrase 189: {len(phrase_189_words)} words")
print(f"   First word: '{phrase_189_words[0]['word']}' at {phrase_189_words[0]['start']:.3f}s")
print(f"   Last word: '{phrase_189_words[-1]['word']}' at {phrase_189_words[-1]['end']:.3f}s")

if phrase_190_start_word:
    print(f"   Next word (phrase 190): '{phrase_190_start_word['word']}' at {phrase_190_start_word['start']:.3f}s")

# Get timestamps
phrase_189_end_ms = int(phrase_189_words[-1]["end"] * 1000)
phrase_190_start_ms = int(phrase_190_start_word["start"] * 1000) if phrase_190_start_word else len(audio)

print(f"\n📊 Whisper Timestamps:")
print(f"   Phrase 189 ends at: {phrase_189_end_ms}ms ({phrase_189_end_ms/1000:.3f}s)")
print(f"   Phrase 190 starts at: {phrase_190_start_ms}ms ({phrase_190_start_ms/1000:.3f}s)")
print(f"   Gap (Whisper): {phrase_190_start_ms - phrase_189_end_ms}ms")

# Run silence gap detection
print(f"\n🔍 Running find_silence_gap()...")
silence_start_ms, silence_end_ms = find_silence_gap(
    audio,
    phrase_189_end_ms,
    phrase_190_start_ms,
    silence_thresh=SILENCE_THRESH_DB,
    min_silence_len=MIN_SILENCE_LEN_MS
)

print(f"✓ Detected silence gap:")
print(f"   Silence starts at: {silence_start_ms}ms ({silence_start_ms/1000:.3f}s)")
print(f"   Silence ends at: {silence_end_ms}ms ({silence_end_ms/1000:.3f}s)")
print(f"   Gap duration: {silence_end_ms - silence_start_ms}ms")

# Calculate what the segment end would be
if silence_start_ms > 0 and silence_end_ms > 0:
    segment_end_ms = min(silence_start_ms + END_PADDING_MS, silence_end_ms)
    # Note: max(phrase_end_ms, segment_end_ms) was removed in the fix
    print(f"\n📐 Calculated segment_end_ms:")
    print(f"   silence_start_ms + {END_PADDING_MS}ms = {silence_start_ms + END_PADDING_MS}ms")
    print(f"   min(that, silence_end_ms={silence_end_ms}ms) = {segment_end_ms}ms")
    print(f"   Final segment_end_ms: {segment_end_ms}ms ({segment_end_ms/1000:.3f}s)")
else:
    segment_end_ms = phrase_189_end_ms
    print(f"\n⚠️  No silence gap detected! Using phrase end: {segment_end_ms}ms")

# Extract audio segments for listening
print(f"\n🎵 Extracting audio segments for analysis...")

# 1. Phrase ending (Whisper's boundary) - 500ms before to 200ms after
whisper_end_context_start = max(0, phrase_189_end_ms - 500)
whisper_end_context_end = min(len(audio), phrase_189_end_ms + 200)
segment_1 = audio[whisper_end_context_start:whisper_end_context_end]
segment_1.export(DEBUG_OUTPUT / "1_whisper_phrase_end_189.wav", format="wav")
print(f"   1. Whisper phrase end [{whisper_end_context_start}-{whisper_end_context_end}ms] (500ms before + 200ms after)")

# 2. Search region for silence gap (the extended area)
# When phrases overlap, we need to search MORE broadly
search_extension = 500
# Start: go back from the LATER of the two timestamps
# End: go forward from the EARLIER of the two timestamps
region_center_start = min(phrase_189_end_ms, phrase_190_start_ms)
region_center_end = max(phrase_189_end_ms, phrase_190_start_ms)
search_start = max(0, region_center_start - search_extension)
search_end = min(len(audio), region_center_end + search_extension)
segment_2 = audio[search_start:search_end]
segment_2.export(DEBUG_OUTPUT / "2_search_region_189.wav", format="wav")
print(f"   2. Search region [{search_start}-{search_end}ms] (±500ms around overlap region)")
print(f"      Note: Phrases overlap by {abs(phrase_190_start_ms - phrase_189_end_ms)}ms, searching {search_end - search_start}ms total")

# 3. Detected silence gap (the actual gap found)
if silence_start_ms > 0 and silence_end_ms > 0:
    segment_3 = audio[silence_start_ms:silence_end_ms]
    segment_3.export(DEBUG_OUTPUT / "3_detected_silence_gap_189.wav", format="wav")
    print(f"   3. Detected silence gap [{silence_start_ms}-{silence_end_ms}ms] ({silence_end_ms - silence_start_ms}ms)")
else:
    print(f"   3. (No silence gap detected)")

# 4. What gets included in segment (with padding)
segment_4_start = max(0, phrase_189_end_ms - 500)  # Context
segment_4_end = segment_end_ms
segment_4 = audio[segment_4_start:segment_4_end]
segment_4.export(DEBUG_OUTPUT / "4_segment_with_padding_189.wav", format="wav")
print(f"   4. Final segment end [{segment_4_start}-{segment_4_end}ms] (phrase + padding)")

# 5. What comes after (the part we DON'T want)
after_start = segment_end_ms
after_end = min(len(audio), segment_end_ms + 500)
segment_5 = audio[after_start:after_end]
segment_5.export(DEBUG_OUTPUT / "5_after_segment_end_189.wav", format="wav")
print(f"   5. After segment end [{after_start}-{after_end}ms] (what comes next)")

print(f"\n✅ Debug audio files saved to: {DEBUG_OUTPUT}")
print(f"\n🎧 Listen to these in order:")
print(f"   1. 1_whisper_phrase_end_189.wav - Where Whisper says phrase ends")
print(f"   2. 2_search_region_189.wav - Full area we search for silence")
print(f"   3. 3_detected_silence_gap_189.wav - The detected silence gap itself")
print(f"   4. 4_segment_with_padding_189.wav - What we include (phrase + padding)")
print(f"   5. 5_after_segment_end_189.wav - What comes after (should NOT have this)")

print(f"\n🔍 KEY QUESTION:")
print(f"   Does file #3 (detected_silence_gap_189.wav) contain the 'th' sound?")
print(f"   If YES: silence detection is ending too late (into next phrase)")
print(f"   If NO: padding calculation is extending too far")
print("="*70)
