# Audio Segment Length Distribution Analysis

## Quick Summary

Your pipeline creates segments using:
- **WhisperX word timestamps** → Punctuation-based grouping → Silence detection → Duration filtering

**Why 49.2% are 2-4 seconds:** Periods trigger splits immediately at 2000ms minimum, matching natural sentence length (2-6s).

---

## 1. Critical Parameters

**File:** `configs/dataset.json`

| Parameter | Value | Effect |
|-----------|-------|--------|
| `min_phrase_length_ms` | 2000 | Hard floor - rejects segments < 2s |
| `max_phrase_length_ms` | 15000 | Hard ceiling - rejects segments > 15s |
| `silence_thresh_db` | -60 | Very sensitive (-60 dB = silence) |
| `min_silence_len_ms` | 20 | Detects silences ≥20ms |
| `min_pause_for_split_sec` | 0.3 | Pauses ≥300ms can trigger splits |
| `start_padding_ms` | 50 | Silence before speech |
| `end_padding_ms` | 50 | Silence after speech |

**No maximum silence duration parameter** - accepts all silence lengths.

---

## 2. How Segments Are Created

### Pipeline Flow
```
Raw Audio 
  ↓
WhisperX Transcription (word timestamps)
  ↓
Phrase Grouping (punctuation-priority)
  ↓
Silence Gap Detection (acoustic boundaries)
  ↓
Duration Filtering (2000-15000ms)
  ↓
Export WAV files
```

### Punctuation Priority System
```python
Priority 3 (Strong): Period, !, ?      → Splits at 2000ms minimum
Priority 2 (Medium): Semicolon, colon  → Splits at 2000ms (no period ahead)
Priority 1 (Weak):   Comma             → Splits at 11,250ms (75% of max)
Priority 0:          No punctuation    → No split
```

**Key Logic:**
- Periods **always** split at 2000ms minimum
- Commas **only** split at 11,250ms (75% × 15,000ms)
- Max length forces split (backtracks to last period if exists)

### Example
```
"Welcome to today's video."           → 2.1s → SPLIT (period at min)
"Today we're talking about X,"        → 4.2s → NO SPLIT (comma needs 11.25s)
"and how to apply."                   → 3.7s → SPLIT (period)
```

---

## 3. Duration Filtering

**When:** After boundary calculation (Stage 7 of 9)

**Rules:**
```python
if duration < 2000ms or duration > 15000ms:
    reject_segment()  # Permanently discarded
```

**Rejection reasons:**
- Duration < 2000ms
- Duration > 15000ms  
- Text < 5 characters
- Invalid boundaries (start ≥ end)

---

## 4. Key Functions

### Core Functions (src/pipeline/dataset.py)

```python
get_punctuation_priority(word: str) -> int
# Returns: 3=period, 2=semicolon, 1=comma, 0=none

find_silence_gap(audio, start_ms, end_ms, ...) -> (int, int)
# Finds actual silence between phrases (±500ms search)
# Returns: (silence_start, silence_end) or (0, 0)

prepare_dataset(input_audio, dataset_dir, ...) -> (files, metadata)
# Main orchestration function
# Lines ~600-1200 in src/pipeline/dataset.py
```

### Transcription (src/pipeline/transcription.py)
```python
transcribe_with_whisperx(audio_file, ...) -> dict
# Returns word timestamps: {"word": "text", "start": 15.24, "end": 15.68}
```

---

## 5. Why 49.2% in 2-4 Second Range?

**Root causes:**

1. **Minimum threshold (2000ms)**
   - Rejects all segments < 2s
   - Creates artificial floor

2. **Period-based splitting**
   - Splits at 2000ms as soon as period is found
   - Most English sentences: 2-6 seconds

3. **Comma avoidance**
   - Commas don't split until 11,250ms
   - Short clauses combine into 2-4s segments

4. **Natural speech patterns**
   - Typical sentence: 2-4 seconds
   - Longer segments need multiple sentences without periods

5. **Backtracking logic**
   - When hitting 15,000ms, splits at last period
   - Creates 2-7s segments (not 10-15s)

**Distribution breakdown:**
```
49.2% (2-4s):   Most sentences naturally 2-4s + period-based splits
34.6% (4-7s):   Longer sentences or combined short sentences
7.5%  (7-10s):  Continuous speech without periods (rare)
0.8%  (10-15s): Very long sentences (extremely rare)
```

---

## 6. Silence Detection Details

### find_silence_gap() Strategy
```
Phrase A end (Whisper: 10.5s)    Phrase B start (Whisper: 11.2s)
            ↓                                    ↓
Actual:  "worlD" [----SILENCE----] "How"
              ↑                          ↑
         Real end (10.7s)         Real start (11.0s)

Search: ±500ms extension to compensate for Whisper inaccuracy
Method: detect_nonsilent() finds sound regions → infers silence gap
```

**Parameters used:**
- `silence_thresh_db`: -60 (very sensitive)
- `min_silence_len_ms`: 20 (very short)

**Fallbacks:**
1. `detect_silence()` if sound detection fails
2. Whisper timestamps if all detection fails

---

## 7. Processing Timeline

**When does duration filtering happen?**

```
Stage 1-3: Transcription & word extraction
Stage 4:   Phrase grouping (punctuation)
Stage 5:   Silence gap detection
Stage 6:   Boundary calculation
Stage 7:   → DURATION FILTERING ← (reject < 2000ms or > 15000ms)
Stage 8:   Export WAV files
Stage 9:   Verification (optional)
```

**Important:** Rejected segments never reach export - permanently lost.

---

## 8. File Reference

### Config
- `configs/dataset.json` - All parameters

### Code
- `src/pipeline/dataset.py` - Main segmentation logic (1200 lines)
  - Lines ~100-350: `find_silence_gap()`
  - Lines ~800-950: Phrase grouping algorithm  
  - Lines ~950-1100: Boundary calculation
  - Lines ~1105-1120: Duration filtering
  
- `src/pipeline/transcription.py` - WhisperX interface
- `main.py` - Full pipeline orchestration

---

## 9. Summary

**Current behavior:**
- Periods split at 2000ms minimum → creates 2-4s clustering
- Commas only split at 11,250ms → prevents longer segments
- Natural sentence length (2-6s) → matches your distribution

**To change distribution, you'd need to modify:**
- Minimum duration threshold (currently 2000ms)
- Punctuation split logic (period priority at minimum)
- Comma split threshold (currently 75% of max)
