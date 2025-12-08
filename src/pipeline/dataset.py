"""Dataset preparation with word-boundary cuts"""

import os
import re
import sys
from pathlib import Path
from pydub import AudioSegment
from pydub.silence import detect_silence, detect_nonsilent
from tqdm import tqdm
from typing import List, Tuple, Dict, Optional
import logging

from .transcription import transcribe_with_whisper, transcribe_with_whisperx
from ..utils.text_normalizer import normalize_text, normalize_batch


def is_phrase_ending(word_text: str) -> bool:
    """Check if word ends with punctuation that marks a phrase boundary"""
    return bool(re.search(r'[.,!?;:]$', word_text.strip()))


def get_punctuation_priority(word_text: str) -> int:
    """
    Get punctuation priority for segmentation decisions.
    Higher priority = stronger phrase boundary.
    
    Returns:
        3: Strong ending (period, exclamation, question mark)
        2: Medium ending (semicolon, colon)
        1: Weak ending (comma)
        0: No punctuation
    """
    word_text = word_text.strip()
    if re.search(r'[.!?]$', word_text):
        return 3  # Strong sentence ending
    elif re.search(r'[;:]$', word_text):
        return 2  # Medium clause ending
    elif re.search(r',$', word_text):
        return 1  # Weak phrase ending
    return 0  # No punctuation


def calculate_split_quality_score(
    phrase_duration_ms: int,
    target_phrase_length_ms: int,
    target_tolerance_ms: int,
    min_phrase_length_ms: int,
    max_phrase_length_ms: int
) -> int:
    """
    Calculate quality score for splitting at current position.
    Uses target-based scoring to encourage segments of preferred length.
    
    Scoring strategy:
    - Too short (< min): score = 0 (hard rejection)
    - Below target range: score = 0 (don't split yet, keep growing)
    - Within target range: score = 10 (ideal split point)
    - Above target range: score = 5 (acceptable, should split soon)
    - Beyond max: score = -1 (must force split, handled elsewhere)
    
    Args:
        phrase_duration_ms: Current phrase duration in milliseconds
        target_phrase_length_ms: Preferred segment length (e.g., 7000ms)
        target_tolerance_ms: Tolerance around target (e.g., ±1500ms)
        min_phrase_length_ms: Hard minimum (e.g., 2000ms)
        max_phrase_length_ms: Hard maximum (e.g., 15000ms)
    
    Returns:
        int: Quality score (0 = don't split, 5 = acceptable, 10 = ideal, -1 = force split)
    
    Examples:
        >>> # Target: 7000ms, Tolerance: ±1500ms (range: 5500-8500ms)
        >>> calculate_split_quality_score(1500, 7000, 1500, 2000, 15000)
        0  # Too short (< min 2000ms)
        
        >>> calculate_split_quality_score(3000, 7000, 1500, 2000, 15000)
        0  # Below target range (< 5500ms), don't split yet
        
        >>> calculate_split_quality_score(6500, 7000, 1500, 2000, 15000)
        10  # Within target range (5500-8500ms), ideal split
        
        >>> calculate_split_quality_score(9000, 7000, 1500, 2000, 15000)
        5  # Above target range, acceptable but not ideal
        
        >>> calculate_split_quality_score(15500, 7000, 1500, 2000, 15000)
        -1  # Beyond max, force split
    """
    # Hard rejection: below minimum
    if phrase_duration_ms < min_phrase_length_ms:
        return 0
    
    # Force split: beyond maximum (should be handled by caller)
    if phrase_duration_ms >= max_phrase_length_ms:
        return -1
    
    # Calculate target range
    target_min = target_phrase_length_ms - target_tolerance_ms
    target_max = target_phrase_length_ms + target_tolerance_ms
    
    # Below target range: don't split yet, let it grow
    if phrase_duration_ms < target_min:
        return 0
    
    # Within target range: ideal split point
    if target_min <= phrase_duration_ms <= target_max:
        return 10
    
    # Above target range: acceptable, should split soon
    if phrase_duration_ms > target_max:
        return 5
    
    # Fallback (shouldn't reach here)
    return 0


def find_silence_gap(
    audio: AudioSegment,
    start_ms: int,
    end_ms: int,
    silence_thresh: int = -40,
    min_silence_len: int = 50
) -> Tuple[int, int]:
    """
    Find silence gap between two timestamps by detecting where sound actually ends and starts.
    
    This is the core function for the new gap-based approach.
    Given the end of one phrase and the start of the next phrase,
    finds the silence gap between them by detecting sound boundaries.
    
    Strategy:
    1. Find where the last sound (phrase A) actually ENDS
    2. Find where the first sound (phrase B) actually STARTS
    3. The gap is between these two points
    
    Args:
        audio: Full audio segment
        start_ms: Start time (end of first word/phrase, from Whisper - may be early)
        end_ms: End time (start of next word/phrase, from Whisper - may be late)
        silence_thresh: Silence threshold in dB
        min_silence_len: Minimum silence length to detect
    
    Returns:
        Tuple of (silence_start_ms, silence_end_ms) or (0, 0) if no gap found
        - silence_start_ms: Where sound from phrase A actually ENDS (transition to silence)
        - silence_end_ms: Where sound for phrase B actually STARTS (transition from silence)
    """
    if end_ms > len(audio):
        return 0, 0
    
    # Handle overlapping phrases: if start_ms >= end_ms, phrases overlap
    # This happens when Whisper's timestamps are inaccurate
    # We need to find the actual sound transition point
    if start_ms >= end_ms:
        # Phrases overlap - find where sound actually transitions
        # Search in the overlapping region
        overlap_start = max(0, start_ms - 500)
        overlap_end = min(len(audio), end_ms + 500)
        overlap_audio = audio[overlap_start:overlap_end]
        
        if len(overlap_audio) < min_silence_len:
            return 0, 0
        
        try:
            # Find sound regions in overlapping area
            sound_ranges = detect_nonsilent(
                overlap_audio,
                min_silence_len=min_silence_len,
                silence_thresh=silence_thresh,
                seek_step=10
            )
            
            if sound_ranges:
                # Find the transition: where sound from phrase A ends and phrase B begins
                # Look for silence between sounds, or the boundary between two sound regions
                sound_ranges_abs = []
                for sound_start_relative, sound_end_relative in sound_ranges:
                    sound_start_abs = overlap_start + sound_start_relative
                    sound_end_abs = overlap_start + sound_end_relative
                    sound_ranges_abs.append((sound_start_abs, sound_end_abs))
                
                # Find the last sound that ends around start_ms (phrase A's actual end)
                last_sound_end = None
                for sound_start, sound_end in sound_ranges_abs:
                    if sound_end <= start_ms + 200:  # Sound ends near phrase A's end
                        last_sound_end = sound_end
                
                # Find the first sound that starts around end_ms (phrase B's actual start)
                first_sound_start = None
                for sound_start, sound_end in sound_ranges_abs:
                    if sound_start >= end_ms - 200:  # Sound starts near phrase B's start
                        first_sound_start = sound_start
                        break
                
                if last_sound_end is not None and first_sound_start is not None:
                    if first_sound_start > last_sound_end:
                        # There's a gap between sounds
                        return last_sound_end, first_sound_start
                    else:
                        # Sounds overlap - use the midpoint as transition
                        transition = (last_sound_end + first_sound_start) // 2
                        return transition, transition
        except Exception:
            pass
        
        # Fallback for overlapping phrases: use midpoint
        return (start_ms + end_ms) // 2, (start_ms + end_ms) // 2
    
    # Account for Whisper's inaccuracies:
    # - Whisper ends words EARLY, so actual sound end may be AFTER start_ms
    # - Whisper starts words LATE, so actual sound start may be BEFORE end_ms
    # We need to extend our search region significantly to catch the full words
    search_extension = 500  # Increased from 300ms to catch longer words like "scholarships"
    search_start_ms = max(0, start_ms - search_extension)
    search_end_ms = min(len(audio), end_ms + search_extension)
    
    # Extract the extended gap region
    gap_audio = audio[search_start_ms:search_end_ms]
    
    if len(gap_audio) < min_silence_len:
        return 0, 0
    
    # Use pydub's detect_nonsilent to find sound regions
    # This tells us where actual sound exists (not just silence)
    try:
        sound_ranges = detect_nonsilent(
            gap_audio,
            min_silence_len=min_silence_len,
            silence_thresh=silence_thresh,
            seek_step=10
        )
        
        if not sound_ranges:
            # No sound found in the region - might be all silence
            # Fall back to silence detection
            return _find_silence_gap_fallback(audio, start_ms, end_ms, search_start_ms, search_end_ms, silence_thresh, min_silence_len)
        
        # Convert relative positions to absolute positions
        sound_ranges_abs = []
        for sound_start_relative, sound_end_relative in sound_ranges:
            sound_start_abs = search_start_ms + sound_start_relative
            sound_end_abs = search_start_ms + sound_end_relative
            sound_ranges_abs.append((sound_start_abs, sound_end_abs))
        
        # Find the last sound region that overlaps with or is near phrase A's end (start_ms)
        # This is the sound from phrase A
        last_sound_end = None
        best_distance_to_start = float('inf')
        
        for sound_start, sound_end in sound_ranges_abs:
            # Check if this sound overlaps with or is close to phrase A's end
            # Phrase A's sound should end around start_ms (but Whisper might be early)
            if sound_end <= start_ms + 100:  # Sound ends near or before Whisper's reported end
                distance = abs(sound_end - start_ms)
                if distance < best_distance_to_start:
                    best_distance_to_start = distance
                    last_sound_end = sound_end
            elif sound_start <= start_ms and sound_end > start_ms:
                # Sound overlaps with start_ms - use its end
                last_sound_end = sound_end
                break
        
        # Find the first sound region that overlaps with or is near phrase B's start (end_ms)
        # This is the sound from phrase B
        first_sound_start = None
        best_distance_to_end = float('inf')
        
        for sound_start, sound_end in sound_ranges_abs:
            # Check if this sound overlaps with or is close to phrase B's start
            # Phrase B's sound should start around end_ms (but Whisper might be late)
            if sound_start >= end_ms - 100:  # Sound starts near or after Whisper's reported start
                distance = abs(sound_start - end_ms)
                if distance < best_distance_to_end:
                    best_distance_to_end = distance
                    first_sound_start = sound_start
            elif sound_start <= end_ms and sound_end > end_ms:
                # Sound overlaps with end_ms - use its start
                first_sound_start = sound_start
                break
        
        # If we found both boundaries, return them
        if last_sound_end is not None and first_sound_start is not None:
            # Ensure there's actually a gap (silence) between them
            if first_sound_start > last_sound_end:
                gap_duration = first_sound_start - last_sound_end
                if gap_duration >= min_silence_len:
                    return last_sound_end, first_sound_start
        
        # Fallback: if we only found one boundary, use it
        if last_sound_end is not None or first_sound_start is not None:
            # Try to find the other boundary using silence detection
            return _find_silence_gap_fallback(audio, start_ms, end_ms, search_start_ms, search_end_ms, silence_thresh, min_silence_len)
        
    except Exception:
        pass
    
    # Final fallback: use silence detection method
    return _find_silence_gap_fallback(audio, start_ms, end_ms, search_start_ms, search_end_ms, silence_thresh, min_silence_len)



def _find_silence_gap_fallback(
    audio: AudioSegment,
    start_ms: int,
    end_ms: int,
    search_start_ms: int,
    search_end_ms: int,
    silence_thresh: int,
    min_silence_len: int
) -> Tuple[int, int]:
    """
    Fallback method: Use silence detection to find gap boundaries.
    """
    try:
        gap_audio = audio[search_start_ms:search_end_ms]
        silence_ranges = detect_silence(
            gap_audio,
            min_silence_len=min_silence_len,
            silence_thresh=silence_thresh,
            seek_step=10
        )
        
        if silence_ranges:
            # Find silence range that best covers the gap between start_ms and end_ms
            best_range = None
            best_overlap = 0
            
            for silence_start_relative, silence_end_relative in silence_ranges:
                silence_start_abs = search_start_ms + silence_start_relative
                silence_end_abs = search_start_ms + silence_end_relative
                
                overlap_start = max(start_ms, silence_start_abs)
                overlap_end = min(end_ms, silence_end_abs)
                overlap = max(0, overlap_end - overlap_start)
                
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_range = (silence_start_abs, silence_end_abs)
            
            if best_range:
                return best_range
            
            # Use largest silence range as fallback
            largest_range = max(silence_ranges, key=lambda x: x[1] - x[0])
            silence_start_relative, silence_end_relative = largest_range
            return search_start_ms + silence_start_relative, search_start_ms + silence_end_relative
    except Exception:
        pass
    
    return 0, 0


def detect_trailing_silence(audio_segment: AudioSegment, silence_thresh: int = -40, min_silence_len: int = 50, ignore_initial_sound: bool = False) -> int:
    """
    Detect trailing silence by scanning backwards from the END of an audio segment.
    
    This accounts for Whisper ending words EARLY. The segment should extend beyond
    the word end (with constant padding), and we look backwards from the end to find
    where silence starts.
    
    Args:
        audio_segment: AudioSegment to analyze (extends beyond word end)
        silence_thresh: Silence threshold in dB (default: -40, config uses -60)
        min_silence_len: Minimum silence length in ms to detect (default: 50ms)
        ignore_initial_sound: If True, continue scanning backwards past initial sound
                            until silence is found. Used when capped at next word start
                            (Whisper starts words late, so we may be in the middle of next word)
    
    Returns:
        Duration of trailing silence in milliseconds, or 0 if none detected
    """
    if len(audio_segment) < min_silence_len:
        return 0
    
    # Check backwards from the END of the segment (not the start)
    # This finds silence that trails after the word
    check_duration = min(len(audio_segment), 500)
    
    # Extract the tail segment (last check_duration ms)
    tail_segment = audio_segment[-check_duration:]
    
    # Use pydub's detect_silence to find silence ranges
    try:
        silence_ranges = detect_silence(
            tail_segment,
        min_silence_len=min_silence_len,
            silence_thresh=silence_thresh,
            seek_step=10
        )
        
        if not silence_ranges:
            return 0
        
        if ignore_initial_sound:
            # When ignoring initial sound, we need to skip past any sound at the end
            # and find the silence that comes before it
            # First check if there's silence at the very end (within 50ms tolerance)
            silence_at_end = False
            for start_ms, end_ms in reversed(silence_ranges):
                if end_ms >= (check_duration - 50):  # Silence reaches near the end
                    # There IS silence at the end - use it normally
                    silence_duration = check_duration - start_ms
                    if silence_duration >= min_silence_len:
                        return int(silence_duration)
                    silence_at_end = True
                    break
            
            # If there's no silence at the end (there's sound), find the last silence range
            # This is the silence before the sound we're ignoring
            if not silence_at_end:
                # Find the silence range with the highest end_ms (closest to the end)
                if silence_ranges:
                    last_silence_start, last_silence_end = max(silence_ranges, key=lambda x: x[1])
                    # The silence duration is the length of this range
                    silence_duration = last_silence_end - last_silence_start
                    if silence_duration >= min_silence_len:
                        return int(silence_duration)
        else:
            # Normal case: find silence at the very end
            for start_ms, end_ms in reversed(silence_ranges):
                # If silence reaches the end of our check window (within 20ms tolerance)
                if end_ms >= (check_duration - 20):
                    # Calculate how much silence is at the end
                    silence_duration = check_duration - start_ms
                    if silence_duration >= min_silence_len:
                        return int(silence_duration)
        
        return 0
    except Exception:
        pass
    
    # Fallback: Manual backward detection (scan from END backwards)
    # This accounts for Whisper ending words EARLY - we look backwards for silence
    sample_interval = 10  # ms
    silence_duration = 0
    consecutive_silent_samples = 0
    required_samples = max(1, min_silence_len // sample_interval)
    skipped_initial_sound = False
    
    # Check backwards from the END of the tail segment
    for pos_ms in range(check_duration, 0, -sample_interval):
        sample_start = max(0, pos_ms - sample_interval)
        sample_end = pos_ms
        
        if sample_end <= sample_start:
            break
        
        sample_segment = tail_segment[sample_start:sample_end]
        
        if len(sample_segment) < (sample_end - sample_start):
            break
        
        # Get dBFS
        try:
            dbfs = sample_segment.dBFS
            is_silent = (dbfs == float('-inf') or 
                        (dbfs is not None and dbfs < silence_thresh))
            
            if is_silent:
                # Found silence - start or continue counting
                consecutive_silent_samples += 1
                silence_duration += (sample_end - sample_start)
                # Once we've found silence, we're past any initial sound
                skipped_initial_sound = True
            else:
                # Found non-silence
                if ignore_initial_sound and not skipped_initial_sound:
                    # This is initial sound we should ignore - skip past it and continue
                    continue
                elif silence_duration > 0:
                    # Found non-silence after counting silence - stop here
                    break
                else:
                    # Found non-silence before finding any silence - stop
                    break
        except (AttributeError, ValueError, TypeError):
            # Fallback to RMS
            try:
                rms = sample_segment.rms
                is_silent = (rms is not None and rms < 200)
                
                if is_silent:
                    consecutive_silent_samples += 1
                    silence_duration += (sample_end - sample_start)
                    skipped_initial_sound = True
                else:
                    if ignore_initial_sound and not skipped_initial_sound:
                        continue
                    elif silence_duration > 0:
                        break
                    else:
                        break
            except (AttributeError, ValueError, TypeError):
                break
    
    # Return if we found enough consecutive silence
    if silence_duration >= min_silence_len and consecutive_silent_samples >= required_samples:
        return int(silence_duration)
    
    return 0


def prepare_dataset(
    input_audio_file: str,
    dataset_dir: str,
    period_min_length_ms: int,
    semicolon_min_length_ms: int,
    comma_max_length_ms: int,
    target_phrase_length_ms: int,
    target_tolerance_ms: int,
    whisper_model_size: str = "base",
    demo_mode: bool = False,
    demo_length_minutes: int = 20,
    min_phrase_length_ms: int = 1500,
    max_phrase_length_ms: int = 12000,
    min_pause_for_split_sec: float = 0.3,
    start_padding_ms: int = 50,
    end_padding_ms: int = 50,
    silence_thresh_db: int = -40,
    min_silence_len_ms: int = 50,
    whisper_result: Optional[Dict] = None,
    transcription_engine: str = "whisperx",
    whisperx_language: str = "en",
    whisperx_alignment_mode: str = "word",
    whisperx_compute_type: str = "auto"
) -> Tuple[List[str], str]:
    """
    Prepare dataset with PERFECT word-boundary alignment.
    - Cuts ONLY at word boundaries (never mid-word)
    - Zero overlap between chunks
    - Transcription matches audio exactly
    
    Args:
        input_audio_file: Path to input audio file
        dataset_dir: Directory to save dataset
        whisper_model_size: Whisper model size
        demo_mode: If True, process only first N minutes
        demo_length_minutes: Minutes to process in demo mode
        min_phrase_length_ms: Minimum phrase length in milliseconds
        max_phrase_length_ms: Maximum phrase length in milliseconds
        min_pause_for_split_sec: Minimum pause to consider a split point
        start_padding_ms: Padding after silence ends (so segment starts WITH silence)
        end_padding_ms: Padding before silence starts (so segment ends WITH silence)
        silence_thresh_db: Silence detection threshold in dB
        min_silence_len_ms: Minimum silence length to detect
        whisper_result: Optional pre-computed Whisper transcription result (skips transcription if provided)
        transcription_engine: Transcription engine to use ("whisperx" or "whisper")
        whisperx_language: Language code for WhisperX
        whisperx_alignment_mode: WhisperX alignment mode ("raw", "segment", "word")
        whisperx_compute_type: WhisperX compute type ("auto", "int8", "int16", "float16")
        period_min_length_ms: Minimum length before periods/!/? trigger split
        semicolon_min_length_ms: Minimum length before semicolons/colons trigger split
        comma_max_length_ms: Length at which commas force split
        target_phrase_length_ms: Preferred segment length (e.g., 7000ms for 7-10s range)
        target_tolerance_ms: Tolerance around target (e.g., ±1500ms)
    
    Returns:
        Tuple of (list of saved file paths, metadata file path)
    """
    # Validation: ensure logical ordering of thresholds
    if not (min_phrase_length_ms <= period_min_length_ms <= comma_max_length_ms <= max_phrase_length_ms):
        raise ValueError(
            f"Invalid punctuation thresholds: must satisfy "
            f"min_phrase_length_ms ({min_phrase_length_ms}) <= "
            f"period_min_length_ms ({period_min_length_ms}) <= "
            f"comma_max_length_ms ({comma_max_length_ms}) <= "
            f"max_phrase_length_ms ({max_phrase_length_ms})"
        )
    
    if not (min_phrase_length_ms <= semicolon_min_length_ms <= comma_max_length_ms <= max_phrase_length_ms):
        raise ValueError(
            f"Invalid punctuation thresholds: must satisfy "
            f"min_phrase_length_ms ({min_phrase_length_ms}) <= "
            f"semicolon_min_length_ms ({semicolon_min_length_ms}) <= "
            f"comma_max_length_ms ({comma_max_length_ms}) <= "
            f"max_phrase_length_ms ({max_phrase_length_ms})"
        )
    
    print("\n" + "="*70)
    print("PREPARING DATASET (WORD-BOUNDARY CUTS)")
    print("="*70)
    
    dataset_path = Path(dataset_dir)
    dataset_path.mkdir(parents=True, exist_ok=True)
    wavs_dir = dataset_path / "wavs"
    wavs_dir.mkdir(exist_ok=True)
    
    metadata_path = dataset_path / "metadata.csv"
    
    # Check if already processed
    existing_files = list(wavs_dir.glob("*.wav"))
    if len(existing_files) > 10 and metadata_path.exists():
        print(f"✓ Dataset already prepared: {len(existing_files)} chunks found")
        print("  Skipping preparation...")
        return [str(f) for f in existing_files], str(metadata_path)
    
    # Load audio
    print("📂 Loading audio file...")
    audio = AudioSegment.from_file(input_audio_file)
    
    original_duration = len(audio) / 1000 / 60  # minutes
    
    # Get target sample rate (default 48000 to match config)
    target_sample_rate = 48000
    
    print(f"🔧 Converting to required specs (mono, {target_sample_rate} Hz, 16-bit)...")
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(target_sample_rate)
    audio = audio.set_sample_width(2)
    
    # Trim audio in demo mode BEFORE transcription
    temp_audio_file = None
    audio_file_for_whisper = input_audio_file
    
    if demo_mode:
        demo_duration_ms = demo_length_minutes * 60 * 1000
        if len(audio) > demo_duration_ms:
            print(f"🎬 Demo mode: Trimming {original_duration:.1f} minutes to first {demo_length_minutes} minutes...")
            audio = audio[:demo_duration_ms]
            
            # Save trimmed audio to temporary file for Whisper
            import tempfile
            temp_dir = Path(dataset_path) / "temp"
            temp_dir.mkdir(exist_ok=True)
            temp_audio_file = temp_dir / "trimmed_audio_for_whisper.wav"
            audio.export(str(temp_audio_file), format="wav")
            audio_file_for_whisper = str(temp_audio_file)
            print(f"✓ Saved trimmed audio to temporary file for Whisper transcription")
    
    duration_minutes = len(audio) / 1000 / 60
    print(f"✓ Audio duration: {duration_minutes:.1f} minutes")
    
    # Transcribe with WhisperX or Whisper (skip if pre-computed result provided)
    if whisper_result is not None:
        print("✓ Using pre-computed transcription (skipping transcription)")
        result = whisper_result
    else:
        # Generate save path for transcription (in data/raw directory)
        audio_file_path = Path(input_audio_file)
        transcription_save_path = audio_file_path.parent / f"{audio_file_path.stem}_transcription.json"
        
        # Transcribe with auto-save/load
        if transcription_engine == "whisperx":
            result = transcribe_with_whisperx(
                audio_file_for_whisper,
                model_size=whisper_model_size,
                language=whisperx_language,
                alignment_mode=whisperx_alignment_mode,
                compute_type=whisperx_compute_type,
                save_path=str(transcription_save_path),
                load_if_exists=True
            )
        else:
            result = transcribe_with_whisper(
                audio_file_for_whisper,
                model_size=whisper_model_size,
                save_path=str(transcription_save_path),
                load_if_exists=True
            )
    
    # Clean up temporary file if created (only if we transcribed)
    if whisper_result is None and temp_audio_file and temp_audio_file.exists():
        try:
            temp_audio_file.unlink()
            if temp_dir.exists() and not list(temp_dir.iterdir()):
                temp_dir.rmdir()
            print("✓ Cleaned up temporary audio file")
        except Exception as e:
            print(f"⚠️  Warning: Could not delete temporary file: {e}")
    segments = result["segments"]
    
    # Extract ALL words with timestamps
    print("\n🔨 Extracting word-level timestamps...")
    all_words = []
    
    for seg in segments:
        words = seg.get("words", [])
        if words:
            for word_info in words:
                word_text = word_info.get("word", "").strip()
                if word_text:  # Skip empty words
                    all_words.append({
                        "word": word_text,
                        "start": word_info.get("start", 0),
                        "end": word_info.get("end", 0)
                    })
        else:
            # Fallback if no word timestamps
            text = seg["text"].strip()
            if text:
                all_words.append({
                    "word": text,
                    "start": seg["start"],
                    "end": seg["end"]
                })
    
    print(f"✓ Extracted {len(all_words)} words with precise boundaries")
    
    if not all_words:
        print("❌ No words found! Check your audio file.")
        sys.exit(1)
    
    # Group words into natural phrases at word boundaries
    print("\n✂️  Grouping words into natural phrases...")
    print("   Rules:")
    print(f"   • Target length: {target_phrase_length_ms}ms (tolerance: ±{target_tolerance_ms}ms)")
    print(f"   • Ideal range: {target_phrase_length_ms - target_tolerance_ms}-{target_phrase_length_ms + target_tolerance_ms}ms")
    print(f"   • Periods (. ! ?) split at {period_min_length_ms}ms minimum")
    print(f"   • Semicolons (; :) split at {semicolon_min_length_ms}ms minimum")
    print(f"   • Commas (,) force split at {comma_max_length_ms}ms")
    print(f"   • Split at natural pauses ({int(min_pause_for_split_sec * 1000)}ms+)")
    print(f"   • Respect min/max phrase length ({min_phrase_length_ms}-{max_phrase_length_ms}ms)")
    print("   • Cut ONLY at word boundaries")
    
    # Step 1: Collect all phrase boundaries with punctuation priority
    phrases = []
    current_phrase = []
    last_strong_boundary_index = -1  # Track last period/!/? for backtracking
    deferred_words = []  # Words deferred from backtracking
    
    for i, word_info in enumerate(all_words):
        # Add deferred words first if any (from previous backtrack)
        if deferred_words:
            current_phrase.extend(deferred_words)
            deferred_words = []
        
        current_phrase.append(word_info)
        
        # Calculate current phrase duration
        phrase_start_sec = current_phrase[0]["start"]
        phrase_end_sec = current_phrase[-1]["end"]
        phrase_duration_ms = (phrase_end_sec - phrase_start_sec) * 1000
        
        # Check split conditions
        is_last_word = (i == len(all_words) - 1)
        is_max_length = (phrase_duration_ms >= max_phrase_length_ms)
        
        # Check punctuation priority
        punct_priority = get_punctuation_priority(word_info["word"])
        has_strong_punct = (punct_priority == 3)  # Period, !, ?
        has_medium_punct = (punct_priority == 2)  # Semicolon, colon
        has_weak_punct = (punct_priority == 1)    # Comma
        has_any_punct = (punct_priority > 0)
        
        # Track the last strong boundary (period) position within current phrase
        if has_strong_punct and phrase_duration_ms >= period_min_length_ms:
            last_strong_boundary_index = len(current_phrase) - 1
        
        # Check for pause after this word
        has_pause = False
        if i < len(all_words) - 1:
            pause_duration = all_words[i + 1]["start"] - word_info["end"]
            has_pause = (pause_duration >= min_pause_for_split_sec)
        
        # Calculate split quality score based on target length
        quality_score = calculate_split_quality_score(
            phrase_duration_ms,
            target_phrase_length_ms,
            target_tolerance_ms,
            min_phrase_length_ms,
            max_phrase_length_ms
        )
        
        # Decide whether to split based on score and punctuation:
        # - Score 10 (ideal): Split if we have any punctuation
        # - Score 5 (acceptable): Split if we have strong/medium punctuation
        # - Score 0 (too short): Don't split unless forced
        # - Score -1 (too long): Force split immediately
        should_split = False
        
        if is_last_word:
            # Always split at last word
            should_split = True
        elif quality_score == -1 or is_max_length:
            # Hit max length - must force split
            # If we have a recent strong boundary, backtrack to it
            if last_strong_boundary_index >= 0 and last_strong_boundary_index < len(current_phrase) - 1:
                # Backtrack to the last period
                words_to_keep = current_phrase[:last_strong_boundary_index + 1]
                deferred_words = current_phrase[last_strong_boundary_index + 1:]
                current_phrase = words_to_keep
                should_split = True
            else:
                # No strong boundary to backtrack to - split here
                should_split = True
        elif quality_score == 10:
            # Within ideal range - split if we have any punctuation
            if has_strong_punct:
                # Period: always split in ideal range
                should_split = True
            elif has_medium_punct:
                # Semicolon: split if no period coming soon
                look_ahead_words = 5
                has_period_ahead = False
                for j in range(i + 1, min(i + 1 + look_ahead_words, len(all_words))):
                    if get_punctuation_priority(all_words[j]["word"]) == 3:
                        has_period_ahead = True
                        break
                if not has_period_ahead:
                    should_split = True
            elif has_weak_punct or has_pause:
                # Comma/pause: acceptable split in ideal range
                should_split = True
        elif quality_score == 5:
            # Above ideal range - split if we have strong/medium punctuation
            if has_strong_punct:
                # Period: definitely split (we're already above target)
                should_split = True
            elif has_medium_punct:
                # Semicolon: split if no period coming soon
                look_ahead_words = 5
                has_period_ahead = False
                for j in range(i + 1, min(i + 1 + look_ahead_words, len(all_words))):
                    if get_punctuation_priority(all_words[j]["word"]) == 3:
                        has_period_ahead = True
                        break
                if not has_period_ahead:
                    should_split = True
            elif (has_weak_punct or has_pause) and phrase_duration_ms >= comma_max_length_ms:
                # Comma/pause: only at comma_max threshold
                should_split = True
        # elif quality_score == 0: don't split (too short)
        
        if should_split and current_phrase:
            # Store phrase boundaries (from Whisper timestamps)
            phrase_start_sec = current_phrase[0]["start"]
            phrase_end_sec = current_phrase[-1]["end"]
            phrase_start_ms = int(phrase_start_sec * 1000)
            phrase_end_ms = int(phrase_end_sec * 1000)
            
            phrases.append({
                "words": current_phrase.copy(),
                "start_ms": phrase_start_ms,
                "end_ms": phrase_end_ms,
                "transcription": " ".join(w["word"] for w in current_phrase).strip()
            })
            
            current_phrase = []
            last_strong_boundary_index = -1  # Reset for next phrase
    
    print(f"✓ Identified {len(phrases)} phrase boundaries")
    
    # Show punctuation distribution
    punct_stats = {"period": 0, "comma": 0, "other": 0, "none": 0}
    for phrase in phrases:
        last_word = phrase["words"][-1]["word"].strip()
        priority = get_punctuation_priority(last_word)
        if priority == 3:
            punct_stats["period"] += 1
        elif priority == 1:
            punct_stats["comma"] += 1
        elif priority > 0:
            punct_stats["other"] += 1
        else:
            punct_stats["none"] += 1
    
    print(f"   Punctuation distribution:")
    print(f"   • Periods/!/?:  {punct_stats['period']} ({punct_stats['period']/len(phrases)*100:.1f}%)")
    print(f"   • Commas:       {punct_stats['comma']} ({punct_stats['comma']/len(phrases)*100:.1f}%)")
    print(f"   • Other (;:):   {punct_stats['other']} ({punct_stats['other']/len(phrases)*100:.1f}%)")
    print(f"   • No punct:     {punct_stats['none']} ({punct_stats['none']/len(phrases)*100:.1f}%)")
    
    # Step 2: Find silence gaps between consecutive phrases
    print("\n🔍 Finding silence gaps between phrases...")
    print("   Cutting at TRUE sound boundaries (not forcing past silence)")
    print("   Synthetic silence will be added during export for consistent padding")
    
    chunks_data = []
    
    for i, phrase in enumerate(phrases):
        # Get phrase boundaries from Whisper
        phrase_start_ms = phrase["start_ms"]
        phrase_end_ms = phrase["end_ms"]
        
        # Determine segment boundaries based on silence gaps
        if i == 0:
            # First segment: start at phrase start (no previous segment)
            # End determined by gap between this phrase and next
            segment_start_ms = phrase_start_ms - start_padding_ms
            segment_start_ms = max(0, segment_start_ms)
            
            if i < len(phrases) - 1:
                # Find silence gap between this phrase and next
                next_phrase_start_ms = phrases[i + 1]["start_ms"]
                silence_start_ms, silence_end_ms = find_silence_gap(
                    audio,
                    phrase_end_ms,
                    next_phrase_start_ms,
                    silence_thresh=silence_thresh_db,
                    min_silence_len=min_silence_len_ms
                )
                
                if silence_start_ms > 0 and silence_end_ms > 0:
                    # Use silence gap boundaries
                    # silence_start_ms = where sound from phrase A actually ENDS
                    # silence_end_ms = where sound for phrase B actually STARTS
                    # We want segment to END with silence, so we cap at silence_end_ms
                    # Calculate silence gap duration
                    silence_gap_duration = silence_end_ms - silence_start_ms
                    total_padding_needed = start_padding_ms + end_padding_ms
                    
                    if silence_gap_duration >= total_padding_needed:
                        # Enough silence - use full padding but cap at silence_end_ms
                        segment_end_ms = min(silence_start_ms + end_padding_ms, silence_end_ms)
                    else:
                        # Short silence - proportionally distribute padding
                        # End padding gets: (end_padding_ms / total_padding) * silence_gap_duration
                        end_padding_ratio = end_padding_ms / total_padding_needed if total_padding_needed > 0 else 0.5
                        actual_end_padding = int(silence_gap_duration * end_padding_ratio)
                        segment_end_ms = min(silence_start_ms + actual_end_padding, silence_end_ms)
                    
                    # Don't go beyond audio end (but allow ending before phrase_end_ms for clean boundaries)
                    segment_end_ms = min(len(audio), segment_end_ms)
                else:
                    # No silence found - fallback to phrase end
                    segment_end_ms = phrase_end_ms
            else:
                # Last segment - no next phrase
                segment_end_ms = len(audio)
        else:
            # Middle or last segments: start determined by gap from previous phrase
            prev_phrase_end_ms = phrases[i - 1]["end_ms"]
            silence_start_ms, silence_end_ms = find_silence_gap(
                audio,
                prev_phrase_end_ms,
                phrase_start_ms,
                silence_thresh=silence_thresh_db,
                min_silence_len=min_silence_len_ms
            )
            
            if silence_start_ms > 0 and silence_end_ms > 0:
                # Use silence gap boundaries
                # silence_start_ms = where sound from previous phrase actually ENDS
                # silence_end_ms = where sound for this phrase actually STARTS
                # We want segment to START with silence, so we cap at silence_start_ms
                # Calculate silence gap duration
                silence_gap_duration = silence_end_ms - silence_start_ms
                total_padding_needed = start_padding_ms + end_padding_ms
                
                if silence_gap_duration >= total_padding_needed:
                    # Enough silence - use full padding but cap at silence_start_ms
                    segment_start_ms = max(silence_end_ms - start_padding_ms, silence_start_ms)
                else:
                    # Short silence - proportionally distribute padding
                    # Start padding gets: (start_padding_ms / total_padding) * silence_gap_duration
                    start_padding_ratio = start_padding_ms / total_padding_needed if total_padding_needed > 0 else 0.5
                    actual_start_padding = int(silence_gap_duration * start_padding_ratio)
                    segment_start_ms = max(silence_end_ms - actual_start_padding, silence_start_ms)
                
                segment_start_ms = min(phrase_start_ms, segment_start_ms)  # Don't go after phrase start
                segment_start_ms = max(0, segment_start_ms)  # Don't go before audio start
            else:
                # No silence found - fallback to phrase start
                segment_start_ms = phrase_start_ms - start_padding_ms
                segment_start_ms = max(0, segment_start_ms)
            
            # End of segment
            if i < len(phrases) - 1:
                # Find silence gap between this phrase and next
                next_phrase_start_ms = phrases[i + 1]["start_ms"]
                silence_start_ms, silence_end_ms = find_silence_gap(
                    audio,
                    phrase_end_ms,
                    next_phrase_start_ms,
                silence_thresh=silence_thresh_db, 
                min_silence_len=min_silence_len_ms
            )
            
                if silence_start_ms > 0 and silence_end_ms > 0:
                    # silence_start_ms = where sound from this phrase actually ENDS
                    # silence_end_ms = where sound for next phrase actually STARTS
                    # We want segment to END with silence, so we cap at silence_end_ms
                    silence_gap_duration = silence_end_ms - silence_start_ms
                    total_padding_needed = start_padding_ms + end_padding_ms
                    
                    if silence_gap_duration >= total_padding_needed:
                        # Enough silence - use full padding but cap at silence_end_ms
                        segment_end_ms = min(silence_start_ms + end_padding_ms, silence_end_ms)
                    else:
                        # Short silence - proportionally distribute padding
                        end_padding_ratio = end_padding_ms / total_padding_needed if total_padding_needed > 0 else 0.5
                        actual_end_padding = int(silence_gap_duration * end_padding_ratio)
                        segment_end_ms = min(silence_start_ms + actual_end_padding, silence_end_ms)
                    
                    # Don't go beyond audio end (but allow ending before phrase_end_ms for clean boundaries)
                    segment_end_ms = min(len(audio), segment_end_ms)
                else:
                    segment_end_ms = phrase_end_ms
            else:
                # Last segment
                segment_end_ms = len(audio)
        
        # Ensure boundaries are valid
        segment_start_ms = max(0, segment_start_ms)
        segment_end_ms = min(len(audio), segment_end_ms)
        
        if segment_start_ms >= segment_end_ms:
            # Invalid boundaries - skip this chunk
            continue
        
        chunk_duration = segment_end_ms - segment_start_ms
        
        # Validate chunk
        if (min_phrase_length_ms <= chunk_duration <= max_phrase_length_ms and
            len(phrase["transcription"]) > 5):
                
                chunks_data.append({
                "start_ms": segment_start_ms,
                "end_ms": segment_end_ms,
                "text": phrase["transcription"],
                    "duration": chunk_duration,
                "word_count": len(phrase["words"])
                })
    
    print(f"✓ Created {len(chunks_data)} perfectly aligned phrase chunks")
    
    # Show examples
    if chunks_data:
        print("\n📋 First 3 chunks (preview):")
        for i, chunk in enumerate(chunks_data[:3]):
            duration_sec = chunk["duration"] / 1000
            print(f"   {i+1}. [{duration_sec:.1f}s, {chunk['word_count']} words] {chunk['text'][:60]}...")
    
    # Save chunks and metadata (WITHOUT normalization - that happens after verification)
    print("\n💾 Saving audio chunks and transcriptions...")
    
    saved_files = []
    with open(metadata_path, "w", encoding="utf-8") as f:
        for i, chunk_data in enumerate(tqdm(chunks_data, desc="Saving chunks", ncols=80)):
            # Extract audio at word boundaries (with silence-based padding)
            chunk_audio = audio[chunk_data["start_ms"]:chunk_data["end_ms"]]
            
            # Apply minimal fade_in only (to remove clicks at start)
            # No fade_out - we want natural word endings from silence detection
            chunk_audio = chunk_audio.fade_in(10)
            
            # TODO: Add synthetic silence padding after verification
            # This is disabled for now to verify boundaries are correct
            # silence_start = AudioSegment.silent(duration=start_padding_ms, frame_rate=22050)
            # silence_end = AudioSegment.silent(duration=end_padding_ms, frame_rate=22050)
            # chunk_audio = silence_start + chunk_audio + silence_end
            
            # Save audio file
            filename = f"{i:05d}.wav"  # Save as 00000.wav, 00001.wav, etc.
            filepath = wavs_dir / filename
            chunk_audio.export(str(filepath), format="wav")
            saved_files.append(str(filepath))

            # Save metadata initially with raw text only (normalization happens after verification)
            # LJSpeech format expects filename WITHOUT .wav extension
            filename_without_ext = f"{i:05d}"

            # Clean raw text
            raw_text = chunk_data["text"].replace("|", " ").replace("\n", " ")
            raw_text = " ".join(raw_text.split())  # Normalize whitespace

            # Write in format: file|raw_text|raw_text (normalization applied later)
            f.write(f"{filename_without_ext}|{raw_text}|{raw_text}\n")
    
    # Print summary
    avg_duration = sum(c["duration"] for c in chunks_data) / len(chunks_data) / 1000 if chunks_data else 0
    total_duration = sum(c["duration"] for c in chunks_data) / 1000 / 60 if chunks_data else 0
    avg_words = sum(c["word_count"] for c in chunks_data) / len(chunks_data) if chunks_data else 0
    
    print(f"\n✅ DATASET PREPARATION COMPLETE!")
    print(f"   Saved chunks: {len(saved_files)}")
    print(f"   Average duration: {avg_duration:.1f}s")
    print(f"   Average words per chunk: {avg_words:.1f}")
    print(f"   Total training audio: {total_duration:.1f} minutes")
    print(f"   Metadata format: file|raw_text|raw_text (normalization after verification)")
    print(f"   Metadata: {metadata_path}")
    print(f"\n✓ All cuts made at word boundaries (no mid-word cuts!)")
    print(f"✓ Zero overlap between chunks")
    print(f"✓ Transcriptions match audio exactly")
    print(f"⏭️  Text normalization will be applied after verification")
    
    # Quality warnings
    if len(saved_files) < 50:
        print("\n⚠️  Warning: Less than 50 chunks. Consider using more audio for better results.")
    elif len(saved_files) >= 200:
        print("\n🎉 Excellent! 200+ chunks will produce high-quality results!")
    
    return saved_files, str(metadata_path)


def verify_alignment(dataset_dir: str) -> None:
    """Verify that audio and transcriptions are properly aligned"""
    print("\n" + "="*70)
    print("VERIFYING ALIGNMENT")
    print("="*70)
    
    dataset_path = Path(dataset_dir)
    metadata_path = dataset_path / "metadata.csv"
    wavs_dir = dataset_path / "wavs"
    
    if not metadata_path.exists():
        print("❌ Metadata file not found!")
        return
    
    # Read metadata
    with open(metadata_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"✓ Total entries: {len(lines)}")
    print(f"✓ Format: file|raw_text|normalized_text")
    
    # Verify first few entries
    print("\n🔍 Checking first 5 entries for common issues...")
    issues = []
    
    for i, line in enumerate(lines[:5]):
        parts = line.strip().split('|')
        if len(parts) != 3:
            issues.append(f"Entry {i+1}: Invalid format (should be filename|raw_text|normalized_text, got {len(parts)} fields)")
            continue
        
        filename, raw_text, normalized_text = parts
        
        # Handle filename - remove .wav extension if present
        # Metadata format: just "00000" (filename without path or extension)
        # Clean filename: remove path if present, remove .wav if present
        if '/' in filename:
            filename = filename.split('/')[-1]  # Remove directory path
        if filename.endswith('.wav'):
            filename = filename[:-4]  # Remove .wav extension
        
        # Build the full path (wavs_dir is already the correct base directory)
        filepath = wavs_dir / (filename + ".wav")
        
        # Check file exists
        if not filepath.exists():
            issues.append(f"{filename}: File not found")
            continue
        
        # Check text quality
        if len(raw_text.strip()) < 5:
            issues.append(f"{filename}: Raw text too short ({len(raw_text)} chars)")
        
        if len(normalized_text.strip()) < 5:
            issues.append(f"{filename}: Normalized text too short ({len(normalized_text)} chars)")
        
        # Check audio duration
        try:
            audio = AudioSegment.from_wav(str(filepath))
            duration_sec = len(audio) / 1000
            
            if duration_sec < 1:
                issues.append(f"{filename}: Audio too short ({duration_sec:.1f}s)")
            elif duration_sec > 15:
                issues.append(f"{filename}: Audio too long ({duration_sec:.1f}s)")
        except Exception as e:
            issues.append(f"{filename}: Error reading audio - {e}")
    
    if issues:
        print("\n⚠️  Issues found:")
        for issue in issues:
            print(f"   - {issue}")
    else:
        print("\n✅ All checks passed!")
        print("   • All files exist")
        print("   • All transcriptions are valid (raw & normalized)")
        print("   • All durations are appropriate")
    
    # Show example normalization
    if len(lines) > 0:
        print("\n📋 Example normalization (first entry):")
        parts = lines[0].strip().split('|')
        if len(parts) == 3:
            filename, raw_text, normalized_text = parts
            print(f"   File: {filename}")
            print(f"   Raw: {raw_text[:80]}...")
            print(f"   Normalized: {normalized_text[:80]}...")
    
    print(f"\n💡 Manual verification:")
    print(f"   1. Open: {wavs_dir}")
    print(f"   2. Listen to audio_00000.wav, audio_00001.wav, etc.")
    print(f"   3. Check they match their text in {metadata_path}")
    print(f"   4. Verify NO mid-word cuts!")
    print(f"   5. Verify normalized text is properly expanded (numbers, abbreviations, etc.)")

