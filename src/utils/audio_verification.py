"""Audio verification utilities for dataset quality checks"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional
from pydub import AudioSegment
from pydub.silence import detect_silence, detect_nonsilent


def detect_leading_silence(
    audio_segment: AudioSegment,
    silence_thresh_db: int = -60,
    min_silence_len_ms: int = 20,
    check_duration_ms: int = 300
) -> Tuple[int, bool]:
    """
    Detect leading silence at the start of an audio segment.
    
    Args:
        audio_segment: AudioSegment to analyze
        silence_thresh_db: Silence threshold in dB (default: -60)
        min_silence_len_ms: Minimum silence length to consider valid (default: 20ms)
        check_duration_ms: How far from the start to check (default: 300ms)
    
    Returns:
        Tuple of (silence_duration_ms, has_valid_silence)
        - silence_duration_ms: Duration of detected silence in milliseconds
        - has_valid_silence: True if silence meets minimum length requirement
    """
    if len(audio_segment) < min_silence_len_ms:
        return 0, False
    
    # Check the first portion of audio
    check_duration = min(len(audio_segment), check_duration_ms)
    head_segment = audio_segment[:check_duration]
    
    # Use pydub's detect_silence function (from pydub.silence module)
    try:
        silence_ranges = detect_silence(
            head_segment,
            min_silence_len=min_silence_len_ms,
            silence_thresh=silence_thresh_db,
            seek_step=10  # Check every 10ms for better accuracy
        )
        if silence_ranges:
            # Find silence at the very start
            for start_ms, end_ms in silence_ranges:
                if start_ms <= 20:  # Silence starts at or near the beginning
                    silence_duration = end_ms - start_ms
                    has_valid = silence_duration >= min_silence_len_ms
                    return int(silence_duration), has_valid
        return 0, False
    except Exception:
        # If pydub method fails, fall back to manual detection
        pass
    
    # Fallback: Manual detection using dBFS/RMS
    sample_interval = 10  # ms
    silence_duration = 0
    consecutive_silent_samples = 0
    required_samples = max(1, min_silence_len_ms // sample_interval)
    
    # Check from the start forward
    for pos_ms in range(0, check_duration, sample_interval):
        sample_start = pos_ms
        sample_end = min(pos_ms + sample_interval, check_duration)
        
        if sample_end <= sample_start:
            break
        
        sample_segment = head_segment[sample_start:sample_end]
        
        if len(sample_segment) < (sample_end - sample_start):
            break
        
        # Check dBFS
        try:
            dbfs = sample_segment.dBFS
            is_silent = (dbfs == float('-inf') or 
                        (dbfs is not None and dbfs < silence_thresh_db))
            
            if is_silent:
                consecutive_silent_samples += 1
                silence_duration += (sample_end - sample_start)
            else:
                # Found non-silence, stop counting
                break
        except (AttributeError, ValueError, TypeError):
            # Fallback to RMS
            try:
                rms = sample_segment.rms
                is_silent = (rms is not None and rms < 200)
                
                if is_silent:
                    consecutive_silent_samples += 1
                    silence_duration += (sample_end - sample_start)
                else:
                    break
            except (AttributeError, ValueError, TypeError):
                break
    
    has_valid = (silence_duration >= min_silence_len_ms and 
                 consecutive_silent_samples >= required_samples)
    return int(silence_duration), has_valid


def detect_trailing_silence(
    audio_segment: AudioSegment,
    silence_thresh_db: int = -60,
    min_silence_len_ms: int = 20,
    check_duration_ms: int = 300
) -> Tuple[int, bool]:
    """
    Detect trailing silence at the end of an audio segment.
    
    Args:
        audio_segment: AudioSegment to analyze
        silence_thresh_db: Silence threshold in dB (default: -60)
        min_silence_len_ms: Minimum silence length to consider valid (default: 20ms)
        check_duration_ms: How far from the end to check (default: 300ms)
    
    Returns:
        Tuple of (silence_duration_ms, has_valid_silence)
        - silence_duration_ms: Duration of detected silence in milliseconds
        - has_valid_silence: True if silence meets minimum length requirement
    """
    if len(audio_segment) < min_silence_len_ms:
        return 0, False
    
    # Check the last portion of audio
    check_duration = min(len(audio_segment), check_duration_ms)
    tail_segment = audio_segment[-check_duration:]
    
    # Use pydub's detect_silence function (from pydub.silence module)
    try:
        silence_ranges = detect_silence(
            tail_segment,
            min_silence_len=min_silence_len_ms,
            silence_thresh=silence_thresh_db,
            seek_step=10  # Check every 10ms for better accuracy
        )
        if silence_ranges:
            # Find silence at the very end
            for start_ms, end_ms in reversed(silence_ranges):
                if end_ms >= (check_duration - 20):
                    silence_duration = check_duration - start_ms
                    has_valid = silence_duration >= min_silence_len_ms
                    return int(silence_duration), has_valid
        return 0, False
    except Exception:
        # If pydub method fails, fall back to manual detection
        pass
    
    # Fallback: Manual detection using dBFS/RMS
    sample_interval = 10  # ms
    silence_duration = 0
    consecutive_silent_samples = 0
    required_samples = max(1, min_silence_len_ms // sample_interval)
    
    # Check from the end backwards
    for pos_ms in range(check_duration, 0, -sample_interval):
        sample_start = max(0, pos_ms - sample_interval)
        sample_end = pos_ms
        
        if sample_end <= sample_start:
            break
        
        sample_segment = tail_segment[sample_start:sample_end]
        
        if len(sample_segment) < (sample_end - sample_start):
            break
        
        # Check dBFS
        try:
            dbfs = sample_segment.dBFS
            is_silent = (dbfs == float('-inf') or 
                        (dbfs is not None and dbfs < silence_thresh_db))
            
            if is_silent:
                consecutive_silent_samples += 1
                silence_duration += (sample_end - sample_start)
            else:
                # Found non-silence, stop counting
                break
        except (AttributeError, ValueError, TypeError):
            # Fallback to RMS
            try:
                rms = sample_segment.rms
                is_silent = (rms is not None and rms < 200)
                
                if is_silent:
                    consecutive_silent_samples += 1
                    silence_duration += (sample_end - sample_start)
                else:
                    break
            except (AttributeError, ValueError, TypeError):
                break
    
    has_valid = (silence_duration >= min_silence_len_ms and 
                 consecutive_silent_samples >= required_samples)
    return int(silence_duration), has_valid


def verify_audio_silence(
    audio_file: Path,
    silence_thresh_db: int = -60,
    min_silence_len_ms: int = 20,
    min_expected_silence_ms: int = 50
) -> Dict[str, any]:
    """
    Verify that an audio file starts and ends with silence.
    
    Args:
        audio_file: Path to audio file
        silence_thresh_db: Silence threshold in dB
        min_silence_len_ms: Minimum silence length to detect
        min_expected_silence_ms: Minimum expected silence for validation (default: 50ms)
    
    Returns:
        Dictionary with verification results:
        {
            "file": str,
            "starts_with_silence": bool,
            "ends_with_silence": bool,
            "leading_silence_ms": int,
            "trailing_silence_ms": int,
            "meets_minimum": bool,
            "duration_ms": int,
            "issues": List[str],  # e.g., ["starts_with_sound", "ends_with_sound"]
            "error": Optional[str]
        }
    """
    result = {
        "file": str(audio_file.name),
        "starts_with_silence": False,
        "ends_with_silence": False,
        "leading_silence_ms": 0,
        "trailing_silence_ms": 0,
        "meets_minimum": False,
        "duration_ms": 0,
        "issues": [],
        "error": None
    }
    
    try:
        audio = AudioSegment.from_wav(str(audio_file))
        result["duration_ms"] = len(audio)
        
        # Check leading silence (start)
        leading_silence, has_leading = detect_leading_silence(
            audio,
            silence_thresh_db=silence_thresh_db,
            min_silence_len_ms=min_silence_len_ms
        )
        
        # Check trailing silence (end)
        trailing_silence, has_trailing = detect_trailing_silence(
            audio,
            silence_thresh_db=silence_thresh_db,
            min_silence_len_ms=min_silence_len_ms
        )
        
        result["starts_with_silence"] = has_leading
        result["ends_with_silence"] = has_trailing
        result["leading_silence_ms"] = leading_silence
        result["trailing_silence_ms"] = trailing_silence
        
        # Check if meets minimum requirements
        meets_leading = leading_silence >= min_expected_silence_ms
        meets_trailing = trailing_silence >= min_expected_silence_ms
        result["meets_minimum"] = meets_leading and meets_trailing
        
        # Collect issues
        if not meets_leading:
            result["issues"].append("starts_with_sound")
        if not meets_trailing:
            result["issues"].append("ends_with_sound")
        
    except Exception as e:
        result["error"] = str(e)
    
    return result


def verify_audio_ends_with_silence(
    audio_file: Path,
    silence_thresh_db: int = -60,
    min_silence_len_ms: int = 20,
    min_expected_silence_ms: int = 50
) -> Dict[str, any]:
    """
    DEPRECATED: Use verify_audio_silence() instead.
    Verify that an audio file ends with trailing silence.
    """
    result = verify_audio_silence(
        audio_file,
        silence_thresh_db=silence_thresh_db,
        min_silence_len_ms=min_silence_len_ms,
        min_expected_silence_ms=min_expected_silence_ms
    )
    
    # Convert to old format for backwards compatibility
    return {
        "file": result["file"],
        "has_silence": result["ends_with_silence"],
        "silence_duration_ms": result["trailing_silence_ms"],
        "meets_minimum": result["ends_with_silence"] and result["trailing_silence_ms"] >= min_expected_silence_ms,
        "duration_ms": result["duration_ms"],
        "error": result["error"]
    }


def verify_dataset_silence(
    dataset_dir: Path,
    silence_thresh_db: int = -60,
    min_silence_len_ms: int = 20,
    min_expected_silence_ms: int = 50,
    sample_size: Optional[int] = None
) -> Dict[str, any]:
    """
    Verify that audio chunks in a dataset end with trailing silence.
    
    Args:
        dataset_dir: Path to dataset directory (must contain wavs/ subdirectory)
        silence_thresh_db: Silence threshold in dB
        min_silence_len_ms: Minimum silence length to detect
        min_expected_silence_ms: Minimum expected silence for validation
        sample_size: If provided, only check first N files (for testing)
    
    Returns:
        Dictionary with verification statistics and results
    """
    wavs_dir = dataset_dir / "wavs"
    
    if not wavs_dir.exists():
        return {
            "error": f"wavs directory not found at {wavs_dir}",
            "total_files": 0,
            "checked_files": 0,
            "passed": 0,
            "failed": 0,
            "results": []
        }
    
    audio_files = sorted(wavs_dir.glob("*.wav"))
    
    if sample_size:
        audio_files = audio_files[:sample_size]
    
    results = []
    passed = 0
    failed = 0
    
    for audio_file in audio_files:
        result = verify_audio_silence(
            audio_file,
            silence_thresh_db=silence_thresh_db,
            min_silence_len_ms=min_silence_len_ms,
            min_expected_silence_ms=min_expected_silence_ms
        )
        results.append(result)
        
        if result.get("error"):
            failed += 1
        elif result["meets_minimum"]:
            passed += 1
        else:
            failed += 1
    
    return {
        "total_files": len(audio_files),
        "checked_files": len(results),
        "passed": passed,
        "failed": failed,
        "pass_rate": (passed / len(results) * 100) if results else 0,
        "results": results
    }


def remove_failed_segments(
    dataset_dir: Path,
    verification_results: Dict[str, any],
    dry_run: bool = False
) -> Dict[str, any]:
    """
    Remove audio files and metadata entries that failed silence verification.
    
    Args:
        dataset_dir: Path to dataset directory
        verification_results: Results from verify_dataset_silence()
        dry_run: If True, only report what would be removed without actually removing
    
    Returns:
        Dictionary with removal statistics:
        {
            "removed_count": int,
            "removed_files": List[str],
            "metadata_updated": bool,
            "error": Optional[str]
        }
    """
    wavs_dir = dataset_dir / "wavs"
    metadata_file = dataset_dir / "metadata.csv"
    
    # Get list of failed files
    failed_files = [
        result["file"] 
        for result in verification_results.get("results", [])
        if not result["meets_minimum"] or result.get("error")
    ]
    
    if not failed_files:
        return {
            "removed_count": 0,
            "removed_files": [],
            "metadata_updated": False,
            "error": None
        }
    
    removed_files = []
    
    try:
        # Remove audio files
        for filename in failed_files:
            audio_path = wavs_dir / filename
            if audio_path.exists():
                if not dry_run:
                    audio_path.unlink()
                removed_files.append(filename)
        
        # Update metadata.csv
        metadata_updated = False
        if metadata_file.exists():
            # Read existing metadata
            with open(metadata_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Create set of failed filenames for fast lookup (with and without .wav, with and without path)
            failed_set = set()
            for filename in failed_files:
                # Add all possible variations of the filename
                failed_set.add(filename)  # e.g., 00001.wav
                failed_set.add(filename.replace('.wav', ''))  # e.g., 00001
                failed_set.add(f"wavs/{filename}")  # e.g., wavs/00001.wav
                failed_set.add(f"wavs/{filename.replace('.wav', '')}")  # e.g., wavs/00001
                failed_set.add(f"wavs_processed/{filename}")  # e.g., wavs_processed/00001.wav
                failed_set.add(f"wavs_processed/{filename.replace('.wav', '')}")  # e.g., wavs_processed/00001
            
            # Filter out failed segments
            new_lines = []
            for line in lines:
                # Extract filename from metadata line (format: filename|text|text)
                metadata_filename = line.split('|')[0].strip()
                # Check if this file is in the failed set
                if metadata_filename not in failed_set:
                    new_lines.append(line)
            
            # Write updated metadata
            if not dry_run:
                with open(metadata_file, 'w', encoding='utf-8') as f:
                    f.writelines(new_lines)
            
            metadata_updated = True
        
        return {
            "removed_count": len(removed_files),
            "removed_files": removed_files,
            "metadata_updated": metadata_updated,
            "error": None
        }
    
    except Exception as e:
        return {
            "removed_count": 0,
            "removed_files": [],
            "metadata_updated": False,
            "error": str(e)
        }


