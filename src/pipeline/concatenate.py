"""
Audio concatenation functionality for pre-downloaded audio files.
Concatenates multiple small audio files into larger chunks suitable for the pipeline.
"""

import os
import sys
import glob
from pathlib import Path
from typing import List, Tuple
from pydub import AudioSegment
from pydub.silence import detect_silence
from tqdm import tqdm


def get_audio_files(input_dir: str, file_pattern: str = "*.mp3", sort_order: str = "filename") -> List[Path]:
    """
    Get list of audio files from directory, sorted by specified order.
    
    Args:
        input_dir: Directory containing audio files
        file_pattern: Glob pattern for matching files (e.g., "*.mp3", "*.wav")
        sort_order: How to sort files - "filename", "duration", "size", or "date"
    
    Returns:
        List of Path objects for audio files
    """
    input_path = Path(input_dir)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    
    # Get all matching files
    files = list(input_path.glob(file_pattern))
    
    if not files:
        raise ValueError(f"No files matching pattern '{file_pattern}' found in {input_dir}")
    
    print(f"Found {len(files)} files matching pattern '{file_pattern}'")
    
    # Sort files based on specified order
    if sort_order == "filename":
        files.sort()
    elif sort_order == "size":
        files.sort(key=lambda p: p.stat().st_size)
    elif sort_order == "date":
        files.sort(key=lambda p: p.stat().st_mtime)
    elif sort_order == "duration":
        # Sort by audio duration (slower, requires loading each file)
        print("Sorting by duration (this may take a moment)...")
        
        def get_duration(file_path):
            try:
                audio = AudioSegment.from_file(str(file_path))
                return len(audio)
            except Exception as e:
                print(f"⚠️  Could not get duration for {file_path.name}: {e}")
                return 0
        
        files.sort(key=get_duration)
    else:
        print(f"⚠️  Unknown sort_order '{sort_order}', using filename sort")
        files.sort()
    
    return files


def load_audio_file(file_path: Path) -> Tuple[AudioSegment, bool]:
    """
    Load an audio file and return AudioSegment object.
    
    Args:
        file_path: Path to audio file
    
    Returns:
        Tuple of (AudioSegment object, success flag)
    """
    try:
        audio = AudioSegment.from_file(str(file_path))
        return audio, True
    except Exception as e:
        print(f"❌ Failed to load {file_path.name}: {e}")
        return None, False


def concatenate_audio_chunks(
    input_dir: str,
    output_dir: str,
    file_pattern: str = "*.mp3",
    target_duration_minutes: int = 60,
    silence_duration_ms: int = 500,
    sort_order: str = "filename",
    max_files_per_chunk: int = None,
    chunk_prefix: str = "concatenated_chunk"
) -> List[str]:
    """
    Concatenate multiple audio files into larger chunks.
    
    Args:
        input_dir: Directory containing source audio files
        output_dir: Directory to save concatenated chunks
        file_pattern: Glob pattern for matching files (e.g., "*.mp3", "*.wav")
        target_duration_minutes: Target duration for each concatenated chunk (in minutes)
        silence_duration_ms: Duration of silence to insert between files (in milliseconds)
        sort_order: How to sort files - "filename", "duration", "size", or "date"
        max_files_per_chunk: Maximum number of files per chunk (overrides duration if set)
        chunk_prefix: Prefix for output chunk filenames
    
    Returns:
        List of paths to created concatenated audio files
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all audio files
    print(f"Scanning input directory: {input_dir}")
    audio_files = get_audio_files(input_dir, file_pattern, sort_order)
    
    if not audio_files:
        print("❌ No audio files found!")
        return []
    
    print(f"Processing {len(audio_files)} files")
    print(f"Target chunk duration: {target_duration_minutes} minutes")
    print(f"Silence between files: {silence_duration_ms}ms")
    
    # Convert target duration to milliseconds
    target_duration_ms = target_duration_minutes * 60 * 1000
    
    # Create silence segment
    silence = AudioSegment.silent(duration=silence_duration_ms)
    
    # Process files into chunks
    chunks = []
    current_chunk = None
    current_duration_ms = 0
    current_file_count = 0
    chunk_number = 1
    files_in_current_chunk = []
    skipped_files = 0
    
    # Create progress bar
    pbar = tqdm(audio_files, desc="Concatenating files", unit="file", ncols=100)
    
    for file_path in pbar:
        # Update progress bar description
        pbar.set_postfix({
            'chunk': chunk_number,
            'files': current_file_count,
            'duration': f"{current_duration_ms / 1000 / 60:.1f}m"
        })
        
        # Load audio file
        audio, success = load_audio_file(file_path)
        
        if not success:
            skipped_files += 1
            continue
        
        audio_duration_ms = len(audio)
        
        # Check if we should start a new chunk
        should_start_new_chunk = False
        
        if current_chunk is None:
            # First file, start new chunk
            should_start_new_chunk = False
            current_chunk = audio
            current_duration_ms = audio_duration_ms
            current_file_count = 1
            files_in_current_chunk = [file_path.name]
        else:
            # Check if adding this file would exceed limits
            would_be_duration = current_duration_ms + silence_duration_ms + audio_duration_ms
            would_be_file_count = current_file_count + 1
            
            # Decide based on limits
            if max_files_per_chunk and current_file_count >= max_files_per_chunk:
                should_start_new_chunk = True
            elif not max_files_per_chunk and would_be_duration > target_duration_ms:
                should_start_new_chunk = True
            
            if should_start_new_chunk:
                # Save current chunk
                chunk_filename = f"{chunk_prefix}_{chunk_number:03d}.wav"
                chunk_path = output_path / chunk_filename
                
                # Pause progress bar for chunk save message
                pbar.write(f"\n📦 Chunk {chunk_number}: {current_file_count} files, {current_duration_ms / 1000 / 60:.2f} min → {chunk_filename}")
                
                # Export chunk
                current_chunk.export(str(chunk_path), format="wav")
                chunks.append(str(chunk_path))
                
                # Start new chunk with current file
                chunk_number += 1
                current_chunk = audio
                current_duration_ms = audio_duration_ms
                current_file_count = 1
                files_in_current_chunk = [file_path.name]
            else:
                # Add to current chunk
                current_chunk = current_chunk + silence + audio
                current_duration_ms = would_be_duration
                current_file_count += 1
                files_in_current_chunk.append(file_path.name)
    
    # Close progress bar
    pbar.close()
    
    # Save final chunk if it exists
    if current_chunk is not None and current_file_count > 0:
        chunk_filename = f"{chunk_prefix}_{chunk_number:03d}.wav"
        chunk_path = output_path / chunk_filename
        
        print(f"\n📦 Final chunk {chunk_number}: {current_file_count} files, {current_duration_ms / 1000 / 60:.2f} min → {chunk_filename}")
        
        current_chunk.export(str(chunk_path), format="wav")
        chunks.append(str(chunk_path))
    
    # Summary
    print(f"\n{'='*70}")
    print(f"✅ Concatenation complete!")
    print(f"   Processed: {len(audio_files)} files")
    print(f"   Skipped: {skipped_files} files")
    print(f"   Created: {len(chunks)} chunk(s)")
    print(f"   Output directory: {output_dir}")
    print(f"{'='*70}\n")
    
    return chunks


def cleanup_concatenated_files(output_dir: str, chunk_prefix: str = "concatenated_chunk"):
    """
    Remove concatenated chunk files (cleanup after pipeline completes).
    
    Args:
        output_dir: Directory containing concatenated chunks
        chunk_prefix: Prefix used for chunk filenames
    """
    output_path = Path(output_dir)
    
    if not output_path.exists():
        print(f"⚠️  Output directory does not exist: {output_dir}")
        return
    
    # Find all chunk files
    chunk_files = list(output_path.glob(f"{chunk_prefix}_*.wav"))
    
    if not chunk_files:
        print("No concatenated chunks found to clean up")
        return
    
    print(f"Cleaning up {len(chunk_files)} concatenated chunk file(s)...")
    
    for chunk_file in chunk_files:
        try:
            chunk_file.unlink()
            print(f"  Removed: {chunk_file.name}")
        except Exception as e:
            print(f"  ❌ Failed to remove {chunk_file.name}: {e}")
    
    print("✅ Cleanup complete")


def validate_concatenation_config(config: dict) -> bool:
    """
    Validate concatenation configuration parameters.
    
    Args:
        config: Concatenation configuration dictionary
    
    Returns:
        True if config is valid, False otherwise
    """
    required_fields = ["input_dir", "temp_output_dir"]
    
    for field in required_fields:
        if field not in config:
            print(f"❌ Missing required field in concatenation config: {field}")
            return False
    
    # Validate input directory exists
    input_dir = Path(config["input_dir"])
    if not input_dir.exists():
        print(f"❌ Input directory does not exist: {config['input_dir']}")
        return False
    
    # Validate numeric parameters
    if config.get("target_chunk_duration_minutes", 0) <= 0:
        print("❌ target_chunk_duration_minutes must be positive")
        return False
    
    if config.get("silence_between_files_ms", 0) < 0:
        print("❌ silence_between_files_ms cannot be negative")
        return False
    
    return True


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Concatenate audio files into larger chunks")
    parser.add_argument("--input-dir", required=True, help="Input directory with audio files")
    parser.add_argument("--output-dir", required=True, help="Output directory for chunks")
    parser.add_argument("--pattern", default="*.mp3", help="File pattern (default: *.mp3)")
    parser.add_argument("--duration", type=int, default=60, help="Target duration per chunk in minutes (default: 60)")
    parser.add_argument("--silence", type=int, default=500, help="Silence between files in ms (default: 500)")
    parser.add_argument("--sort", default="filename", choices=["filename", "size", "date", "duration"], help="Sort order")
    parser.add_argument("--max-files", type=int, help="Max files per chunk (overrides duration)")
    
    args = parser.parse_args()
    
    chunks = concatenate_audio_chunks(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        file_pattern=args.pattern,
        target_duration_minutes=args.duration,
        silence_duration_ms=args.silence,
        sort_order=args.sort,
        max_files_per_chunk=args.max_files
    )
    
    print(f"\nCreated {len(chunks)} chunk(s):")
    for chunk in chunks:
        print(f"  • {chunk}")
