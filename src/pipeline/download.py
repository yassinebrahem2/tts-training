"""YouTube audio download functionality"""

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


def download_youtube_audio(youtube_url: str, output_file: str = None) -> str:
    """
    Download audio from YouTube video.
    
    Args:
        youtube_url: URL of the YouTube video
        output_file: Path where to save the audio file. If None, saves to data/raw/
    
    Returns:
        Path to downloaded audio file
    """
    if output_file is None:
        output_dir = Path("data/raw")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = str(output_dir / "downloaded_audio.wav")
    else:
        output_file = str(output_file)
    
    print("\n" + "="*70)
    print("STEP 1: DOWNLOADING YOUTUBE AUDIO")
    print("="*70)
    
    if os.path.exists(output_file):
        file_size = os.path.getsize(output_file) / (1024 * 1024)  # MB
        print(f"✓ Audio file already exists: {output_file} ({file_size:.1f} MB)")
        print("  Skipping download...")
        return output_file
    
    print(f"📥 Downloading from: {youtube_url}")
    
    try:
        cmd = [
            "yt-dlp",
            "-x",  # Extract audio
            "--audio-format", "wav",
            "--audio-quality", "0",  # Best quality
            "--progress",
            "-o", output_file,
            youtube_url
        ]
        
        subprocess.run(cmd, check=True)
        file_size = os.path.getsize(output_file) / (1024 * 1024)
        print(f"✓ Downloaded: {output_file} ({file_size:.1f} MB)")
        return output_file
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error downloading audio: {e}")
        print("Make sure yt-dlp is installed: pip install yt-dlp")
        sys.exit(1)
    except FileNotFoundError:
        print("❌ yt-dlp not found!")
        print("Install it with: pip install yt-dlp")
        sys.exit(1)


def download_multiple_youtube_audios(youtube_urls: List[str], output_dir: str = "data/raw") -> List[str]:
    """
    Download audio from multiple YouTube videos, preserving original video titles as filenames.
    
    Args:
        youtube_urls: List of YouTube video URLs
        output_dir: Directory where to save the audio files
    
    Returns:
        List of paths to downloaded audio files
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("STEP 1: DOWNLOADING MULTIPLE YOUTUBE AUDIOS")
    print("="*70)
    print(f"📥 Total videos to download: {len(youtube_urls)}")
    
    downloaded_files = []
    
    for idx, url in enumerate(youtube_urls, 1):
        print(f"\n[{idx}/{len(youtube_urls)}] Processing: {url}")
        
        try:
            # First, get the exact output filename that yt-dlp would use
            print("  Checking if already downloaded...")
            # Use video ID in filename to guarantee uniqueness: "<id> - <title>.ext"
            output_template = str(output_path / "%(id)s - %(title)s.%(ext)s")
            
            filename_cmd = [
                "yt-dlp",
                "--get-filename",
                "-o", output_template,
                "--no-warnings",
                url
            ]
            
            result = subprocess.run(
                filename_cmd,
                check=True,
                capture_output=True,
                text=True
            )
            
            # Get the exact filename yt-dlp will use (before audio extraction)
            expected_filename_str = result.stdout.strip()
            # Replace the extension with .wav since we're extracting audio
            expected_filename = Path(expected_filename_str).with_suffix('.wav')
            
            # Check if file already exists
            if expected_filename.exists():
                file_size = expected_filename.stat().st_size / (1024 * 1024)
                print(f"✓ Audio file already exists: {expected_filename.name} ({file_size:.1f} MB)")
                print("  Skipping download...")
                downloaded_files.append(str(expected_filename))
                continue
            
            # File doesn't exist, proceed with download
            print(f"📥 Downloading: {expected_filename.stem}")
            # Ensure yt-dlp writes files with the id prefixed so filenames are unique
            output_template = str(output_path / "%(id)s - %(title)s.%(ext)s")
            
            cmd = [
                "yt-dlp",
                "-x",  # Extract audio
                "--audio-format", "wav",
                "--audio-quality", "0",  # Best quality
                "--no-post-overwrites",  # Skip if output file already exists
                "--progress",
                "-o", output_template,
                url
            ]
            
            subprocess.run(cmd, check=True)
            
            # Verify the file was created
            if expected_filename.exists():
                file_size = expected_filename.stat().st_size / (1024 * 1024)
                print(f"✓ Downloaded: {expected_filename.name} ({file_size:.1f} MB)")
                downloaded_files.append(str(expected_filename))
            else:
                # Fallback: find the most recently created .wav file in output_dir
                wav_files = list(output_path.glob("*.wav"))
                if wav_files:
                    latest_file = max(wav_files, key=lambda p: p.stat().st_mtime)
                    file_size = latest_file.stat().st_size / (1024 * 1024)
                    print(f"✓ Downloaded: {latest_file.name} ({file_size:.1f} MB)")
                    downloaded_files.append(str(latest_file))
                else:
                    print(f"⚠️  Warning: Could not locate downloaded file for {url}")
                    
        except subprocess.CalledProcessError as e:
            print(f"❌ Error downloading audio from {url}: {e}")
            print("Continuing with remaining videos...")
            continue
        except FileNotFoundError:
            print("❌ yt-dlp not found!")
            print("Install it with: pip install yt-dlp")
            sys.exit(1)
    
    print(f"\n✓ Successfully downloaded {len(downloaded_files)}/{len(youtube_urls)} videos")
    return downloaded_files



