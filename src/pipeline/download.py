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
        print(f"\n[{idx}/{len(youtube_urls)}] Downloading from: {url}")
        
        try:
            # Use yt-dlp to download with original title as filename
            # Output template: video_title.wav
            output_template = str(output_path / "%(title)s.%(ext)s")
            
            cmd = [
                "yt-dlp",
                "-x",  # Extract audio
                "--audio-format", "wav",
                "--audio-quality", "0",  # Best quality
                "--progress",
                "-o", output_template,
                "--print", "after_move:filepath",  # Print the final filepath
                url
            ]
            
            result = subprocess.run(
                cmd, 
                check=True,
                capture_output=True,
                text=True
            )
            
            # Extract the actual filename from yt-dlp output
            output_lines = result.stdout.strip().split('\n')
            actual_file = None
            for line in reversed(output_lines):
                if line.strip() and (output_dir in line or line.endswith('.wav')):
                    actual_file = line.strip()
                    break
            
            if actual_file and os.path.exists(actual_file):
                file_size = os.path.getsize(actual_file) / (1024 * 1024)
                print(f"✓ Downloaded: {os.path.basename(actual_file)} ({file_size:.1f} MB)")
                downloaded_files.append(actual_file)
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


