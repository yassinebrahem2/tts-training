"""YouTube audio download functionality"""

import os
import subprocess
import sys
from pathlib import Path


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

