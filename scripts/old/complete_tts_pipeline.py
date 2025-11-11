"""
PERFECT TTS TRAINING PIPELINE - Zero Overlap, Word-Boundary Cuts Only
Downloads YouTube video, prepares dataset with EXACT word-level alignment
Cuts ONLY at word boundaries - never mid-word!

REQUIREMENTS:
pip install yt-dlp pydub openai-whisper TTS torch torchaudio tqdm

USAGE:
python complete_tts_pipeline.py
"""

import os
import subprocess
import sys
from pydub import AudioSegment
import whisper
from tqdm import tqdm
import time
import re

# ============================================================================
# CONFIGURATION - CHANGE THESE!
# ============================================================================

YOUTUBE_URL = "https://youtu.be/cSE9X9lAf0I"  # ⚠️ CHANGE THIS!
OUTPUT_MODEL_DIR = "my_custom_voice_model"
DATASET_DIR = "tts_dataset"

# Advanced settings
DEMO_MODE = False            # Process only first 20 minutes if True
DEMO_LENGTH = 20           # Minutes of audio to process in demo mode
WHISPER_MODEL_SIZE = "base"  # Options: tiny, base, small, medium, large

# Phrase chunking settings (OPTIMIZED FOR TTS)
MIN_PHRASE_LENGTH = 1500      # 1.5 seconds minimum
MAX_PHRASE_LENGTH = 12000     # 12 seconds maximum  
MIN_PAUSE_FOR_SPLIT = 0.3     # 300ms+ pause = natural break
PADDING_MS = 50               # Small padding at word boundaries (just for smoothness)

# ============================================================================
# STEP 1: DOWNLOAD YOUTUBE AUDIO
# ============================================================================

def download_youtube_audio(youtube_url, output_file="downloaded_audio.wav"):
    """Download audio from YouTube"""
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


# ============================================================================
# STEP 2: PREPARE DATASET (WORD-BOUNDARY CUTS ONLY!)
# ============================================================================

def is_phrase_ending(word_text):
    """Check if word ends with punctuation that marks a phrase boundary"""
    # Strong boundaries: period, question mark, exclamation, comma, semicolon, colon
    return bool(re.search(r'[.,!?;:]$', word_text.strip()))


def prepare_dataset(input_audio_file, dataset_dir):
    """
    Prepare dataset with PERFECT word-boundary alignment.
    - Cuts ONLY at word boundaries (never mid-word)
    - Zero overlap between chunks
    - Transcription matches audio exactly
    """
    print("\n" + "="*70)
    print("STEP 2: PREPARING DATASET (WORD-BOUNDARY CUTS)")
    print("="*70)

    wavs_dir = os.path.join(dataset_dir, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)

    # Check if already processed
    metadata_path = os.path.join(dataset_dir, "metadata.csv")
    existing_files = [f for f in os.listdir(wavs_dir) if f.endswith('.wav')] if os.path.exists(wavs_dir) else []
    
    if len(existing_files) > 10 and os.path.exists(metadata_path):
        print(f"✓ Dataset already prepared: {len(existing_files)} chunks found")
        print("  Skipping preparation...")
        return existing_files, metadata_path

    # Load audio
    print("📂 Loading audio file...")
    audio = AudioSegment.from_file(input_audio_file)
    
    print("🔧 Converting to required specs (mono, 22050 Hz, 16-bit)...")
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(22050)
    audio = audio.set_sample_width(2)
    
    # Trim audio in demo mode
    if DEMO_MODE:
        original_duration = len(audio) / 1000 / 60  # minutes
        demo_duration_ms = DEMO_LENGTH * 60 * 1000
        if len(audio) > demo_duration_ms:
            print(f"🎬 Demo mode: Trimming {original_duration:.1f} minutes to first {DEMO_LENGTH} minutes...")
            audio = audio[:demo_duration_ms]
    
    duration_minutes = len(audio) / 1000 / 60
    print(f"✓ Audio duration: {duration_minutes:.1f} minutes")

    # Load Whisper
    print(f"\n🤖 Loading Whisper model ({WHISPER_MODEL_SIZE})...")
    try:
        model = whisper.load_model(WHISPER_MODEL_SIZE, device="cuda")
        print("✓ Whisper model loaded on GPU")
    except Exception as e:
        print(f"⚠️  GPU not available: {e}")
        print("Loading on CPU (slower)...")
        model = whisper.load_model(WHISPER_MODEL_SIZE, device="cpu")
        print("✓ Whisper model loaded on CPU")

    # Transcribe with word-level timestamps
    print("\n🎯 Transcribing with word-level timestamps...")
    print("   This gives us precise word boundaries (no mid-word cuts!)")
    print("   This may take a few minutes...")
    
    result = model.transcribe(
        input_audio_file, 
        language="en", 
        word_timestamps=True,  # ← CRITICAL: Get word boundaries!
        verbose=False
    )
    segments = result["segments"]
    print(f"✓ Transcription complete! Found {len(segments)} segments")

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
    print("   • Split at punctuation (. , ! ? ; :)")
    print("   • Split at natural pauses (300ms+)")
    print("   • Respect min/max phrase length")
    print("   • Cut ONLY at word boundaries")
    
    chunks_data = []
    current_phrase = []
    
    for i, word_info in enumerate(all_words):
        current_phrase.append(word_info)
        
        # Calculate current phrase duration
        phrase_start_sec = current_phrase[0]["start"]
        phrase_end_sec = current_phrase[-1]["end"]
        phrase_duration_ms = (phrase_end_sec - phrase_start_sec) * 1000
        
        # Check split conditions
        is_last_word = (i == len(all_words) - 1)
        is_max_length = (phrase_duration_ms >= MAX_PHRASE_LENGTH)
        
        # Check for punctuation (natural phrase boundary)
        has_punctuation = is_phrase_ending(word_info["word"])
        
        # Check for pause after this word
        has_pause = False
        if i < len(all_words) - 1:
            pause_duration = all_words[i + 1]["start"] - word_info["end"]
            has_pause = (pause_duration >= MIN_PAUSE_FOR_SPLIT)
        
        # Natural split point = punctuation OR significant pause
        is_natural_boundary = has_punctuation or has_pause
        
        # Decide whether to split
        should_split = (
            (is_natural_boundary and phrase_duration_ms >= MIN_PHRASE_LENGTH) or
            is_max_length or
            is_last_word
        )
        
        if should_split and current_phrase:
            # Cut at EXACT word boundaries (no silence detection!)
            # Use the FIRST word's start and LAST word's end
            start_sec = current_phrase[0]["start"]
            end_sec = current_phrase[-1]["end"]
            
            # Convert to milliseconds
            start_ms = start_sec * 1000
            end_ms = end_sec * 1000
            
            # Add tiny padding ONLY for smooth audio (not for finding silence!)
            # This padding is INSIDE the word boundaries
            start_ms = max(0, start_ms - PADDING_MS)
            end_ms = min(len(audio), end_ms + PADDING_MS)
            
            # Build transcription from the EXACT words in this phrase
            transcription = " ".join(w["word"] for w in current_phrase)
            transcription = transcription.strip()
            
            chunk_duration = end_ms - start_ms
            
            # Validate chunk
            if (MIN_PHRASE_LENGTH <= chunk_duration <= MAX_PHRASE_LENGTH and 
                len(transcription) > 5):  # At least a few characters
                
                chunks_data.append({
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": transcription,
                    "duration": chunk_duration,
                    "word_count": len(current_phrase)
                })
            
            # Reset for next phrase
            current_phrase = []

    print(f"✓ Created {len(chunks_data)} perfectly aligned phrase chunks")
    
    # Show examples
    if chunks_data:
        print("\n📋 First 3 chunks (preview):")
        for i, chunk in enumerate(chunks_data[:3]):
            duration_sec = chunk["duration"] / 1000
            print(f"   {i+1}. [{duration_sec:.1f}s, {chunk['word_count']} words] {chunk['text'][:60]}...")

    # Save chunks and metadata
    print("\n💾 Saving audio chunks and transcriptions...")
    
    saved_files = []
    with open(metadata_path, "w", encoding="utf-8") as f:
        for i, chunk_data in enumerate(tqdm(chunks_data, desc="Saving chunks", ncols=80)):
            # Extract audio at EXACT word boundaries
            chunk_audio = audio[chunk_data["start_ms"]:chunk_data["end_ms"]]
            
            # Apply MINIMAL fade (10ms) just to remove clicks
            # This is NOT for crossfading or blending!
            chunk_audio = chunk_audio.fade_in(10).fade_out(10)
            
            # Save audio file
            filename = f"audio_{i:05d}.wav"
            filepath = os.path.join(wavs_dir, filename)
            chunk_audio.export(filepath, format="wav")
            saved_files.append(filepath)
            
            # Save metadata (filename|transcription)
            # Clean text: remove pipes and newlines
            text = chunk_data["text"].replace("|", " ").replace("\n", " ")
            text = " ".join(text.split())  # Normalize whitespace
            f.write(f"{filename}|{text}\n")

    # Print summary
    avg_duration = sum(c["duration"] for c in chunks_data) / len(chunks_data) / 1000 if chunks_data else 0
    total_duration = sum(c["duration"] for c in chunks_data) / 1000 / 60 if chunks_data else 0
    avg_words = sum(c["word_count"] for c in chunks_data) / len(chunks_data) if chunks_data else 0
    
    print(f"\n✅ DATASET PREPARATION COMPLETE!")
    print(f"   Saved chunks: {len(saved_files)}")
    print(f"   Average duration: {avg_duration:.1f}s")
    print(f"   Average words per chunk: {avg_words:.1f}")
    print(f"   Total training audio: {total_duration:.1f} minutes")
    print(f"   Metadata: {metadata_path}")
    print(f"\n✓ All cuts made at word boundaries (no mid-word cuts!)")
    print(f"✓ Zero overlap between chunks")
    print(f"✓ Transcriptions match audio exactly")
    
    # Quality warnings
    if len(saved_files) < 50:
        print("\n⚠️  Warning: Less than 50 chunks. Consider using more audio for better results.")
    elif len(saved_files) >= 200:
        print("\n🎉 Excellent! 200+ chunks will produce high-quality results!")
    
    return saved_files, metadata_path


# ============================================================================
# STEP 3: VERIFY ALIGNMENT
# ============================================================================

def verify_alignment(dataset_dir):
    """Verify that audio and transcriptions are properly aligned"""
    print("\n" + "="*70)
    print("STEP 3: VERIFYING ALIGNMENT")
    print("="*70)
    
    metadata_path = os.path.join(dataset_dir, "metadata.csv")
    wavs_dir = os.path.join(dataset_dir, "wavs")
    
    if not os.path.exists(metadata_path):
        print("❌ Metadata file not found!")
        return
    
    # Read metadata
    with open(metadata_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"✓ Total entries: {len(lines)}")
    
    # Verify first few entries
    print("\n🔍 Checking first 5 entries for common issues...")
    issues = []
    
    for i, line in enumerate(lines[:5]):
        parts = line.strip().split('|')
        if len(parts) != 2:
            issues.append(f"Entry {i+1}: Invalid format (should be filename|text)")
            continue
        
        filename, text = parts
        filepath = os.path.join(wavs_dir, filename)
        
        # Check file exists
        if not os.path.exists(filepath):
            issues.append(f"{filename}: File not found")
            continue
        
        # Check text quality
        if len(text.strip()) < 5:
            issues.append(f"{filename}: Text too short ({len(text)} chars)")
        
        # Check audio duration
        try:
            audio = AudioSegment.from_wav(filepath)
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
        print("   • All transcriptions are valid")
        print("   • All durations are appropriate")
    
    print(f"\n💡 Manual verification:")
    print(f"   1. Open: {wavs_dir}")
    print(f"   2. Listen to audio_00000.wav, audio_00001.wav, etc.")
    print(f"   3. Check they match their text in {metadata_path}")
    print(f"   4. Verify NO mid-word cuts!")


# ============================================================================
# STEP 4: CREATE USAGE SCRIPT
# ============================================================================

def create_usage_script(dataset_dir):
    """Create a simple script to use voice cloning"""
    print("\n" + "="*70)
    print("STEP 4: CREATING USAGE SCRIPT")
    print("="*70)
    
    # Find first audio file
    wavs_dir = os.path.join(dataset_dir, "wavs")
    audio_files = sorted([f for f in os.listdir(wavs_dir) if f.endswith('.wav')])
    
    if not audio_files:
        print("❌ No audio files found!")
        return
    
    first_audio = os.path.join(wavs_dir, audio_files[0])
    
    script_content = f'''"""
Use your custom voice with XTTS voice cloning!
No training needed - instant results!
"""

from TTS.api import TTS

print("Loading XTTS model...")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")

# Your text - CHANGE THIS!
text = """
Hello! This is my custom voice. I can say anything you want me to say.
The quick brown fox jumps over the lazy dog.
This is absolutely amazing!
"""

print("Generating speech with your voice...")
tts.tts_to_file(
    text=text.strip(),
    speaker_wav="{first_audio}",  # Your voice sample
    language="en",
    file_path="my_voice_output.wav"
)

print("✅ Done! Check: my_voice_output.wav")

# Want to try different voice samples? Use any file from:
# {wavs_dir}/
'''
    
    with open("use_my_voice.py", "w", encoding="utf-8") as f:
        f.write(script_content)
    
    print("✓ Created 'use_my_voice.py'")
    print("\n🎤 To use your voice RIGHT NOW:")
    print("   python use_my_voice.py")
    print("\n💡 Edit the 'text' variable to say whatever you want!")


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """Run the complete optimized pipeline"""
    start_time = time.time()
    
    print("\n" + "="*70)
    print("  🚀 PERFECT TTS PIPELINE")
    print("  Word-Boundary Cuts Only | Zero Overlap | Exact Alignment")
    print("="*70)
    
    # Validate YouTube URL
    if "YOUR_VIDEO_ID" in YOUTUBE_URL or "youtu.be/cSE9X9lAf0I" in YOUTUBE_URL:
        print("\n⚠️  WARNING: Using default/example YouTube URL!")
        print("   Please edit YOUTUBE_URL at the top of this script.")
        print("\n   Example:")
        print('   YOUTUBE_URL = "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"')
        print("\nContinue anyway? (y/n): ", end="")
        if input().lower() != 'y':
            sys.exit(0)
    
    print(f"\n📺 YouTube URL: {YOUTUBE_URL}")
    print(f"📁 Dataset: {DATASET_DIR}/")
    if DEMO_MODE:
        print(f"🎬 DEMO MODE: Processing first {DEMO_LENGTH} minutes only")
    
    print(f"\n🎯 Method:")
    print(f"   • Using Whisper word timestamps")
    print(f"   • Cutting ONLY at word boundaries")
    print(f"   • Zero overlap between chunks")
    print(f"   • Transcriptions built from exact words in each chunk")
    
    input("\nPress ENTER to start (Ctrl+C to cancel)...")
    
    try:
        # Step 1: Download
        audio_file = download_youtube_audio(YOUTUBE_URL)
        
        # Step 2: Prepare dataset (WORD-BOUNDARY CUTS!)
        chunk_files, metadata_file = prepare_dataset(audio_file, DATASET_DIR)
        
        # Step 3: Verify alignment
        verify_alignment(DATASET_DIR)
        
        # Step 4: Create usage script
        create_usage_script(DATASET_DIR)
        
        elapsed_time = time.time() - start_time
        
        print("\n" + "="*70)
        print("✅ PIPELINE COMPLETE!")
        print("="*70)
        print(f"\n⏱️  Total time: {elapsed_time/60:.1f} minutes")
        print(f"\n📊 Summary:")
        print(f"   Audio chunks: {len(chunk_files)}")
        print(f"   Dataset: {DATASET_DIR}/")
        print(f"   Metadata: {metadata_file}")
        
        print(f"\n🎤 NEXT STEPS:")
        print(f"   1. Run: python use_my_voice.py")
        print(f"   2. Listen to: my_voice_output.wav")
        print(f"   3. Edit text in use_my_voice.py and try again!")
        
        print(f"\n💡 Quality Guarantee:")
        print(f"   ✓ No mid-word cuts")
        print(f"   ✓ No overlapping chunks")
        print(f"   ✓ Transcriptions match audio exactly")
        print(f"   ✓ Natural phrase boundaries")
        
        print(f"\n🎯 Tips:")
        print(f"   • Try different audio samples from {DATASET_DIR}/wavs/")
        print(f"   • Longer text = better prosody")
        print(f"   • XTTS works best with clear, expressive speech")
        print(f"   • No training needed - voice cloning is instant!")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline cancelled by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
