#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare dataset from YouTube video
Downloads audio, transcribes with Whisper, and creates word-boundary aligned chunks
"""

import sys
import argparse
import json
import io
from pathlib import Path

# Visualization utility (lazy-loads heavy deps)
from src.utils.visualization import generate_waveform_images

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import download_youtube_audio, prepare_dataset, verify_alignment


def main():
    parser = argparse.ArgumentParser(description="Prepare TTS dataset from YouTube video")
    
    parser.add_argument(
        "--youtube-url",
        type=str,
        default=None,
        help="YouTube video URL (required unless --audio-file is provided)"
    )
    parser.add_argument(
        "--audio-file",
        type=str,
        default=None,
        help="Path to existing audio file (skips download if provided)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/datasets/my_dataset",
        help="Output directory for dataset (default: data/datasets/my_dataset)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dataset.json",
        help="Path to config file (default: configs/dataset.json)"
    )
    parser.add_argument(
        "--demo-mode",
        action="store_true",
        help="Process only first N minutes (for testing)"
    )
    parser.add_argument(
        "--demo-length",
        type=int,
        default=10,
        help="Minutes to process in demo mode (default: 10)"
    )
    
    args = parser.parse_args()
    
    # Load config if exists
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        # Use defaults
        config = {
            "whisper_model_size": "base",
            "demo_length_minutes": 20,
            "sample_rate": 48000,
            "min_phrase_length_ms": 1500,
            "max_phrase_length_ms": 12000,
            "min_pause_for_split_sec": 0.3,
            "padding_ms": 50
        }
    
    print("\n" + "="*70)
    print("  🚀 TTS DATASET PREPARATION")
    print("  Word-Boundary Cuts Only | Zero Overlap | Exact Alignment")
    print("="*70)
    
    # Validate inputs
    if not args.audio_file and not args.youtube_url:
        print("\n❌ ERROR: Must provide either --youtube-url or --audio-file")
        sys.exit(1)
    
    if args.audio_file and args.youtube_url:
        print("\n⚠️  WARNING: Both --youtube-url and --audio-file provided. Using --audio-file and skipping download.")
    
    # Validate YouTube URL if provided
    if args.youtube_url and "YOUR_VIDEO_ID" in args.youtube_url:
        print("\n⚠️  WARNING: Using example YouTube URL!")
        print("   Please provide a valid YouTube URL with --youtube-url")
        sys.exit(1)
    
    if args.youtube_url:
        print(f"\n📺 YouTube URL: {args.youtube_url}")
    if args.audio_file:
        print(f"\n📁 Using existing audio file: {args.audio_file}")
    print(f"📁 Dataset: {args.output_dir}/")
    if args.demo_mode or config.get("demo_mode", False):
        # Use command-line arg if provided, otherwise use config, otherwise default to 10
        demo_len = args.demo_length if args.demo_mode else config.get("demo_length_minutes", 10)
        print(f"🎬 DEMO MODE: Processing first {demo_len} minutes only")
    
    # Get transcription engine from config
    trans_engine = config.get("transcription_engine", "whisperx") if config_path.exists() else "whisperx"
    
    print(f"\n🎯 Method:")
    print(f"   • Using {trans_engine.upper()} word timestamps")
    print(f"   • Cutting ONLY at word boundaries")
    print(f"   • Zero overlap between chunks")
    print(f"   • Transcriptions built from exact words in each chunk")
    
    try:
        # Step 1: Download (or use existing file)
        if args.audio_file:
            audio_file = str(Path(args.audio_file).resolve())
            if not Path(audio_file).exists():
                print(f"\n❌ ERROR: Audio file not found: {audio_file}")
                sys.exit(1)
            print(f"✓ Using existing audio file: {audio_file}")
        else:
            audio_file = download_youtube_audio(args.youtube_url)
        
        # Step 2: Prepare dataset
        # Determine demo length: command arg > config > default
        demo_mode_enabled = args.demo_mode or config.get("demo_mode", False)
        if args.demo_mode:
            demo_length = args.demo_length
        else:
            demo_length = config.get("demo_length_minutes", 10)
        
        # Get WhisperX config
        whisperx_config = config.get("whisperx", {})
        punct_thresholds = config.get("punctuation_split_thresholds", {})
        
        chunk_files, metadata_file = prepare_dataset(
            audio_file,
            args.output_dir,
            period_min_length_ms=punct_thresholds["period_min_length_ms"],
            semicolon_min_length_ms=punct_thresholds["semicolon_min_length_ms"],
            comma_max_length_ms=punct_thresholds["comma_max_length_ms"],
            target_phrase_length_ms=config["target_phrase_length_ms"],
            target_tolerance_ms=config["target_tolerance_ms"],
            whisper_model_size=config.get("whisper_model_size", "base"),
            demo_mode=demo_mode_enabled,
            demo_length_minutes=demo_length,
            min_phrase_length_ms=config.get("min_phrase_length_ms", 1500),
            max_phrase_length_ms=config.get("max_phrase_length_ms", 12000),
            min_pause_for_split_sec=config.get("min_pause_for_split_sec", 0.3),
            start_padding_ms=config.get("start_padding_ms", 50),
            end_padding_ms=config.get("end_padding_ms", 50),
            silence_thresh_db=config.get("silence_thresh_db", -40),
            min_silence_len_ms=config.get("min_silence_len_ms", 50),
            transcription_engine=config.get("transcription_engine", "whisperx"),
            whisperx_language=whisperx_config.get("language", "en"),
            whisperx_alignment_mode=whisperx_config.get("alignment_mode", "word"),
            whisperx_compute_type=whisperx_config.get("compute_type", "auto")
        )
        
        # Step 3: Verify alignment
        verify_alignment(args.output_dir)

        # Optional: generate waveform images for random samples (delegated)
        gen_cfg = config.get("generate_waveforms", {}) if config_path.exists() else {}
        try:
            if gen_cfg.get("enabled", False):
                # Collect candidate files (use returned chunk_files first)
                files = list(chunk_files) if chunk_files else []
                if not files:
                    wavs_dir = Path(args.output_dir) / "wavs"
                    files = [str(p) for p in wavs_dir.glob("*.wav")]

                if not files:
                    print("⚠️  Waveform generation requested but no chunk files found.")
                else:
                    sample_count = int(gen_cfg.get("sample_count", 10))
                    out_dir = Path(args.output_dir) / gen_cfg.get("output_dir", "waveforms")
                    dpi = int(gen_cfg.get("dpi", 100))
                    sr = int(config.get("sample_rate", 22050))

                    print(f"🔊 Generating up to {sample_count} waveform images -> {out_dir}")
                    try:
                        saved = generate_waveform_images(files, out_dir, sample_count=sample_count, sr=sr, dpi=dpi)
                        print(f"✓ Saved {len(saved)} waveform images")
                    except Exception as e:
                        print(f"⚠️ Waveform generation failed: {e}")
        except Exception:
            # Don't fail the whole pipeline for waveform generation issues
            import traceback
            traceback.print_exc()
        
        print("\n" + "="*70)
        print("✅ DATASET PREPARATION COMPLETE!")
        print("="*70)
        print(f"\n📊 Summary:")
        print(f"   Audio chunks: {len(chunk_files)}")
        print(f"   Dataset: {args.output_dir}/")
        print(f"   Metadata: {metadata_file}")
        
        print(f"\n🎤 NEXT STEPS:")
        print(f"   1. Review dataset: {args.output_dir}/")
        print(f"   2. Train model: python scripts/train.py --dataset {args.output_dir}")
        print(f"   3. Or use instant cloning: python scripts/clone_voice.py")
        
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

