#!/usr/bin/env python3
"""
Main TTS Training Pipeline
Orchestrates the complete workflow: download → prepare → train
"""

import sys
import json
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.download import download_youtube_audio, download_multiple_youtube_audios
from src.pipeline.concatenate import concatenate_audio_chunks, cleanup_concatenated_files, validate_concatenation_config
from src.pipeline.dataset import prepare_dataset
from src.training.finetuner import CoquiFineTuner
from src.utils.audio_verification import verify_dataset_silence, remove_failed_segments
from src.utils.metadata import normalize_metadata


def load_config(config_name: str) -> dict:
    """Load configuration file"""
    config_path = Path("configs") / config_name
    if not config_path.exists():
        print(f"❌ Config file not found: {config_path}")
        sys.exit(1)
    
    with open(config_path, 'r') as f:
        return json.load(f)


def ask_yes_no(question: str, default: bool = False) -> bool:
    """Ask user a yes/no question"""
    default_str = "Y/n" if default else "y/N"
    while True:
        response = input(f"{question} ({default_str}): ").strip().lower()
        if response == '':
            return default
        if response in ['y', 'yes']:
            return True
        if response in ['n', 'no']:
            return False
        print("Please answer 'y' or 'n'")


def ask_audio_source() -> str:
    """Ask user to select audio source type"""
    print("\n" + "="*70)
    print("SELECT AUDIO SOURCE")
    print("="*70)
    print("1) YouTube videos")
    print("2) Pre-downloaded audio files")
    print()
    
    while True:
        response = input("Select audio source (1 or 2): ").strip()
        if response == '1':
            return 'youtube'
        elif response == '2':
            return 'files'
        else:
            print("Please enter 1 or 2")


def find_latest_checkpoint(output_dir: Path) -> Path:
    """
    Find the latest valid checkpoint in output directory.
    Prefers second-to-last checkpoint (assumes last one might be corrupted from interruption).
    """
    # Search for any subdirectory containing checkpoints (not just finetune_custom-*)
    training_dirs = []
    if output_dir.exists():
        for subdir in output_dir.iterdir():
            if subdir.is_dir() and list(subdir.glob("checkpoint_*.pth")):
                training_dirs.append(subdir)
    
    if not training_dirs:
        return None
    
    latest_dir = max(training_dirs, key=lambda p: p.stat().st_mtime)
    
    # Filter for valid checkpoint files only (checkpoint_NNNN.pth)
    all_checkpoint_files = list(latest_dir.glob("checkpoint_*.pth"))
    valid_checkpoints = []
    
    for ckpt in all_checkpoint_files:
        try:
            # Validate format: checkpoint_NNNN.pth (no double extensions)
            if ckpt.name.count('.') == 1:
                step = int(ckpt.stem.split('_')[1])
                valid_checkpoints.append(ckpt)
        except (ValueError, IndexError):
            print(f"⚠️  Skipping invalid checkpoint file: {ckpt.name}")
            continue
    
    if not valid_checkpoints:
        return None
    
    # Sort by step number
    checkpoints = sorted(valid_checkpoints, key=lambda p: int(p.stem.split('_')[1]))
    
    # Prefer second-to-last checkpoint (last one might be corrupted from interruption)
    # Only use the last checkpoint if it's the only one available
    if len(checkpoints) > 1:
        preferred_checkpoint = checkpoints[-2]  # Second-to-last
        print(f"💡 Using second-to-last checkpoint (last one may be corrupted from interruption)")
        return preferred_checkpoint
    else:
        # Only one checkpoint available, use it
        return checkpoints[0]


def main():
    parser = argparse.ArgumentParser(
        description="Complete TTS Training Pipeline: Download → Prepare → Train"
    )
    parser.add_argument(
        "--url",
        type=str,
        help="YouTube URL (overrides config)"
    )
    parser.add_argument(
        "--urls",
        nargs="+",
        type=str,
        help="Multiple YouTube URLs (overrides config)"
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip YouTube download step"
    )
    parser.add_argument(
        "--skip-concatenate",
        action="store_true",
        help="Skip audio concatenation step (for pre-downloaded files)"
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip dataset preparation step"
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training step (prepare only)"
    )
    
    args = parser.parse_args()
    
    # Load configurations
    print("=" * 70)
    print("🎤 TTS TRAINING PIPELINE")
    print("=" * 70)
    print("\n📋 Loading configurations...")
    
    pipeline_config = load_config("pipeline.json")
    dataset_config = load_config("dataset.json")
    training_config = load_config("training.json")
    
    print("✅ Configurations loaded")
    
    # Get YouTube URLs (CLI args override config)
    if args.urls:
        youtube_urls = args.urls
    elif args.url:
        youtube_urls = [args.url]
    else:
        youtube_urls = pipeline_config.get("youtube_urls", [])
    
    # Determine audio source
    audio_source = pipeline_config.get("audio_source", "youtube")
    
    # If not skipping download/concatenate, ask user to confirm or select source
    if not args.skip_download and not args.skip_concatenate:
        # Interactive selection if in config mode
        if audio_source not in ["youtube", "files"]:
            audio_source = ask_audio_source()
        else:
            # Confirm the configured source
            print(f"\n📋 Configured audio source: {audio_source}")
            if not ask_yes_no(f"Use {audio_source} as audio source?", default=True):
                audio_source = ask_audio_source()
    
    # Validate source-specific requirements
    if audio_source == "youtube":
        if not youtube_urls:
            print("\n❌ No YouTube URLs provided!")
            print("   Add 'youtube_urls' to configs/pipeline.json")
            print("   or provide --url or --urls arguments")
            sys.exit(1)
        
        # Check for placeholder URLs
        placeholder_urls = [
            "https://www.youtube.com/watch?v=YOUR_VIDEO_ID",
            "https://youtu.be/YOUR_VIDEO_ID"
        ]
        if any(url in placeholder_urls for url in youtube_urls):
            print("\n⚠️  WARNING: Using default/example YouTube URL!")
            print("   Please update 'youtube_urls' in configs/pipeline.json")
            print("   or provide --url/--urls arguments")
            if not ask_yes_no("\nContinue anyway?", default=False):
                print("Exiting...")
                sys.exit(0)
    elif audio_source == "files":
        # Validate concatenation config
        concat_config = dataset_config.get("audio_concatenation", {})
        if not concat_config.get("enabled", False):
            print("\n⚠️  Audio concatenation is not enabled in dataset.json")
            if ask_yes_no("Enable it now?", default=True):
                concat_config["enabled"] = True
            else:
                print("Cannot proceed without concatenation config")
                sys.exit(1)
        
        if not validate_concatenation_config(concat_config):
            print("\n❌ Invalid concatenation configuration!")
            print("   Please check configs/dataset.json -> audio_concatenation")
            sys.exit(1)
    
    raw_audio_dir = Path(pipeline_config.get("raw_audio_dir", "data/raw"))
    dataset_path = Path(pipeline_config["dataset_path"])
    output_model_dir = Path(pipeline_config["output_model_dir"])
    
    # ========================================================================
    # STEP 1: ACQUIRE AUDIO (YouTube or Concatenation)
    # ========================================================================
    
    audio_files = []
    
    if audio_source == "youtube":
        # YouTube download workflow
        if not args.skip_download:
            print("\n" + "=" * 70)
            print("STEP 1: DOWNLOAD AUDIO FROM YOUTUBE")
            print("=" * 70)
            print(f"📥 Videos to process: {len(youtube_urls)}")
            
            # Download all videos
            audio_files = download_multiple_youtube_audios(youtube_urls, str(raw_audio_dir))
            
            if not audio_files:
                print("\n❌ No audio files were downloaded!")
                sys.exit(1)
                
            print(f"\n✅ Downloaded {len(audio_files)} audio file(s)")
            for audio_file in audio_files:
                print(f"   • {audio_file}")
        else:
            print("\n⏭️  Skipping download step (--skip-download)")
            # Find existing audio files in raw_audio_dir
            if raw_audio_dir.exists():
                audio_files = [str(f) for f in raw_audio_dir.glob("*.wav")]
                if not audio_files:
                    print(f"❌ No audio files found in: {raw_audio_dir}")
                    print("   Remove --skip-download flag or provide audio files")
                    sys.exit(1)
                print(f"✓ Found {len(audio_files)} existing audio file(s):")
                for audio_file in audio_files:
                    print(f"   • {audio_file}")
            else:
                print(f"❌ Audio directory not found: {raw_audio_dir}")
                print("   Remove --skip-download flag or create directory with audio files")
                sys.exit(1)
    
    elif audio_source == "files":
        # Pre-downloaded files concatenation workflow
        if not args.skip_concatenate:
            print("\n" + "=" * 70)
            print("STEP 1: CONCATENATE PRE-DOWNLOADED AUDIO FILES")
            print("=" * 70)
            
            concat_config = dataset_config.get("audio_concatenation", {})
            
            print(f"📂 Input directory: {concat_config['input_dir']}")
            print(f"📋 File pattern: {concat_config['file_pattern']}")
            print(f"⏱️  Target chunk duration: {concat_config['target_chunk_duration_minutes']} minutes")
            print(f"🔇 Silence between files: {concat_config['silence_between_files_ms']}ms")
            
            # Run concatenation
            audio_files = concatenate_audio_chunks(
                input_dir=concat_config["input_dir"],
                output_dir=concat_config["temp_output_dir"],
                file_pattern=concat_config.get("file_pattern", "*.mp3"),
                target_duration_minutes=concat_config.get("target_chunk_duration_minutes", 60),
                silence_duration_ms=concat_config.get("silence_between_files_ms", 500),
                sort_order=concat_config.get("sort_order", "filename"),
                max_files_per_chunk=concat_config.get("max_files_per_chunk")
            )
            
            if not audio_files:
                print("\n❌ No audio chunks were created!")
                sys.exit(1)
            
            print(f"\n✅ Created {len(audio_files)} concatenated chunk(s)")
            for audio_file in audio_files:
                print(f"   • {audio_file}")
        else:
            print("\n⏭️  Skipping concatenation step (--skip-concatenate)")
            # Find existing concatenated chunks
            concat_config = dataset_config.get("audio_concatenation", {})
            concat_dir = Path(concat_config.get("temp_output_dir", "data/raw/concatenated"))
            
            if concat_dir.exists():
                audio_files = [str(f) for f in concat_dir.glob("concatenated_chunk_*.wav")]
                if not audio_files:
                    print(f"❌ No concatenated chunks found in: {concat_dir}")
                    print("   Remove --skip-concatenate flag or create chunks first")
                    sys.exit(1)
                print(f"✓ Found {len(audio_files)} existing concatenated chunk(s):")
                for audio_file in audio_files:
                    print(f"   • {audio_file}")
            else:
                print(f"❌ Concatenation directory not found: {concat_dir}")
                print("   Remove --skip-concatenate flag or run concatenation first")
                sys.exit(1)
    
    # ========================================================================
    # STEP 2: PREPARE DATASET
    # ========================================================================
    
    if not args.skip_prepare:
        print("\n" + "=" * 70)
        print("STEP 2: PREPARE DATASET")
        print("=" * 70)
        
        should_prepare = True
        
        if dataset_path.exists():
            metadata_file = dataset_path / "metadata.csv"
            wavs_dir = dataset_path / "wavs"
            
            if metadata_file.exists() and wavs_dir.exists():
                audio_count = len(list(wavs_dir.glob("*.wav")))
                print(f"✓ Dataset already exists: {dataset_path}")
                print(f"  Files: {audio_count} audio files")
                
                # Check if any source audio is newer than dataset
                dataset_time = metadata_file.stat().st_mtime
                newer_audio = False
                for audio_file in audio_files:
                    if Path(audio_file).exists():
                        audio_time = Path(audio_file).stat().st_mtime
                        if audio_time > dataset_time:
                            newer_audio = True
                            break
                
                if newer_audio:
                    print("⚠️  Source audio is newer than dataset!")
                    should_prepare = ask_yes_no("Reprocess dataset?", default=True)
                else:
                    should_prepare = ask_yes_no("Reprocess dataset?", default=False)
                
                if should_prepare:
                    print("🗑️  Removing old dataset...")
                    import shutil
                    shutil.rmtree(dataset_path)
        
        if should_prepare:
            print(f"\n📊 Processing {len(audio_files)} audio file(s)")
            print(f"   Output directory: {dataset_path}")
            print(f"   Using config: configs/dataset.json")
            
            # Create dataset directory
            dataset_path.mkdir(parents=True, exist_ok=True)
            
            # Process each audio file
            all_segments = []
            segment_offset = 0
            
            for idx, audio_file in enumerate(audio_files, 1):
                print(f"\n{'='*70}")
                print(f"Processing audio {idx}/{len(audio_files)}: {Path(audio_file).name}")
                print(f"{'='*70}")
                
                try:
                    # Create temporary dataset for this audio file
                    temp_dataset_dir = dataset_path / f"temp_{idx}"
                    
                    # Unpack config parameters and process
                    punct_thresholds = dataset_config.get("punctuation_split_thresholds", {})
                    prepare_dataset(
                        input_audio_file=str(audio_file),
                        dataset_dir=str(temp_dataset_dir),
                        period_min_length_ms=punct_thresholds["period_min_length_ms"],
                        semicolon_min_length_ms=punct_thresholds["semicolon_min_length_ms"],
                        comma_max_length_ms=punct_thresholds["comma_max_length_ms"],
                        target_phrase_length_ms=dataset_config["target_phrase_length_ms"],
                        target_tolerance_ms=dataset_config["target_tolerance_ms"],
                        whisper_model_size=dataset_config.get("whisper_model_size", "base"),
                        demo_mode=dataset_config.get("demo_mode", False),
                        demo_length_minutes=dataset_config.get("demo_length_minutes", 20),
                        min_phrase_length_ms=dataset_config.get("min_phrase_length_ms", 1500),
                        max_phrase_length_ms=dataset_config.get("max_phrase_length_ms", 12000),
                        min_pause_for_split_sec=dataset_config.get("min_pause_for_split_sec", 0.3),
                        start_padding_ms=dataset_config.get("start_padding_ms", 50),
                        end_padding_ms=dataset_config.get("end_padding_ms", 50),
                        silence_thresh_db=dataset_config.get("silence_thresh_db", -40),
                        min_silence_len_ms=dataset_config.get("min_silence_len_ms", 50),
                        transcription_engine=dataset_config.get("transcription_engine", "whisperx"),
                        whisperx_language=dataset_config.get("whisperx", {}).get("language", "en"),
                        whisperx_alignment_mode=dataset_config.get("whisperx", {}).get("alignment_mode", "word"),
                        whisperx_compute_type=dataset_config.get("whisperx", {}).get("compute_type", "auto")
                    )
                    
                    # Merge this dataset into the main dataset
                    print(f"\n📦 Merging segments from {Path(audio_file).name}...")
                    
                    # Read temporary metadata
                    temp_metadata = temp_dataset_dir / "metadata.csv"
                    if temp_metadata.exists():
                        import csv
                        import shutil
                        
                        # Copy audio files with new numbering
                        wavs_dest = dataset_path / "wavs"
                        wavs_dest.mkdir(exist_ok=True)
                        
                        temp_wavs = temp_dataset_dir / "wavs"
                        
                        # Read metadata and copy files
                        copied_count = 0
                        missing_count = 0
                        with open(temp_metadata, 'r', encoding='utf-8') as f:
                            reader = csv.reader(f, delimiter='|')
                            for idx, row in enumerate(reader):
                                if len(row) >= 2:
                                    # row format: filename_without_ext|text|text (e.g., "audio_00001|text|text")
                                    filename_without_ext = row[0]
                                    text = row[1]
                                    
                                    # Create new filename with offset
                                    new_num = segment_offset + idx
                                    new_filename = f"wavs/{new_num:05d}.wav"
                                    
                                    all_segments.append((new_filename, text))
                                    
                                    # Copy corresponding audio file
                                    # The actual file is in temp_dataset_dir/wavs/audio_00001.wav
                                    old_wav = temp_dataset_dir / "wavs" / f"{filename_without_ext}.wav"
                                    new_wav = dataset_path / new_filename
                                    
                                    if old_wav.exists():
                                        shutil.copy2(old_wav, new_wav)
                                        copied_count += 1
                                    else:
                                        missing_count += 1
                        
                        # Update offset for next file
                        segment_offset += copied_count
                        print(f"✅ Copied {copied_count} audio files")
                        if missing_count > 0:
                            print(f"⚠️  {missing_count} files were not found in temp directory")
                    
                    # Clean up temporary directory
                    import shutil
                    shutil.rmtree(temp_dataset_dir)
                    
                    print(f"✅ Processed {Path(audio_file).name}: {segment_offset} total segments so far")
                    
                except Exception as e:
                    print(f"\n❌ Failed to process {audio_file}: {e}")
                    import traceback
                    traceback.print_exc()
                    
                    # Clean up temporary directory if it exists
                    temp_dataset_dir = dataset_path / f"temp_{idx}"
                    if temp_dataset_dir.exists():
                        import shutil
                        shutil.rmtree(temp_dataset_dir)
                    
                    # Ask if should continue with remaining files
                    if idx < len(audio_files):
                        if not ask_yes_no("Continue with remaining files?", default=True):
                            sys.exit(1)
                    continue
            
            # Write combined metadata
            print(f"\n📝 Writing combined metadata...")
            metadata_file = dataset_path / "metadata.csv"
            with open(metadata_file, 'w', encoding='utf-8') as f:
                for filename, text in all_segments:
                    f.write(f"{filename}|{text}|{text}\n")
            
            print(f"✅ Dataset preparation complete!")
            print(f"   Total segments: {len(all_segments)}")
            print(f"   From {len(audio_files)} audio file(s)")
            
            # Automatic verification and cleanup
            print("\n" + "=" * 70)
            print("VERIFYING DATASET QUALITY")
            print("=" * 70)
            
            print("\n🔍 Running silence verification...")
            verification_stats = verify_dataset_silence(
                dataset_dir=dataset_path,
                silence_thresh_db=dataset_config.get("silence_thresh_db", -60),
                min_silence_len_ms=dataset_config.get("min_silence_len_ms", 20),
                min_expected_silence_ms=50
            )
            
            # Display verification results
            print(f"\n📊 Verification Results:")
            print(f"   Total files: {verification_stats['checked_files']}")
            print(f"   Passed: {verification_stats['passed']}")
            print(f"   Failed: {verification_stats['failed']}")
            print(f"   Pass rate: {verification_stats['pass_rate']:.1f}%")
            
            # Handle failed segments
            if verification_stats['failed'] > 0:
                print(f"\n⚠️  Found {verification_stats['failed']} segments with inadequate silence")
                
                # Show first few failures
                failures = [r for r in verification_stats['results'] if not r['meets_minimum']]
                print("\n   Examples:")
                for result in failures[:5]:
                    issues = ", ".join(result.get("issues", []))
                    print(f"   • {result['file']}: {issues}")
                
                if len(failures) > 5:
                    print(f"   ... and {len(failures) - 5} more")
                
                # Ask user if they want to remove failed segments
                if ask_yes_no("\nRemove failed segments from dataset?", default=True):
                    print("\n🗑️  Removing failed segments...")
                    
                    removal_result = remove_failed_segments(
                        dataset_dir=dataset_path,
                        verification_results=verification_stats,
                        dry_run=False
                    )
                    
                    if removal_result.get("error"):
                        print(f"❌ Error during removal: {removal_result['error']}")
                    else:
                        print(f"✅ Removed {removal_result['removed_count']} files")
                        print(f"✅ Updated metadata.csv")
                        
                        # Re-verify to show final stats
                        print("\n🔍 Re-verifying dataset...")
                        final_stats = verify_dataset_silence(
                            dataset_dir=dataset_path,
                            silence_thresh_db=dataset_config.get("silence_thresh_db", -60),
                            min_silence_len_ms=dataset_config.get("min_silence_len_ms", 20),
                            min_expected_silence_ms=50
                        )
                        
                        print(f"\n📊 Final Dataset:")
                        print(f"   Total files: {final_stats['checked_files']}")
                        print(f"   Pass rate: {final_stats['pass_rate']:.1f}%")
                else:
                    print("Keeping all segments (including failed ones)")
                    print("⚠️  Training with failed segments may affect model quality")
            else:
                print("\n✅ All segments passed verification!")
            
            # Normalize metadata after verification (whether failed segments were removed or not)
            print("\n" + "=" * 70)
            print("NORMALIZING TEXT FOR VITS TRAINING")
            print("=" * 70)
            
            norm_result = normalize_metadata(dataset_path, verbose=False)
            
            if norm_result.get("error"):
                print(f"⚠️  Warning: Normalization failed: {norm_result['error']}")
                print("   Metadata will contain raw text only")
            else:
                print(f"\n✅ Text normalization complete!")
                print(f"   Normalized {norm_result['normalized_lines']} entries")
                if norm_result['errors'] > 0:
                    print(f"   ⚠️  {norm_result['errors']} entries had errors")
        else:
            print("Skipping dataset preparation...")
    else:
        print("\n⏭️  Skipping dataset preparation step (--skip-prepare)")
        if not dataset_path.exists():
            print(f"❌ Dataset not found: {dataset_path}")
            print("   Remove --skip-prepare flag or prepare dataset first")
            sys.exit(1)
    
    # ========================================================================
    # STEP 3: TRAIN MODEL
    # ========================================================================
    
    if not args.skip_train:
        print("\n" + "="*70)
        print("STEP 3: TRAIN MODEL")
        print("="*70)
        
        # Extract layer control parameters from training config
        layer_control = training_config.get("layer_control", {})
        
        # Create fine-tuner instance with layer control parameters
        finetuner = CoquiFineTuner(
            dataset_path=str(dataset_path),
            output_dir=str(output_model_dir),
            pretrained_model=training_config["pretrained_model"],
            freeze_encoder=layer_control.get("freeze_encoder", False),
            freeze_DP=layer_control.get("freeze_DP", False),
            freeze_PE=layer_control.get("freeze_PE", False),
            freeze_flow_decoder=layer_control.get("freeze_flow_decoder", False),
            freeze_waveform_decoder=layer_control.get("freeze_waveform_decoder", False),
            reinit_DP=layer_control.get("reinit_DP", False),
            reinit_text_encoder=layer_control.get("reinit_text_encoder", False)
        )
        
        # Check for existing checkpoints
        checkpoint_path = find_latest_checkpoint(output_model_dir)
        resume_training = False
        
        if checkpoint_path:
            print(f"\n✓ Found existing checkpoint: {checkpoint_path}")
            
            # Check config setting
            auto_resume = pipeline_config.get("auto_resume_training", False)
            
            if auto_resume:
                print("🔄 Auto-resume enabled in config")
                resume_training = True
            else:
                resume_training = ask_yes_no(
                    "Resume from this checkpoint?",
                    default=True
                )
            
            if resume_training:
                print("📂 Will resume from checkpoint")
            else:
                print("🔄 Will start fresh training")
        else:
            print("\n🆕 No existing checkpoints found")
            print("📂 Starting fresh training")
        
        # Validate dataset
        print("\n🔍 Validating dataset...")
        try:
            num_audio, num_metadata = finetuner.validate_dataset()
            print(f"✅ Dataset valid: {num_audio} audio files, {num_metadata} metadata entries")
        except Exception as e:
            print(f"❌ Dataset validation failed: {e}")
            sys.exit(1)
        
        # Download pretrained model
        print(f"\n📥 Loading pretrained model: {training_config['pretrained_model']}")
        pretrained_model_path, pretrained_config_path = finetuner.download_pretrained_model()
        
        if resume_training:
            # Resume from checkpoint
            print("\n🔄 Resuming training from checkpoint...")
            
            # Find config from training directory
            training_dir = checkpoint_path.parent
            config_path = training_dir / "config.json"
            
            if not config_path.exists():
                print(f"❌ Config not found at {config_path}")
                print("Creating new config...")
                config_path = finetuner.create_config(
                    pretrained_config_path,
                    batch_size=training_config["batch_size"],
                    num_epochs=training_config["num_epochs"],
                    lr=training_config["learning_rate"]
                )
            else:
                print(f"✓ Using existing config: {config_path}")
            
            # Start training with checkpoint
            finetuner.start_training(
                config_path=str(config_path),
                pretrained_model_path=pretrained_model_path,
                gpu_id=training_config["gpu_id"],
                continue_from_checkpoint=str(checkpoint_path)
            )
        else:
            # Fresh training
            print("\n🆕 Starting fresh training...")
            
            # Create new config
            config_path = finetuner.create_config(
                pretrained_config_path,
                batch_size=training_config["batch_size"],
                num_epochs=training_config["num_epochs"],
                lr=training_config["learning_rate"]
            )
            
            # Optionally preprocess audio
            if training_config.get("preprocess_audio", True):
                preprocess = ask_yes_no(
                    "Preprocess audio (normalize, resample)?",
                    default=False
                )
                if preprocess:
                    finetuner.preprocess_audio()
            
            # Start training
            finetuner.start_training(
                config_path=str(config_path),
                pretrained_model_path=pretrained_model_path,
                gpu_id=training_config["gpu_id"]
            )
        
        # Test the model
        print("\n🧪 Testing trained model...")
        test_model = ask_yes_no("Generate test audio?", default=True)
        if test_model:
            finetuner.test_model()
    else:
        print("\n⏭️  Skipping training step (--skip-train)")
    
    # ========================================================================
    # DONE
    # ========================================================================
    
    # Cleanup temporary concatenated files if configured
    if audio_source == "files":
        concat_config = dataset_config.get("audio_concatenation", {})
        if concat_config.get("cleanup_temp_files", False):
            print("\n" + "=" * 70)
            print("CLEANING UP TEMPORARY FILES")
            print("=" * 70)
            cleanup_concatenated_files(
                output_dir=concat_config["temp_output_dir"],
                chunk_prefix="concatenated_chunk"
            )
    
    print("\n" + "=" * 70)
    print("✅ PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Dataset: {dataset_path}")
    print(f"📁 Models: {output_model_dir}")
    print(f"📊 Monitor training: tensorboard --logdir {output_model_dir}")
    print(f"\n💡 To resume training later: python main.py --skip-download --skip-prepare")


if __name__ == "__main__":
    main()
