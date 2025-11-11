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

from src.pipeline.download import download_youtube_audio
from src.pipeline.dataset import prepare_dataset
from src.training.finetuner import CoquiFineTuner
from src.utils.audio_verification import verify_dataset_silence, remove_failed_segments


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


def find_latest_checkpoint(output_dir: Path) -> Path:
    """Find the latest checkpoint in output directory"""
    training_dirs = list(output_dir.glob("finetune_custom-*"))
    if not training_dirs:
        return None
    
    latest_dir = max(training_dirs, key=lambda p: p.stat().st_mtime)
    checkpoints = sorted(
        latest_dir.glob("checkpoint_*.pth"),
        key=lambda p: int(p.stem.split('_')[1])
    )
    
    if not checkpoints:
        return None
    
    # Use second-to-last checkpoint (last one might be corrupt from interruption)
    checkpoint = checkpoints[-2] if len(checkpoints) > 1 else checkpoints[-1]
    return checkpoint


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
        "--skip-download",
        action="store_true",
        help="Skip YouTube download step"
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
    
    # Get YouTube URL (CLI arg overrides config)
    youtube_url = args.url or pipeline_config["youtube_url"]
    if youtube_url == "https://www.youtube.com/watch?v=YOUR_VIDEO_ID":
        print("\n⚠️  WARNING: Using default/example YouTube URL!")
        print("   Please update 'youtube_url' in configs/pipeline.json")
        print("   or provide --url argument")
        if not ask_yes_no("\nContinue anyway?", default=False):
            print("Exiting...")
            sys.exit(0)
    
    raw_audio_path = Path(pipeline_config["raw_audio_path"])
    dataset_path = Path(pipeline_config["dataset_path"])
    output_model_dir = Path(pipeline_config["output_model_dir"])
    
    # ========================================================================
    # STEP 1: DOWNLOAD AUDIO
    # ========================================================================
    
    if not args.skip_download:
        print("\n" + "=" * 70)
        print("STEP 1: DOWNLOAD AUDIO")
        print("=" * 70)
        
        if raw_audio_path.exists():
            file_size = raw_audio_path.stat().st_size / (1024 * 1024)
            print(f"✓ Audio file already exists: {raw_audio_path} ({file_size:.1f} MB)")
            
            if not ask_yes_no("Download again?", default=False):
                print("Skipping download...")
            else:
                raw_audio_path.unlink()
                download_youtube_audio(youtube_url, str(raw_audio_path))
        else:
            download_youtube_audio(youtube_url, str(raw_audio_path))
    else:
        print("\n⏭️  Skipping download step (--skip-download)")
        if not raw_audio_path.exists():
            print(f"❌ Audio file not found: {raw_audio_path}")
            print("   Remove --skip-download flag or provide audio file")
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
                audio_files = list(wavs_dir.glob("*.wav"))
                print(f"✓ Dataset already exists: {dataset_path}")
                print(f"  Files: {len(audio_files)} audio files")
                
                # Check if source audio is newer than dataset
                dataset_time = metadata_file.stat().st_mtime
                audio_time = raw_audio_path.stat().st_mtime
                
                if audio_time > dataset_time:
                    print("⚠️  Source audio is newer than dataset!")
                    should_prepare = ask_yes_no("Reprocess dataset?", default=True)
                else:
                    should_prepare = ask_yes_no("Reprocess dataset?", default=False)
                
                if should_prepare:
                    print("🗑️  Removing old dataset...")
                    import shutil
                    shutil.rmtree(dataset_path)
        
        if should_prepare:
            print(f"\n📊 Preparing dataset from: {raw_audio_path}")
            print(f"   Output directory: {dataset_path}")
            print(f"   Using config: configs/dataset.json")
            
            try:
                # Unpack config parameters
                prepare_dataset(
                    input_audio_file=str(raw_audio_path),
                    dataset_dir=str(dataset_path),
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
                print("\n✅ Dataset preparation complete!")
                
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
                
            except Exception as e:
                print(f"\n❌ Dataset preparation failed: {e}")
                import traceback
                traceback.print_exc()
                sys.exit(1)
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
        print("\n" + "=" * 70)
        print("STEP 3: TRAIN MODEL")
        print("=" * 70)
        
        # Create fine-tuner instance
        finetuner = CoquiFineTuner(
            dataset_path=str(dataset_path),
            output_dir=str(output_model_dir),
            pretrained_model=training_config["pretrained_model"]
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
    
    print("\n" + "=" * 70)
    print("✅ PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Dataset: {dataset_path}")
    print(f"📁 Models: {output_model_dir}")
    print(f"📊 Monitor training: tensorboard --logdir {output_model_dir}")
    print(f"\n💡 To resume training later: python main.py --skip-download --skip-prepare")


if __name__ == "__main__":
    main()
