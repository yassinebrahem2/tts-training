#!/usr/bin/env python3
"""
Coqui TTS Fine-tuning Script
Complete pipeline for fine-tuning a pretrained TTS model on custom dataset
"""

import os
import json
import argparse
import subprocess
import sys
from pathlib import Path
import shutil

class CoquiFineTuner:
    def __init__(self, dataset_path, output_dir, pretrained_model="tts_models/en/ljspeech/vits"):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.pretrained_model = pretrained_model
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def validate_dataset(self):
        """Validate dataset structure and files"""
        print("🔍 Validating dataset...")
        
        wavs_dir = self.dataset_path / "wavs"
        metadata_file = self.dataset_path / "metadata.csv"
        
        if not wavs_dir.exists():
            raise FileNotFoundError(f"wavs directory not found at {wavs_dir}")
        
        if not metadata_file.exists():
            raise FileNotFoundError(f"metadata.csv not found at {metadata_file}")
        
        # Count audio files
        audio_files = list(wavs_dir.glob("*.wav"))
        print(f"✅ Found {len(audio_files)} audio files")
        
        # Validate metadata
        with open(metadata_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        print(f"✅ Found {len(lines)} entries in metadata.csv")
        
        if len(lines) == 0:
            raise ValueError("metadata.csv is empty!")
        
        return len(audio_files), len(lines)
    
    def preprocess_audio(self, target_sr=22050):
        """Normalize and resample audio files"""
        print(f"\n🎵 Preprocessing audio (target sample rate: {target_sr} Hz)...")
        
        try:
            import librosa
            import soundfile as sf
            import numpy as np
        except ImportError:
            print("⚠️  librosa not installed. Skipping audio preprocessing.")
            print("   Install with: pip install librosa soundfile")
            return
        
        # Move original files to wavs_raw, process into wavs
        wavs_dir = self.dataset_path / "wavs"
        wavs_raw_dir = self.dataset_path / "wavs_raw"
        
        # Rename wavs to wavs_raw
        if wavs_dir.exists() and not wavs_raw_dir.exists():
            wavs_dir.rename(wavs_raw_dir)
            wavs_dir.mkdir(exist_ok=True)
            print(f"✓ Moved original files to {wavs_raw_dir}")
        elif not wavs_raw_dir.exists():
            raise FileNotFoundError(f"Original wavs directory not found!")
        
        audio_files = list(wavs_raw_dir.glob("*.wav"))
        
        for i, audio_file in enumerate(audio_files):
            if i % 100 == 0:
                print(f"   Processing {i}/{len(audio_files)}...")
            
            try:
                # Load audio
                y, sr = librosa.load(audio_file, sr=target_sr, mono=True)
                
                # Normalize
                y = y / np.max(np.abs(y)) * 0.95
                
                # Trim silence
                y, _ = librosa.effects.trim(y, top_db=20)
                
                # Save to wavs directory (replacing raw)
                output_path = wavs_dir / audio_file.name
                sf.write(output_path, y, target_sr)
                
            except Exception as e:
                print(f"   ⚠️  Error processing {audio_file.name}: {e}")
        
        # Update metadata format: remove path prefix and .wav extension
        # Change from "wavs/00001.wav" or "00001.wav" to "00001"
        metadata_file = self.dataset_path / "metadata.csv"
        with open(metadata_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        new_lines = []
        for line in lines:
            parts = line.split('|')
            if len(parts) >= 2:
                # Clean filename: remove path prefix and .wav extension
                filename = parts[0]
                # Remove any directory path
                if '/' in filename:
                    filename = filename.split('/')[-1]
                # Remove .wav extension if present
                if filename.endswith('.wav'):
                    filename = filename[:-4]
                # Reconstruct line with cleaned filename
                parts[0] = filename
                new_lines.append('|'.join(parts))
            else:
                new_lines.append(line)
        
        with open(metadata_file, 'w', encoding='utf-8') as f:
            f.writelines(new_lines)
        
        print(f"✅ Processed {len(audio_files)} audio files")
        print(f"✅ Updated metadata.csv format (filename only, no path/extension)")
    
    def download_pretrained_model(self):
        """Download pretrained model"""
        print(f"\n📥 Downloading pretrained model: {self.pretrained_model}")
        
        try:
            from TTS.utils.manage import ModelManager
            manager = ModelManager()
            model_path, config_path, _ = manager.download_model(self.pretrained_model)
            print(f"✅ Model downloaded to: {model_path}")
            return model_path, config_path
        except Exception as e:
            print(f"❌ Error downloading model: {e}")
            sys.exit(1)
    
    def create_config(self, pretrained_config_path, batch_size=32, num_epochs=1000, lr=0.00001):
        """Create fine-tuning configuration"""
        print("\n⚙️  Creating fine-tuning configuration...")
        
        # Load pretrained config as base
        with open(pretrained_config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        # Clean base config
        config.pop('lr_disc', None)  # Remove lr_disc if it exists in base config
        
        # Update for fine-tuning
        config.update({
            "run_name": "finetune_custom",
            "run_description": "Fine-tuning on custom dataset",
            "output_path": str(self.output_dir),
            "phoneme_cache_path": str(self.output_dir / "phoneme_cache"),
            "compute_input_seq_cache": True,
            "datasets": [{
                "name": "custom_dataset",
                "path": str(self.dataset_path) + "/",
                "meta_file_train": "metadata.csv",
                "meta_file_val": "metadata.csv",
                "language": "en",
                "formatter": "ljspeech"
            }],
            "batch_size": batch_size,  # ← ADD THIS LINE
            "batch_group_size": 1,      # ← ADD THIS LINE TOO
            "train_batch_size": batch_size,
            "eval_batch_size": max(8, batch_size // 2),
            "num_loader_workers": 4,
            "num_epochs": num_epochs,
            "epochs": num_epochs,
            "lr": lr,
            "lr_scheduler": "ExponentialLR",
            "lr_decay": 0.999,
            "print_step": 25,
            "save_step": 1000,
            "save_n_checkpoints": 5,
            "save_best_after": 1000,
            "mixed_precision": True,
            "run_eval": True,
            "test_delay_epochs": 0,
            "audio": config.get("audio", {}),
            "use_speaker_embedding": False,
            "use_d_vector_file": False,
            "d_vector_dim": 0,
            "lr_gen": 0.0001
        })
        # Ensure audio config has required fields
        if "audio" not in config or not config["audio"]:
            config["audio"] = {
                "sample_rate": 22050,
                "max_wav_value": 32768.0,
            }
        config_path = self.output_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"✅ Config saved to: {config_path}")
        return config_path
    
    def start_training(self, config_path, pretrained_model_path, gpu_id=0, continue_from_checkpoint=None):
        """Start the fine-tuning process"""
        print(f"\n🚀 Starting fine-tuning on GPU {gpu_id}...")
        print("=" * 60)
        
        # Clean the config file
        print("Cleaning config file...")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            
        # Remove problematic fields
        problematic_fields = [
            'lr_disc',           # Remove discriminator learning rate
            'model_args',        # Remove model arguments that might reference discriminator
            'discriminator',     # Remove discriminator config
            'model_params',      # Remove model params that might reference discriminator
            'disc_scheduler_params',  # Remove discriminator scheduler params
            'disc_optimizer_params',  # Remove discriminator optimizer params
        ]
        
        for field in problematic_fields:
            config.pop(field, None)
            
        # Also clean nested model parameters if they exist
        if 'model' in config:
            if isinstance(config['model'], dict):
                for field in problematic_fields:
                    config['model'].pop(field, None)
            
        # Save cleaned config
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        
        # Check if TTS is installed
        try:
            import TTS
            tts_path = Path(TTS.__file__).parent.parent
        except ImportError:
            print("❌ TTS not installed. Install with: pip install TTS")
            sys.exit(1)
        
        train_script = tts_path / "TTS" / "bin" / "train_tts.py"
        
        if not train_script.exists():
            print(f"❌ Training script not found at {train_script}")
            print("   Try installing from source: git clone https://github.com/coqui-ai/TTS && cd TTS && pip install -e .")
            sys.exit(1)
        
        # Build command
        cmd = [
            sys.executable,
            str(train_script),
            "--config_path", str(config_path),
        ]
        
        # Use continue_path if resuming from checkpoint, otherwise use restore_path
        if continue_from_checkpoint:
            # continue_path expects a directory, not a file
            checkpoint_path = Path(continue_from_checkpoint)
            if checkpoint_path.is_file():
                # If a specific checkpoint file was provided, use its parent directory
                continue_dir = checkpoint_path.parent
            else:
                continue_dir = checkpoint_path
            
            cmd.extend(["--continue_path", str(continue_dir)])
            print(f"📂 Continuing from directory: {continue_dir}")
            print(f"   (Will use latest checkpoint in this directory)")
        else:
            cmd.extend(["--restore_path", str(pretrained_model_path)])
            print(f"📂 Starting from pretrained model: {pretrained_model_path}")
        
        # Set GPU
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        
        print(f"Command: {' '.join(cmd)}")
        print("=" * 60)
        print("\n💡 Training started! Monitor with: tensorboard --logdir", self.output_dir)
        print("💡 Monitor GPU: watch -n 1 nvidia-smi")
        print("💡 Press Ctrl+C to stop training\n")
        
        # Run training
        try:
            subprocess.run(cmd, env=env, check=True)
        except KeyboardInterrupt:
            print("\n\n⚠️  Training interrupted by user")
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Training failed with error code {e.returncode}")
            sys.exit(1)
    
    def test_model(self, test_text="Hello, this is a test of the fine-tuned model."):
        """Test the trained model"""
        print("\n🧪 Testing fine-tuned model...")
        
        try:
            from TTS.utils.synthesizer import Synthesizer
            
            # Find the training directory
            training_dirs = list(self.output_dir.glob("finetune_custom-*"))
            if not training_dirs:
                print("❌ No training directory found")
                return
            
            # Get the most recent training directory
            latest_dir = max(training_dirs, key=lambda p: p.stat().st_mtime)
            
            # Find best model or latest checkpoint
            checkpoints = list(latest_dir.glob("best_model.pth"))
            if not checkpoints:
                checkpoints = sorted(latest_dir.glob("checkpoint_*.pth"), 
                                   key=lambda p: int(p.stem.split('_')[1]))
                if checkpoints:
                    checkpoints = [checkpoints[-1]]  # Get latest checkpoint
            
            if not checkpoints:
                print("❌ No model checkpoints found")
                return
            
            model_path = checkpoints[0]
            config_path = latest_dir / "config.json"
            
            if not config_path.exists():
                print(f"❌ Config not found at {config_path}")
                return
            
            print(f"Loading model from: {model_path}")
            
            # Use Synthesizer instead of TTS API for checkpoint loading
            synthesizer = Synthesizer(
                tts_checkpoint=str(model_path),
                tts_config_path=str(config_path),
                use_cuda=True
            )
            
            output_path = self.output_dir / "test_output.wav"
            wav = synthesizer.tts(text=test_text)
            synthesizer.save_wav(wav, str(output_path))
            
            print(f"✅ Test audio saved to: {output_path}")
            
        except Exception as e:
            print(f"❌ Error testing model: {e}")
            import traceback
            traceback.print_exc()
    
    def run_full_pipeline(self, preprocess=True, batch_size=32, num_epochs=1000, 
                         lr=0.00001, gpu_id=0, skip_training=False):
        """Run the complete fine-tuning pipeline"""
        print("=" * 60)
        print("🎤 COQUI TTS FINE-TUNING PIPELINE")
        print("=" * 60)
        
        # Step 1: Validate dataset
        self.validate_dataset()
        
        # Step 2: Preprocess audio (optional)
        if preprocess:
            self.preprocess_audio()
        
        # Step 3: Download pretrained model
        pretrained_model_path, pretrained_config_path = self.download_pretrained_model()
        
        # Step 4: Create config
        config_path = self.create_config(pretrained_config_path, batch_size, num_epochs, lr)
        
        # Step 5: Start training
        if not skip_training:
            self.start_training(config_path, pretrained_model_path, gpu_id)
            
            # Step 6: Test model
            self.test_model()
        else:
            print("\n⏭️  Skipping training (--skip-training flag set)")
            print(f"   To train, run: python {__file__} --dataset {self.dataset_path} --output {self.output_dir} --resume")
        
        print("\n" + "=" * 60)
        print("✅ PIPELINE COMPLETE!")
        print("=" * 60)
        print(f"\n📁 Output directory: {self.output_dir}")
        print(f"📊 Monitor training: tensorboard --logdir {self.output_dir}")
        print(f"🎵 Test audio: {self.output_dir}/test_output.wav")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Coqui TTS model on custom dataset")
    
    parser.add_argument("--dataset", type=str, required=True,
                       help="Path to dataset directory (containing wavs/ and metadata.csv)")
    parser.add_argument("--output", type=str, default="output",
                       help="Output directory for models and logs")
    parser.add_argument("--pretrained", type=str, default="tts_models/en/ljspeech/vits",
                       help="Pretrained model name")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Training batch size")
    parser.add_argument("--epochs", type=int, default=1000,
                       help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.00001,
                       help="Learning rate")
    parser.add_argument("--gpu", type=int, default=0,
                       help="GPU device ID")
    parser.add_argument("--no-preprocess", action="store_true",
                       help="Skip audio preprocessing")
    parser.add_argument("--skip-training", action="store_true",
                       help="Skip training (only setup)")
    parser.add_argument("--resume", action="store_true",
                       help="Resume training with existing config (skips config creation)")
    parser.add_argument("--checkpoint", type=str, default=None,
                   help="Path to checkpoint to continue training from")
    
    args = parser.parse_args()
    
    # Create fine-tuner instance
    finetuner = CoquiFineTuner(
        dataset_path=args.dataset,
        output_dir=args.output,
        pretrained_model=args.pretrained
    )
    
    if args.resume:
        # Only run validation and training
        print("=" * 60)
        print("🎤 RESUMING COQUI TTS TRAINING")
        print("=" * 60)
        
        finetuner.validate_dataset()
        
        # Get pretrained model path
        pretrained_model_path, _ = finetuner.download_pretrained_model()
        
        # Determine checkpoint path
        checkpoint_path = None
        if args.checkpoint:
            # Use provided checkpoint
            checkpoint_path = Path(args.checkpoint)
            if not checkpoint_path.exists():
                print(f"❌ Checkpoint not found at {checkpoint_path}")
                sys.exit(1)
            print(f"📂 Using specified checkpoint: {checkpoint_path}")
        else:
            # Try to find latest checkpoint automatically
            training_dirs = list(finetuner.output_dir.glob("finetune_custom-*"))
            if training_dirs:
                latest_dir = max(training_dirs, key=lambda p: p.stat().st_mtime)
                checkpoints = sorted(latest_dir.glob("checkpoint_*.pth"), 
                                key=lambda p: int(p.stem.split('_')[1]))
                if checkpoints:
                    # Get the second-to-last checkpoint (last one might be incomplete)
                    checkpoint_path = checkpoints[-2] if len(checkpoints) > 1 else checkpoints[-1]
                    print(f"📂 Auto-detected checkpoint: {checkpoint_path}")
        
        # Use existing config from the most recent training directory
        training_dirs = list(finetuner.output_dir.glob("finetune_custom-*"))
        if not training_dirs:
            config_path = finetuner.output_dir / "config.json"
        else:
            # Get the most recent training directory
            latest_dir = max(training_dirs, key=lambda p: p.stat().st_mtime)
            config_path = latest_dir / "config.json"
            
        if not config_path.exists():
            print(f"❌ Config not found at {config_path}")
            sys.exit(1)
            
        print(f"Using config from: {config_path}")
        
        # Load and clean config
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            
        # Remove problematic fields
        problematic_fields = [
            'lr_disc',           # Remove discriminator learning rate
            'model_args',        # Remove model arguments that might reference discriminator
            'discriminator',     # Remove discriminator config
            'model_params',      # Remove model params that might reference discriminator
            'disc_scheduler_params',  # Remove discriminator scheduler params
            'disc_optimizer_params',  # Remove discriminator optimizer params
        ]
        
        for field in problematic_fields:
            config.pop(field, None)
            
        # Also clean nested model parameters if they exist
        if 'model' in config and isinstance(config['model'], dict):
            for field in problematic_fields:
                config['model'].pop(field, None)
                
        # Save cleaned config
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
                
        finetuner.start_training(config_path, pretrained_model_path, args.gpu, 
                                continue_from_checkpoint=checkpoint_path)
    else:
        # Run full pipeline
        finetuner.run_full_pipeline(
            preprocess=not args.no_preprocess,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            lr=args.lr,
            gpu_id=args.gpu,
            skip_training=args.skip_training
        )


if __name__ == "__main__":
    main()
