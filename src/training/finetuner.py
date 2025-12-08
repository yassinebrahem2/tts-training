"""Fine-tuning functionality for Coqui TTS models"""

import os
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple


class CoquiFineTuner:
    """Fine-tune Coqui TTS models on custom datasets"""
    
    def __init__(
        self, 
        dataset_path: str, 
        output_dir: str, 
        pretrained_model: str = "tts_models/en/ljspeech/vits", 
        sample_rate: int = 44100,
        freeze_encoder: bool = False,
        freeze_DP: bool = False,
        freeze_PE: bool = False,
        freeze_flow_decoder: bool = False,
        freeze_waveform_decoder: bool = False,
        reinit_DP: bool = False,
        reinit_text_encoder: bool = False
    ):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.pretrained_model = pretrained_model
        self.sample_rate = sample_rate
        
        # Layer control parameters for two-stage training
        self.freeze_encoder = freeze_encoder
        self.freeze_DP = freeze_DP
        self.freeze_PE = freeze_PE
        self.freeze_flow_decoder = freeze_flow_decoder
        self.freeze_waveform_decoder = freeze_waveform_decoder
        self.reinit_DP = reinit_DP
        self.reinit_text_encoder = reinit_text_encoder
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def validate_dataset(self) -> Tuple[int, int]:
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
    
    def preprocess_audio(self, target_sr: int = 22050) -> None:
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
    
    def download_pretrained_model(self) -> Tuple[str, str]:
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
    
    def create_config(
        self, 
        pretrained_config_path: str, 
        batch_size: int = 32, 
        num_epochs: int = 1000, 
        lr: float = 0.00001
    ) -> Path:
        """Create fine-tuning configuration"""
        print("\n⚙️  Creating fine-tuning configuration...")
        
        # Load pretrained config as base
        with open(pretrained_config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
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
            "batch_size": batch_size,
            "batch_group_size": 1,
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
            "lr_gen": 0.0002,
            "lr_disc": 0.0002,
            "dur_loss_alpha": 1.0
        })
        
        # Ensure audio config has required fields
        if "audio" not in config or not config["audio"]:
            config["audio"] = {
                "sample_rate": self.sample_rate,
                "max_wav_value": 32768.0,
            }
        else:
            # Update sample rate from config
            config["audio"]["sample_rate"] = self.sample_rate
        
        # Add layer control parameters to model_args for two-stage training
        if "model_args" not in config:
            config["model_args"] = {}
        
        config["model_args"].update({
            "freeze_encoder": self.freeze_encoder,
            "freeze_DP": self.freeze_DP,
            "freeze_PE": self.freeze_PE,
            "freeze_flow_decoder": self.freeze_flow_decoder,
            "freeze_waveform_decoder": self.freeze_waveform_decoder,
            "reinit_DP": self.reinit_DP,
            "reinit_text_encoder": self.reinit_text_encoder
        })
        
        # Save to models/finetuned/config.json first (base config)
        base_config_path = self.output_dir / "config.json"
        with open(base_config_path, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"✅ Base config saved to: {base_config_path}")
        
        # Return base config path (run-specific config will be created during training)
        config_path = base_config_path
        
        # Pause and ask user if they want to edit the config
        print("\n" + "=" * 60)
        print("⚙️  CONFIGURATION REVIEW")
        print("=" * 60)
        print(f"📄 Config file created at: {config_path}")
        print("\n🔍 Key settings:")
        print(f"   • Learning rate (base): {config.get('lr', 'N/A')}")
        print(f"   • Generator LR: {config.get('lr_gen', 'N/A')}")
        print(f"   • Discriminator LR: {config.get('lr_disc', 'N/A')}")
        print(f"   • Batch size: {config.get('batch_size', 'N/A')}")
        print(f"   • Epochs: {config.get('epochs', 'N/A')}")
        print(f"   • Save step: {config.get('save_step', 'N/A')}")
        print(f"\n🔍 Loss weights:")
        print(f"   • Duration loss: {config.get('dur_loss_alpha', 'N/A')}")
        print(f"   • KL loss: {config.get('kl_loss_alpha', 'N/A')}")
        print(f"   • Mel loss: {config.get('mel_loss_alpha', 'N/A')}")
        print(f"   • Discriminator loss: {config.get('disc_loss_alpha', 'N/A')}")
        print(f"   • Generator loss: {config.get('gen_loss_alpha', 'N/A')}")
        print(f"   • Feature loss: {config.get('feat_loss_alpha', 'N/A')}")
        print("\n" + "=" * 60)
        
        while True:
            response = input("\n❓ Do you want to edit the config before training? (y/n): ").strip().lower()
            if response in ['y', 'yes']:
                print(f"\n📝 Please edit the config file: {config_path}")
                print("   Press ENTER when you're done editing...")
                input()
                
                # Reload the config after editing
                try:
                    with open(config_path, 'r') as f:
                        updated_config = json.load(f)
                    print("✅ Config reloaded successfully")
                    
                    # Show updated key settings
                    print("\n🔍 Updated settings:")
                    print(f"   • Learning rate (base): {updated_config.get('lr', 'N/A')}")
                    print(f"   • Generator LR: {updated_config.get('lr_gen', 'N/A')}")
                    print(f"   • Discriminator LR: {updated_config.get('lr_disc', 'N/A')}")
                    print(f"   • Batch size: {updated_config.get('batch_size', 'N/A')}")
                    print(f"   • Epochs: {updated_config.get('epochs', 'N/A')}")
                    print(f"   • Save step: {updated_config.get('save_step', 'N/A')}")
                    print(f"\n🔍 Loss weights:")
                    print(f"   • Duration loss: {updated_config.get('dur_loss_alpha', 'N/A')}")
                    print(f"   • KL loss: {updated_config.get('kl_loss_alpha', 'N/A')}")
                    print(f"   • Mel loss: {updated_config.get('mel_loss_alpha', 'N/A')}")
                    print(f"   • Discriminator loss: {updated_config.get('disc_loss_alpha', 'N/A')}")
                    print(f"   • Generator loss: {updated_config.get('gen_loss_alpha', 'N/A')}")
                    print(f"   • Feature loss: {updated_config.get('feat_loss_alpha', 'N/A')}")
                except json.JSONDecodeError as e:
                    print(f"❌ Error reading config: {e}")
                    print("   Please fix the JSON syntax and try again.")
                    continue
                break
            elif response in ['n', 'no']:
                print("✅ Proceeding with default config")
                break
            else:
                print("   Please enter 'y' or 'n'")
        
        print("=" * 60 + "\n")
        return config_path
    
    def start_training(
        self, 
        config_path: str, 
        pretrained_model_path: str, 
        gpu_id: int = 0, 
        continue_from_checkpoint: Optional[str] = None
    ) -> None:
        """Start the fine-tuning process"""
        print(f"\n🚀 Starting fine-tuning on GPU {gpu_id}...")
        print("=" * 60)
        
        # Validate checkpoint if provided
        if continue_from_checkpoint:
            checkpoint_path = Path(continue_from_checkpoint)
            if checkpoint_path.is_file():
                # Validate the checkpoint file
                import torch
                try:
                    torch.load(str(checkpoint_path), map_location='cpu', weights_only=False)
                    print(f"✅ Checkpoint validated: {checkpoint_path.name}")
                except Exception as e:
                    print(f"❌ Checkpoint corrupted: {checkpoint_path.name}")
                    print(f"   Error: {e}")
                    print("   Looking for alternative checkpoint...")
                    
                    # Find next valid checkpoint
                    checkpoint_dir = checkpoint_path.parent
                    all_checkpoints = sorted(
                        checkpoint_dir.glob("checkpoint_*.pth"),
                        key=lambda p: int(p.stem.split('_')[1]),
                        reverse=True
                    )
                    
                    valid_checkpoint = None
                    for ckpt in all_checkpoints:
                        if ckpt == checkpoint_path:
                            continue  # Skip the corrupted one
                        try:
                            torch.load(str(ckpt), map_location='cpu', weights_only=False)
                            valid_checkpoint = ckpt
                            break
                        except Exception:
                            print(f"⚠️  Skipping corrupted: {ckpt.name}")
                            continue
                    
                    if valid_checkpoint:
                        print(f"✅ Using valid checkpoint: {valid_checkpoint.name}")
                        continue_from_checkpoint = str(valid_checkpoint)
                    else:
                        print("❌ No valid checkpoints found. Starting from pretrained model.")
                        continue_from_checkpoint = None
        
        # Load base config from models/finetuned/config.json to get ALL model_args
        base_config_path = self.output_dir / "config.json"
        if base_config_path.exists():
            print(f"📥 Loading base config from: {base_config_path}")
            with open(base_config_path, 'r', encoding='utf-8') as f:
                base_config = json.load(f)
            
            # Extract ALL model_args from base config
            if "model_args" in base_config:
                base_model_args = base_config["model_args"].copy()
                print(f"🔧 Found {len(base_model_args)} parameters in base config model_args")
        else:
            base_model_args = {}
        
        # Clean the config file
        print("Cleaning config file...")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # Remove problematic fields (but keep model_args for layer control)
        problematic_fields = [
            'discriminator',
            'model_params',
            'disc_scheduler_params',
            'disc_optimizer_params',
        ]
        
        for field in problematic_fields:
            config.pop(field, None)
            
        # Apply ALL model_args from base config AFTER cleaning
        if base_model_args:
            if "model_args" not in config:
                config["model_args"] = {}
            # Merge: keep existing model_args from pretrained, then override with base config values
            config["model_args"].update(base_model_args)
            print("✅ All model_args from base config applied")
            print(f"   Total model_args: {len(config['model_args'])}")
            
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
        
        # Use continue_path if resuming from checkpoint
        if continue_from_checkpoint:
            checkpoint_path = Path(continue_from_checkpoint)
            
            if checkpoint_path.is_file():
                # Specific checkpoint file provided - delete any newer checkpoints to force TTS to use this one
                continue_dir = checkpoint_path.parent
                all_checkpoints = sorted(
                    continue_dir.glob("checkpoint_*.pth"),
                    key=lambda p: int(p.stem.split('_')[1])
                )
                
                target_step = int(checkpoint_path.stem.split('_')[1])
                
                # Delete any checkpoints newer than the target
                deleted_count = 0
                for ckpt in all_checkpoints:
                    ckpt_step = int(ckpt.stem.split('_')[1])
                    if ckpt_step > target_step:
                        print(f"🗑️  Deleting newer checkpoint: {ckpt.name} (likely corrupted)")
                        ckpt.unlink()
                        deleted_count += 1
                
                if deleted_count > 0:
                    print(f"✅ Deleted {deleted_count} checkpoint(s) newer than {checkpoint_path.name}")
                
                # Now use continue_path - it will find our desired checkpoint as the latest
                cmd.extend(["--continue_path", str(continue_dir)])
                print(f"📂 Continuing from checkpoint: {checkpoint_path.name}")
                print(f"   ⚙️  TTS will resume from this checkpoint")
            else:
                # Directory passed - use it directly (TTS will pick latest)
                cmd.extend(["--continue_path", str(checkpoint_path)])
                print(f"📂 Continuing from directory: {checkpoint_path}")
                print(f"   ⚠️  TTS will auto-select latest checkpoint")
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
    
    def test_model(self, test_text: str = "Hello, this is a test of the fine-tuned model.") -> None:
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
                checkpoints = sorted(
                    latest_dir.glob("checkpoint_*.pth"), 
                    key=lambda p: int(p.stem.split('_')[1])
                )
                if checkpoints:
                    checkpoints = [checkpoints[-1]]
            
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
    
    def run_full_pipeline(
        self, 
        preprocess: bool = True, 
        batch_size: int = 32, 
        num_epochs: int = 1000, 
        lr: float = 0.00001, 
        gpu_id: int = 0, 
        skip_training: bool = False,
        freeze_encoder: bool = False,
        freeze_DP: bool = False,
        freeze_PE: bool = False,
        freeze_flow_decoder: bool = False,
        freeze_waveform_decoder: bool = False,
        reinit_DP: bool = False,
        reinit_text_encoder: bool = False
    ) -> None:
        """Run the complete fine-tuning pipeline"""
        print("=" * 60)
        print("🎤 COQUI TTS FINE-TUNING PIPELINE")
        print("=" * 60)
        
        # Update layer control parameters if provided
        self.freeze_encoder = freeze_encoder
        self.freeze_DP = freeze_DP
        self.freeze_PE = freeze_PE
        self.freeze_flow_decoder = freeze_flow_decoder
        self.freeze_waveform_decoder = freeze_waveform_decoder
        self.reinit_DP = reinit_DP
        self.reinit_text_encoder = reinit_text_encoder
        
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
            print(f"   To train, run: python scripts/train.py --dataset {self.dataset_path} --output {self.output_dir} --resume")
        
        print("\n" + "=" * 60)
        print("✅ PIPELINE COMPLETE!")
        print("=" * 60)
        print(f"\n📁 Output directory: {self.output_dir}")
        print(f"📊 Monitor training: tensorboard --logdir {self.output_dir}")
        print(f"🎵 Test audio: {self.output_dir}/test_output.wav")

