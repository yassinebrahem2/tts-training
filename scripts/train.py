#!/usr/bin/env python3
"""Train/fine-tune TTS model on custom dataset"""

import sys
import argparse
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training import CoquiFineTuner


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Coqui TTS model on custom dataset")
    
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to dataset directory (containing wavs/ and metadata.csv)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/finetuned",
        help="Output directory for models and logs (default: models/finetuned)"
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default="tts_models/en/ljspeech/vits",
        help="Pretrained model name"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Number of epochs"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.00001,
        help="Learning rate"
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="GPU device ID"
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Skip audio preprocessing"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training (only setup)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training with existing config"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to continue training from"
    )
    
    # Layer control parameters for two-stage training
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="Freeze text encoder during training"
    )
    parser.add_argument(
        "--freeze-DP",
        action="store_true",
        help="Freeze duration predictor during training"
    )
    parser.add_argument(
        "--freeze-PE",
        action="store_true",
        help="Freeze posterior encoder during training"
    )
    parser.add_argument(
        "--freeze-flow-decoder",
        action="store_true",
        help="Freeze flow decoder during training"
    )
    parser.add_argument(
        "--freeze-waveform-decoder",
        action="store_true",
        help="Freeze waveform decoder during training"
    )
    parser.add_argument(
        "--reinit-DP",
        action="store_true",
        help="Reinitialize duration predictor before training"
    )
    parser.add_argument(
        "--reinit-text-encoder",
        action="store_true",
        help="Reinitialize text encoder before training"
    )
    
    args = parser.parse_args()
    
    # Load training config if provided
    config = {}
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = json.load(f)
    
    # Load dataset config for sample_rate
    dataset_config_path = Path("configs/dataset.json")
    if dataset_config_path.exists():
        with open(dataset_config_path, 'r') as f:
            dataset_config = json.load(f)
            # Get sample_rate from dataset config if not in training config
            if 'sample_rate' not in config:
                config['sample_rate'] = dataset_config.get('sample_rate', 48000)
    
    # Get sample rate from config or use default
    sample_rate = config.get("sample_rate", 48000)
    
    # Create fine-tuner instance
    finetuner = CoquiFineTuner(
        dataset_path=args.dataset,
        output_dir=args.output,
        pretrained_model=args.pretrained,
        sample_rate=sample_rate,
        freeze_encoder=args.freeze_encoder,
        freeze_DP=args.freeze_DP,
        freeze_PE=args.freeze_PE,
        freeze_flow_decoder=args.freeze_flow_decoder,
        freeze_waveform_decoder=args.freeze_waveform_decoder,
        reinit_DP=args.reinit_DP,
        reinit_text_encoder=args.reinit_text_encoder
    )
    
    if args.resume:
        # Resume training
        print("=" * 60)
        print("🎤 RESUMING COQUI TTS TRAINING")
        print("=" * 60)
        
        finetuner.validate_dataset()
        
        # Get pretrained model path
        pretrained_model_path, _ = finetuner.download_pretrained_model()
        
        # Determine checkpoint path
        checkpoint_path = None
        if args.checkpoint:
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
                checkpoints = sorted(
                    latest_dir.glob("checkpoint_*.pth"), 
                    key=lambda p: int(p.stem.split('_')[1])
                )
                if checkpoints:
                    checkpoint_path = checkpoints[-2] if len(checkpoints) > 1 else checkpoints[-1]
                    print(f"📂 Auto-detected checkpoint: {checkpoint_path}")
        
        # Use existing config from the most recent training directory
        training_dirs = list(finetuner.output_dir.glob("finetune_custom-*"))
        if not training_dirs:
            config_path = finetuner.output_dir / "config.json"
        else:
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
            'lr_disc',
            'model_args',
            'discriminator',
            'model_params',
            'disc_scheduler_params',
            'disc_optimizer_params',
        ]
        
        for field in problematic_fields:
            config.pop(field, None)
            
        if 'model' in config and isinstance(config['model'], dict):
            for field in problematic_fields:
                config['model'].pop(field, None)
                
        # Save cleaned config
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
                
        finetuner.start_training(
            str(config_path), 
            pretrained_model_path, 
            args.gpu, 
            continue_from_checkpoint=str(checkpoint_path) if checkpoint_path else None
        )
    else:
        # Run full pipeline
        finetuner.run_full_pipeline(
            preprocess=not args.no_preprocess,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            lr=args.lr,
            gpu_id=args.gpu,
            skip_training=args.skip_training,
            freeze_encoder=args.freeze_encoder,
            freeze_DP=args.freeze_DP,
            freeze_PE=args.freeze_PE,
            freeze_flow_decoder=args.freeze_flow_decoder,
            freeze_waveform_decoder=args.freeze_waveform_decoder,
            reinit_DP=args.reinit_DP,
            reinit_text_encoder=args.reinit_text_encoder
        )


if __name__ == "__main__":
    main()

