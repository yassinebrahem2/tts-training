# VITS Layer Freezing and Reinitialization Guide

## Overview

This guide explains how to use layer freezing and reinitialization features for two-stage VITS fine-tuning in the Coqui TTS pipeline.

## What is Two-Stage Training?

Two-stage training is a technique where you:
1. **Stage 1**: Freeze certain model components and train others
2. **Stage 2**: Unfreeze components and fine-tune the entire model

This approach can lead to better convergence and voice quality.

## Available Parameters

### Freezing Parameters (Prevent Training)

- `freeze_encoder` - Freeze text encoder (phoneme/text processing)
- `freeze_DP` - Freeze Duration Predictor (controls speech timing)
- `freeze_PE` - Freeze Posterior Encoder (encodes speech features)
- `freeze_flow_decoder` - Freeze Flow Decoder (normalizing flow)
- `freeze_waveform_decoder` - Freeze Waveform Decoder (vocoder/HiFi-GAN)

### Reinitialization Parameters (Reset to Random Weights)

- `reinit_DP` - Reinitialize Duration Predictor before training
- `reinit_text_encoder` - Reinitialize Text Encoder before training

## Usage Examples

### Method 1: Command Line Arguments

```bash
# Stage 1: Train only the waveform decoder (freeze everything else)
python scripts/train.py \
  --dataset data/datasets/my_voice \
  --output models/stage1 \
  --freeze-encoder \
  --freeze-DP \
  --freeze-PE \
  --freeze-flow-decoder \
  --epochs 50 \
  --batch-size 8

# Stage 2: Fine-tune everything (no freezing)
python scripts/train.py \
  --dataset data/datasets/my_voice \
  --output models/stage2 \
  --epochs 100 \
  --batch-size 8
```

### Method 2: Python API

```python
from src.training import CoquiFineTuner

# Create finetuner with layer control
finetuner = CoquiFineTuner(
    dataset_path="data/datasets/my_voice",
    output_dir="models/stage1",
    pretrained_model="tts_models/en/ljspeech/vits",
    sample_rate=22050,
    # Freeze parameters
    freeze_encoder=True,
    freeze_DP=True,
    freeze_PE=True,
    freeze_flow_decoder=True,
    freeze_waveform_decoder=False,  # Train only this
    # Reinit parameters
    reinit_DP=False,
    reinit_text_encoder=False
)

# Run training
finetuner.run_full_pipeline(
    preprocess=True,
    batch_size=8,
    num_epochs=50,
    lr=0.00001,
    gpu_id=0
)
```

### Method 3: Config File

Edit `configs/training.json`:

```json
{
  "pretrained_model": "tts_models/en/ljspeech/vits",
  "batch_size": 8,
  "num_epochs": 150,
  "learning_rate": 0.00001,
  "gpu_id": 0,
  "preprocess_audio": true,
  "layer_control": {
    "freeze_encoder": true,
    "freeze_DP": true,
    "freeze_PE": true,
    "freeze_flow_decoder": true,
    "freeze_waveform_decoder": false,
    "reinit_DP": false,
    "reinit_text_encoder": false
  }
}
```

## Common Two-Stage Training Strategies

### Research-Based Two-Stage Fine-Tuning (Recommended)

**Purpose:** Prevent catastrophic forgetting of pretrained text encoder while adapting to new voice.

#### **Stage 1: Retrain Text Encoder & Duration Predictor (0-13k steps)**

**Goal:** Adapt text encoder and duration predictor to target voice pronunciation/timing.

```python
# Stage 1: Reinitialize and train text encoder + DP
finetuner = CoquiFineTuner(
    dataset_path="data/datasets/my_voice",
    output_dir="models/run5_stage1",
    pretrained_model="tts_models/en/ljspeech/vits",
    # Reinitialize these components
    reinit_text_encoder=True,
    reinit_DP=True,
    # Train everything (nothing frozen)
    freeze_encoder=False,
    freeze_DP=False,
    freeze_PE=False,
    freeze_flow_decoder=False,
    freeze_waveform_decoder=False
)
finetuner.run_full_pipeline(
    batch_size=8,
    num_epochs=15,  # ~13k steps
    lr=0.0002,
    gpu_id=0
)
```

**At 13k steps:** Stop training, evaluate audio. Pronunciation should sound correct (even if quality is poor).

#### **Stage 2: Freeze Text Encoder/DP, Train Audio Quality (13k-50k steps)**

**Goal:** Improve voice quality without destroying pronunciation learned in Stage 1.

```python
# Stage 2: Freeze text encoder/DP, train acoustic quality
finetuner = CoquiFineTuner(
    dataset_path="data/datasets/my_voice",
    output_dir="models/run5_stage2",
    pretrained_model="tts_models/en/ljspeech/vits",
    # Freeze the trained components
    freeze_encoder=True,
    freeze_DP=True,
    # Train acoustic components
    freeze_PE=False,
    freeze_flow_decoder=False,
    freeze_waveform_decoder=False,
    # Don't reinitialize (use Stage 1 weights)
    reinit_text_encoder=False,
    reinit_DP=False
)

# Resume from Stage 1 checkpoint
finetuner.run_full_pipeline(
    batch_size=8,
    num_epochs=45,  # Continue to ~50k total steps
    lr=0.0001,  # Lower LR for stability
    gpu_id=0
)
```

**CLI equivalent:**
```bash
# Stage 1: Retrain text encoder and DP
python scripts/train.py \
  --dataset data/datasets/my_voice \
  --output models/run5_stage1 \
  --reinit-text-encoder \
  --reinit-DP \
  --epochs 15 \
  --batch-size 8 \
  --lr 0.0002

# Stage 2: Freeze encoder/DP, train acoustics
python scripts/train.py \
  --dataset data/datasets/my_voice \
  --output models/run5_stage2 \
  --checkpoint models/run5_stage1/checkpoint_13000.pth \
  --resume \
  --freeze-encoder \
  --freeze-DP \
  --epochs 45 \
  --batch-size 8 \
  --lr 0.0001
```

**Why this works:**
- **Stage 1**: Text encoder retrains from scratch on your voice (no catastrophic forgetting)
- **Stage 2**: Text encoder locked, acoustic quality improves without losing pronunciation
- **Learning rates**: Lower in Stage 2 because frozen layers provide stability

### Alternative Strategy: Duration Predictor Fine-Tuning Only

**Best for**: Fixing timing/pacing issues without retraining everything

```bash
# Reinitialize and train only Duration Predictor
python scripts/train.py \
  --dataset data/datasets/my_voice \
  --output models/duration_only \
  --reinit-DP \
  --freeze-encoder \
  --freeze-PE \
  --freeze-flow-decoder \
  --freeze-waveform-decoder \
  --epochs 20
```

## How It Works

1. **Parameters are passed to `CoquiFineTuner`** via constructor or `run_full_pipeline()`
2. **Stored as instance variables** in the finetuner object
3. **Injected into `config.json`** in the `model_args` section during `create_config()`
4. **Read by Coqui VITS model** when `setup_model()` is called
5. **Applied during model initialization** - frozen layers have `requires_grad=False`

## Generated Config Structure

The layer control parameters are added to the generated `config.json`:

```json
{
  "model": "vits",
  "model_args": {
    "num_chars": 179,
    "hidden_channels": 192,
    ...
    "freeze_encoder": false,
    "freeze_DP": false,
    "freeze_PE": false,
    "freeze_flow_decoder": false,
    "freeze_waveform_decoder": false,
    "reinit_DP": false,
    "reinit_text_encoder": false
  }
}
```

## Verification

To verify that freezing is working:

1. Check the training logs for frozen parameter messages
2. Monitor GPU memory usage (frozen models use less memory)
3. Check gradient statistics in TensorBoard
4. Verify layer parameters don't change between checkpoints

```bash
# Monitor training
tensorboard --logdir models/finetuned
```

## Troubleshooting

### Issue: Parameters not being frozen
- **Solution**: Verify the parameters appear in the generated `config.json` under `model_args`
- **Check**: `models/finetuned/config.json`

### Issue: Training fails with frozen layers
- **Solution**: Some layer combinations may be incompatible. Avoid freezing all layers simultaneously.

### Issue: No improvement in voice quality
- **Solution**: Try different freezing strategies. Not all datasets benefit from layer freezing.

## Best Practices

1. **Start with small freezing experiments** (50 epochs) to test strategy effectiveness
2. **Monitor loss curves** - frozen components should stabilize while unfrozen ones decrease
3. **Use Stage 1 for quick adaptation** (decoder only) then Stage 2 for quality
4. **Save checkpoints frequently** during experiments
5. **Document your freezing strategy** for reproducibility

## Default Behavior

All parameters default to `False`, so existing code continues to work unchanged:

```python
# This still works - no freezing applied
finetuner = CoquiFineTuner(
    dataset_path="data/datasets/my_voice",
    output_dir="models/finetuned"
)
finetuner.run_full_pipeline()
```

## References

- Coqui TTS Documentation: https://github.com/coqui-ai/TTS
- VITS Paper: https://arxiv.org/abs/2106.06103
- Two-Stage Training: Common practice in transfer learning
