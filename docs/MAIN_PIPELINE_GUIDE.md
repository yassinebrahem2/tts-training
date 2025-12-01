# Main Pipeline Guide

## Overview

`main.py` is the complete automated TTS training pipeline that orchestrates:
1. **Download** - YouTube audio download
2. **Prepare** - Dataset preparation with word-boundary alignment
3. **Train** - Model fine-tuning with checkpoint resume support

## Quick Start

### Multi-Video Processing

The pipeline supports downloading and processing multiple YouTube videos in a single run. Each video:
- Is downloaded with its original YouTube title as the filename
- Is processed separately through transcription and segmentation
- Has its segments merged into a single combined dataset
- All segments are numbered sequentially across all videos

Simply add multiple URLs to the `youtube_urls` array in `configs/pipeline.json` or use the `--urls` flag.

### First Time Training

```bash
# 1. Configure your settings
# Edit configs/pipeline.json - Set your YouTube URL
# Edit configs/dataset.json - Adjust dataset parameters (optional)
# Edit configs/training.json - Adjust training hyperparameters (optional)

# 2. Run the full pipeline
python main.py
```

The script will:
- Ask before downloading if file exists
- Ask before reprocessing if dataset exists
- **Automatically verify silence** in all audio segments after preparation
- **Ask to remove failed segments** (improves training quality)
- Auto-detect checkpoints and ask if you want to resume

### Resume Training After Interruption

```bash
python main.py --skip-download --skip-prepare
```

The script will detect existing checkpoints and ask if you want to resume. If you resume:
- **Epoch tracking is automatic** - If you trained 100/1000 epochs and stop, resuming will continue from epoch 100 to 1000 (not start over)
- Uses the **second-to-last checkpoint** (safer, as the last one might be corrupt from interruption)

## Configuration Files

### `configs/pipeline.json` - Pipeline Settings
```json
{
  "youtube_urls": [
    "https://youtu.be/VIDEO_ID_1",
    "https://youtu.be/VIDEO_ID_2"
  ],
  "raw_audio_dir": "data/raw",
  "dataset_path": "data/datasets/my_dataset",
  "output_model_dir": "models/finetuned",
  "auto_resume_training": false
}
```

- `youtube_urls` - Array of YouTube video URLs (can override with `--url` or `--urls` flags)
- `raw_audio_dir` - Directory where downloaded audio files are stored (each video keeps its original name)
- `auto_resume_training` - If true, automatically resume from checkpoint without asking

### `configs/dataset.json` - Dataset Preparation
```json
{
  "transcription_engine": "whisperx",
  "whisper_model_size": "base",
  "demo_mode": false,
  "demo_length_minutes": 10,
  "min_phrase_length_ms": 1500,
  "max_phrase_length_ms": 12000,
  "min_pause_for_split_sec": 0.3,
  "start_padding_ms": 50,
  "end_padding_ms": 50,
  "silence_thresh_db": -60,
  "min_silence_len_ms": 20,
  "whisperx": {
    "alignment_mode": "word",
    "language": "en",
    "compute_type": "auto"
  }
}
```

**Text Normalization**:
- Raw transcriptions from WhisperX are normalized using NVIDIA NeMo
- Expands abbreviations, numbers, dates, currency, etc. into spoken form
- NeMo normalizer is initialized once at module level (expensive operation)
- Batch normalization is used for efficiency during dataset preparation

### `configs/training.json` - Training Hyperparameters
```json
{
  "pretrained_model": "tts_models/en/ljspeech/vits",
  "batch_size": 32,
  "num_epochs": 1000,
  "learning_rate": 0.00001,
  "gpu_id": 0,
  "preprocess_audio": true
}
```

**Note**: The actual VITS config created during training includes additional settings:
- `lr_gen`: Generator learning rate (default: 0.0002)
- `lr_disc`: Discriminator learning rate (default: 0.0002)
- These are displayed during config review and can be edited before training starts

## Command-Line Options

```bash
python main.py [OPTIONS]

Options:
  --url URL              Override single YouTube URL from config
  --urls URL1 URL2 ...   Override with multiple YouTube URLs from config
  --skip-download        Skip YouTube download step
  --skip-prepare         Skip dataset preparation step
  --skip-train           Skip training (prepare only)
```

## Common Workflows

### Only Download and Prepare (No Training)
```bash
python main.py --skip-train
```

### Only Train (Dataset Already Prepared)
```bash
python main.py --skip-download --skip-prepare
```

### Use Different YouTube URL
```bash
# Single video
python main.py --url "https://www.youtube.com/watch?v=NEW_VIDEO_ID"

# Multiple videos
python main.py --urls "https://youtu.be/VIDEO1" "https://youtu.be/VIDEO2" "https://youtu.be/VIDEO3"
```

### Force Reprocess Everything
```bash
# Delete old data
rm -rf data/raw/*.wav
rm -rf data/datasets/my_dataset

# Run pipeline
python main.py
```

## Checkpoint System

### How Checkpoints Work

1. **Automatic Saving**: During training, checkpoints are saved every `save_step` (default: 1000 steps)
2. **Checkpoint Files**: Saved as `checkpoint_XXXXXX.pth` where XXXXXX is the step number
3. **Safe Resume**: Uses second-to-last checkpoint (last one might be corrupt from interruption)
4. **Epoch Tracking**: TTS framework automatically tracks epochs - if you stop at epoch 100/1000 and resume, it continues to 1000 (not 1100)

### Manual Checkpoint Management

Find checkpoints:
```bash
ls models/finetuned/finetune_custom-*/checkpoint_*.pth
```

Resume from specific checkpoint:
```bash
python scripts/train.py --dataset data/datasets/my_dataset --output models/finetuned --checkpoint models/finetuned/finetune_custom-DATE/checkpoint_500000.pth
```

## Troubleshooting

### "Audio file not found"
Make sure YouTube URL is correct or provide audio file manually in `data/raw/downloaded_audio.wav`

### "Dataset validation failed"
Check that `data/datasets/my_dataset/metadata.csv` and `wavs/` folder exist with valid data

### "No checkpoints found"
Normal for first-time training. If resuming, check `models/finetuned/` directory

### Training stops immediately
- Check GPU memory: `nvidia-smi`
- Reduce `batch_size` in `configs/training.json`
- Check logs in `models/finetuned/finetune_custom-*/trainer_0_log.txt`

### Epoch count resets to 0
This shouldn't happen with `--continue_path`. If it does:
- Verify checkpoint file isn't corrupted
- Check `trainer_0_log.txt` for actual epoch number
- TTS saves epoch count in checkpoint metadata

## Monitoring Training

### TensorBoard
```bash
tensorboard --logdir models/finetuned
```

Open http://localhost:6006 in browser

### GPU Usage
```bash
watch -n 1 nvidia-smi
```

### Training Logs
```bash
tail -f models/finetuned/finetune_custom-*/trainer_0_log.txt
```
