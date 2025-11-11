# Migration Guide - Old Structure to New Structure

This document explains the changes made during the repository restructuring.

## Directory Mapping

### Old → New Structure

| Old Location | New Location | Notes |
|-------------|--------------|-------|
| `tts_dataset/` | `data/datasets/my_dataset/` | Your prepared dataset |
| `voice_samples/` | `data/samples/all/` | All voice samples |
| `best_voice_samples/` | `data/samples/best/` | Curated best voices |
| `finetuned_model/` | `models/finetuned/` | Trained model outputs |
| `downloaded_audio.wav` | `data/raw/downloaded_audio.wav` | Raw downloads |
| `my_voice_output.wav` | `outputs/audio/my_voice_output.wav` | Generated outputs |

## Script Mapping

### Old Scripts → New Scripts

| Old Script | New Script | Purpose |
|-----------|-----------|---------|
| `complete_tts_pipeline.py` | `scripts/prepare_dataset.py` | Dataset preparation from YouTube |
| `coqui_finetune.py` | `scripts/train.py` | Train/fine-tune models |
| `test_tts_model.py` | `scripts/test.py` | Test trained models |
| `insta_clone.py` / `use_my_voice.py` | `scripts/clone_voice.py` | Voice cloning with XTTS |
| `voice_sampler_all.py` / `voice_sampler_best.py` | `scripts/sample_voices.py` | Sample voices from pretrained models |
| `fix_metadata.py` | `src/utils/metadata.py` (function: `fix_metadata_format`) | Metadata utilities |

## Usage Examples

### Before (Old Scripts)

```bash
# Dataset preparation
python complete_tts_pipeline.py

# Training
python coqui_finetune.py --dataset tts_dataset --output finetuned_model

# Testing
python test_tts_model.py

# Voice cloning
python use_my_voice.py
```

### After (New Scripts)

```bash
# Dataset preparation
python scripts/prepare_dataset.py --youtube-url "YOUR_URL"

# Training
python scripts/train.py --dataset data/datasets/my_dataset --output models/finetuned

# Testing
python scripts/test.py --model-dir models/finetuned

# Voice cloning
python scripts/clone_voice.py --text "Your text" --speaker-wav data/datasets/my_dataset/wavs/audio_00000.wav
```

## Key Improvements

1. **Modular Code**: Code is now organized into logical modules (`src/pipeline/`, `src/training/`, `src/inference/`)
2. **Clear Separation**: Data, models, outputs, and source code are clearly separated
3. **Configuration Files**: JSON configs in `configs/` for easy customization
4. **Better CLI**: All scripts use argparse for better command-line interface
5. **Consistent Naming**: All scripts follow naming conventions
6. **Gitignore**: Properly configured to ignore data, models, and outputs

## Backwards Compatibility

The old scripts are still in the repository but are deprecated. They will be removed in a future version. Please migrate to the new scripts.

## Questions?

If you encounter any issues or need help migrating, please check the main `README.md` or create an issue.

