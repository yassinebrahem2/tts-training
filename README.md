# TTS Training and Inference Pipeline

A complete pipeline for training text-to-speech datasets, voice extraction, and forced alignment—now built around CUDA-accelerated WhisperX.

## Project Structure

```
tts/
├── src/                      # Core modules (use these!)
│   ├── pipeline/            # Dataset preparation & processing
│   ├── inference/           # Voice cloning & sampling
│   ├── training/            # Model fine-tuning
│   └── utils/               # Audio verification & metadata tools
│
├── scripts/                  # Runnable scripts
│   ├── prepare_dataset.py   # ⭐ Main: Prepare dataset from audio
│   ├── verify_silence.py    # ⭐ Main: Verify dataset quality
│   ├── train.py             # Train/fine-tune models
│   ├── clone_voice.py       # Voice cloning
│   ├── sample_voices.py     # Test voice samples
│   ├── tools/               # Utility scripts
│   │   ├── audio_cleaner.py
│   │   ├── fix_metadata.py
│   │   ├── coqui_finetune.py
│   │   └── test_tts_model.py
│   ├── debug/               # Debug & analysis scripts
│   └── old/                 # Deprecated/archived scripts
│
├── configs/                 # Configuration files
│   ├── dataset.json         # Dataset preparation config
│   └── training.json        # Training config
│
├── data/                    # Data directory
│   ├── raw/                 # Raw audio files
│   ├── datasets/            # Prepared datasets
│   └── samples/             # Voice samples
│
├── models/                  # Trained models
│   ├── pretrained/          # Base models
│   └── finetuned/           # Fine-tuned models
│
├── outputs/                 # Generated outputs
│   ├── audio/               # Generated audio
│   └── logs/                # Training logs
│
└── docs/                    # Documentation
    ├── PROJECT_CONTEXT.md
    └── CONVERSATION_LOG.md
```

## Installation

**1. Clone the repo and create virtual environment in your project root:**

```bash
python -m venv venv
venv\Scripts\activate
```

**2. Install CUDA-enabled PyTorch (for NVIDIA GPUs, with CUDA 11.8):**

```bash
pip install torch==2.7.1+cu118 torchaudio==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118
```

**3. Install WhisperX, avoiding pip resolving torch (which may install only CPU):**

```bash
pip install whisperx --no-deps
```

**4. (Optional) Install yt-dlp if you want to download audio from YouTube:**

```bash
pip install yt-dlp
```

## Usage

### Quick Start - Full Pipeline (Recommended)

**Use `main.py` for the complete automated workflow:**

```bash
python main.py
```

This will:
1. Download audio from YouTube (if not already downloaded)
2. Prepare dataset with word-boundary alignment (if not already prepared)
3. **Automatically verify silence** in all audio segments
4. **Ask to remove failed segments** (improves training quality)
5. Train/fine-tune the model (with checkpoint resume support)

**Configuration:**
- Edit `configs/pipeline.json` - YouTube URLs (multiple supported), paths, auto-resume settings
- Edit `configs/dataset.json` - Dataset preparation parameters  
- Edit `configs/training.json` - Training hyperparameters

**Multi-video support:**
The pipeline can download and process multiple videos in one run. Each video is downloaded with its original name, processed separately, and all segments are merged into a single training dataset.

**Command-line options:**
```bash
python main.py --url "https://youtube.com/watch?v=..."  # Override with single YouTube URL
python main.py --urls "URL1" "URL2" "URL3"            # Override with multiple YouTube URLs
python main.py --skip-download                          # Skip download step
python main.py --skip-prepare                          # Skip dataset prep
python main.py --skip-train                            # Prepare only, no training
```

**Resume training after interruption:**
```bash
python main.py --skip-download --skip-prepare
```
The script will detect existing checkpoints and ask if you want to resume.

**For detailed documentation, see `docs/MAIN_PIPELINE_GUIDE.md`**

### Manual Workflow (Advanced)

If you prefer running each step individually:

1. **Download Audio**
   ```python
   # Single video
   from src.pipeline.download import download_youtube_audio
   download_youtube_audio("https://youtube.com/watch?v=...", "data/raw/audio.wav")
   
   # Multiple videos
   from src.pipeline.download import download_multiple_youtube_audios
   urls = ["https://youtu.be/VIDEO1", "https://youtu.be/VIDEO2"]
   audio_files = download_multiple_youtube_audios(urls, "data/raw")
   ```

2. **Prepare Dataset**
   ```bash
   python scripts/prepare_dataset.py --audio-file data/raw/downloaded_audio.wav --output-dir data/datasets/my_dataset
   ```

3. **Verify Dataset Quality**
   ```bash
   python scripts/verify_silence.py
   ```

4. **Train Model**
   ```bash
   # Fresh training
   python scripts/train.py --dataset data/datasets/my_dataset --output models/finetuned
   
   # Resume from checkpoint
   python scripts/train.py --dataset data/datasets/my_dataset --output models/finetuned --resume
   ```

5. **Clone Voice**
   ```bash
   python scripts/clone_voice.py
   ```

### Quick Start - Main Workflow

1. **Prepare Dataset** (from audio file)
   ```bash
   python scripts/prepare_dataset.py --audio-file data/raw/downloaded_audio.wav --output-dir data/datasets/my_dataset
   ```

2. **Verify Dataset Quality**
   ```bash
   python scripts/verify_silence.py
   ```

3. **Train/Fine-tune Model**
   ```bash
   python scripts/train.py
   ```

4. **Clone Voice**
   ```bash
   python scripts/clone_voice.py
   ```

### Technical Details

- All pipeline, dataset, and verification scripts use **WhisperX + CUDA** by default
- You do NOT need to install Coqui TTS, thinc, or spacy—these will break CUDA/NVIDIA builds as of November 2025
- To verify your GPU setup:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

**Expected output:**
```
✓ CUDA available: NVIDIA GeForce RTX 4050 Laptop GPU
✓ Using device: CUDA (compute_type: float16)
```

### Configuration

All main config is managed in `configs/dataset.json`. Device and compute_type are auto-detected; expect to see logs such as:

```
✓ CUDA available: NVIDIA GeForce RTX 4050 Laptop GPU
✓ Using device: CUDA (compute_type: float16)
```

### Troubleshooting

- If WhisperX installs CPU-only torch, uninstall torch/torchaudio/torchvision and reinstall with the CUDA 11.8 or appropriate CUDA pip index.
- NEVER install Coqui TTS or any old thinc/spacy if you only need extraction/alignment. These have hard numpy/torch requirements.
- If CUDA is not detected, ensure your NVIDIA drivers and official CUDA runtime/toolkit are up to date.
- Always check device printout at the top of every CLI run; if it says cpu, CUDA may not be installed/activated correctly.

## Features and Goals
- CUDA-accelerated forced alignment and word-level extraction
- No mid-word cuts, no data overlap, modular word boundaries
- Auto device/compute_type selection (with explicit report in logs)
- YAML/JSON config for easy reproducibility

For more context, see `docs/PROJECT_CONTEXT.md` and `docs/CONVERSATION_LOG.md`.

