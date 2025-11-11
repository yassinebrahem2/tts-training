# Project Context & Conventions

This document captures key decisions, conventions, and context about this TTS project to help AI assistants (and future developers) quickly understand the codebase.

## 🚀 CUDA WhisperX Is Now Standard

**All dataset extraction and QA is now done with WhisperX and NVIDIA CUDA by default.**

- The only supported forced-alignment flow is using WhisperX+CUDA with PyTorch 2.7.1+cu118 and torchaudio 2.7.1+cu118 (torch 2.8.0 is CPU-only as of Nov 2025).
- Python venvs should never include Coqui TTS, thinc, or spacy, as they have hard version requirements on numpy/torch that break WhisperX workflows.
- Device is auto-detected (cuda/cpu) in the pipeline, and logs always report the device and compute_type (float16 for cuda, int8 for cpu, unless overridden in config).
- All preprocessing scripts and CLI entry points expose these options and print out the effective device and compute type at runtime for total transparency.

## CUDA Installation Summary

1. Create your virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```
2. Install only CUDA-enabled PyTorch:

```bash
pip install torch==2.7.1+cu118 torchaudio==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118
```

3. Install WhisperX with --no-deps (to prevent it from pulling CPU-only torch 2.8):

```bash
pip install whisperx --no-deps
```

4. Test GPU:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

5. Configure `configs/dataset.json` as needed.

## Supported Workflow
- Data extraction, alignment, and QA: WhisperX+CUDA flow only
- No mid-word cuts, perfect boundaries, all CUDA ops logged

## What to do if you need CPU-only or fall back
- Use Whisper fallback in config (rare)
- All compute_type/device detections will still show in logs for debugging

## FAQ additions
- Why not use Coqui TTS? Coqui depends on numpy 1.22, torch <2, and thinc/spacy, all of which are incompatible with WhisperX+CUDA modern workflow.
- Is PyTorch 2.8+cu118 available? Not as of Nov 2025; use 2.7.1+cu118.

## All scripts, code, and documentation have been upgraded and refactored to reflect these best practices as of November 2025.

## 📋 Core Principles

### Code Organization
- **Modular Design**: All code must be modular with clear separation of concerns
- **Separation of Concerns**: Each module/function has a single, well-defined responsibility
- **Reusability**: Utility functions should be reusable across different parts of the project
- **Conventions**: Follow Python conventions and project-specific patterns consistently

### Project Structure
```
tts/
├── src/                      # Source code (modular, reusable)
│   ├── pipeline/            # Data preparation pipeline
│   ├── training/            # Model training utilities
│   ├── inference/           # Model inference and testing
│   └── utils/               # Reusable utility functions
├── scripts/                  # Executable CLI scripts
│   ├── prepare_dataset.py   # Main: Prepare dataset
│   ├── verify_silence.py    # Main: Verify dataset quality
│   ├── train.py             # Train/fine-tune models
│   ├── clone_voice.py       # Voice cloning
│   ├── sample_voices.py     # Test voice samples
│   ├── tools/               # Utility scripts
│   ├── debug/               # Debug & analysis scripts
│   └── old/                 # Deprecated/archived scripts
├── configs/                  # Configuration files (JSON)
│   ├── pipeline.json        # Pipeline orchestration settings
│   ├── dataset.json         # Dataset preparation config
│   └── training.json        # Training hyperparameters
├── data/                    # Data directories
│   ├── raw/                # Raw audio files
│   └── datasets/           # Processed datasets
├── models/                  # Model checkpoints
│   ├── pretrained/         # Base models
│   └── finetuned/          # Fine-tuned models
├── outputs/                 # Generated outputs
├── docs/                    # Documentation
│   ├── PROJECT_CONTEXT.md
│   ├── CONVERSATION_LOG.md
│   └── MAIN_PIPELINE_GUIDE.md
└── main.py                  # Main pipeline orchestrator
```

## 🔧 Key Implementation Details

### Data Preparation Pipeline

**Purpose**: Prepare TTS training datasets from audio sources (YouTube or files)

**Key Features**:
- Uses Whisper for transcription with word-level timestamps
- **Word-boundary cuts only**: Never cuts mid-word (critical for quality)
- **Zero overlap**: Chunks don't overlap to avoid data leakage
- **Silence detection**: Extends chunks into trailing silence (up to 200ms) to prevent abrupt cutoffs
- Creates `metadata.csv` with format: `filename|transcription`

**Files**:
- `scripts/prepare_dataset.py` - CLI entry point
- `src/pipeline/dataset.py` - Core dataset preparation logic
- `src/pipeline/transcription.py` - Whisper transcription
- `src/pipeline/download.py` - YouTube audio download

**Silence Detection Algorithm (2025-01-XX, Final Policy):**
- On phrase/word cut, always push the chunk endpoint forward by a constant (default 200ms) to compensate for Whisper ending early (but never cut into next word).
- Search further, up to `max_end_padding_ms` (default: 300ms) beyond the pushed boundary, for trailing silence.
- Run trailing silence detection **backwards** from the end of this extended region: if you find ≥50ms of confirmed silence at the end, the chunk ends there.
- If no sufficient silence is found, end the chunk at the first (pushed-forward) position after the last word.
- All code is modular and separation of concerns maintained (pipeline, utils, verification, scripts).
- All audio files that do not end with trailing silence are moved to `failed_silence_review` and excluded from model training by default, but can be manually reviewed/overridden.
- All silence detection/verification is shared: the same logic is used both during chunk creation and during QA.

**Punctuation Priority Segmentation (2025-11-11):**
- **Priority 3 (Strong)**: Period (.), exclamation (!), question mark (?) - Always split at these when min length met
- **Priority 2 (Medium)**: Semicolon (;), colon (:) - Split only if no period within next 5 words
- **Priority 1 (Weak)**: Comma (,) - Split only when at 75%+ of max length (fallback)
- **Priority 0**: No punctuation - Continue building phrase
- **Backtracking**: When hitting max length, backtrack to last period if available
- **Result**: More natural sentence-based segments instead of arbitrary comma splits

> See `docs/CONVERSATION_LOG.md` for recent discovery notes and precise QA criteria.

**Configuration** (`configs/dataset.json`):
```json
{
  "transcription_engine": "whisperx",
  "whisper_model_size": "base",
  "min_phrase_length_ms": 1500,
  "max_phrase_length_ms": 12000,
  "silence_thresh_db": -60,
  "min_silence_len_ms": 20,
  "start_padding_ms": 50,
  "end_padding_ms": 50,
  "whisperx": {
    "alignment_mode": "word",
    "language": "en",
    "compute_type": "auto"
  }
}
```

**Metadata Format**:
- 3-column LJSpeech format: `filename|text|text`
- Example: `audio_00009.wav|At 14, I qualified for the junior nationals.|At 14, I qualified for the junior nationals.`

### Audio Verification

**Purpose**: Verify dataset quality, especially trailing silence

**Files**:
- `scripts/verify_silence.py` - CLI script for verification
- `src/utils/audio_verification.py` - Core verification logic

**Usage**:
```bash
python scripts/verify_silence.py --dataset data/datasets/my_dataset
```

### Module Patterns

**Utility Modules** (`src/utils/`):
- Pure functions with clear inputs/outputs
- Reusable across different parts of the project
- Exported via `src/utils/__init__.py` with `__all__`

**Pipeline Modules** (`src/pipeline/`):
- Sequential processing steps
- Each step is independent and testable
- Exported via `src/pipeline/__init__.py`

**Scripts** (`scripts/`):
- CLI entry points that use modular functions
- Handle argument parsing and user interaction
- Import from `src/` modules, not each other

## 🐛 Common Issues & Solutions

### Silence Detection
- **Issue**: `AttributeError: 'AudioSegment' object has no attribute 'detect_silence'`
- **Solution**: Use `pydub.silence.detect_silence()` function, not a method
- **Import**: `from pydub.silence import detect_silence, detect_nonsilent`

### Whisper Timestamp Accuracy
- **Issue**: Whisper base model timestamps can be slightly inaccurate
- **Solution**: Allow 30ms buffer when detecting silence after word end
- **Rationale**: Prevents cutting off words due to timing errors

### Audio Chunks Ending Abruptly
- **Issue**: Some chunks end mid-word sound (e.g., cut off on "career")
- **Solution**: Detect trailing silence and extend chunks into it
- **Implementation**: Scans forward from word end, finds silence, extends up to 200ms

## 📝 Code Style Guidelines

### Function Design
- Single responsibility per function
- Clear docstrings explaining purpose and parameters
- Type hints for all parameters and return values
- Descriptive variable names

### Error Handling
- Use try/except with specific exception types when possible
- Keep fallbacks simple and well-documented
- Don't silently fail - log or report issues

### Imports
- Group imports: stdlib, third-party, local
- Use absolute imports from `src/`
- Export public API via `__init__.py` with `__all__`

### File Organization
- Keep functions focused and modular
- Separate concerns into different files/modules
- Scripts should be thin wrappers around reusable functions

## 🎯 Workflow Patterns

### Adding New Features
1. Create modular functions in appropriate `src/` module
2. Add CLI script in `scripts/` if needed
3. Update relevant `__init__.py` exports
4. Add to this document if it's a significant pattern

### Testing Data Preparation
1. Use `--demo-mode` flag to test on first 10 minutes
2. Run `scripts/verify_silence.py` to check quality
3. Listen to a few chunks manually to verify natural endings

### Debugging
- Check logs for Whisper transcription results
- Use verification scripts to identify problematic chunks
- Listen to audio files to understand actual behavior

## 🔗 Key Dependencies

- `pydub`: Audio processing (use `pydub.silence` functions, not methods!)
- `whisper`: Speech transcription with word-level timestamps
- `yt-dlp`: YouTube audio download
- `coqui-tts`: TTS model training and inference

## 📌 Important Notes

- **Always preserve word boundaries**: Never cut mid-word, even if it means slightly longer chunks
- **Zero overlap**: Critical for training data quality
- **Silence matters**: Chunks should end naturally with silence, not abruptly
- **Config over code**: Prefer config files for tunable parameters
- **Modular over monolithic**: Break down complex operations into reusable functions

## 📝 Conversation Tracking

See `docs/CONVERSATION_LOG.md` for a detailed log of conversations, decisions, and implementations. This helps maintain context across sessions.

## 🚀 Quick Reference

### Main Pipeline (Recommended)
```bash
# Complete automated workflow: download → prepare → verify → train
python main.py

# Resume training after interruption
python main.py --skip-download --skip-prepare

# Use different YouTube URL
python main.py --url "https://youtube.com/watch?v=..."
```

### Individual Steps (Advanced)

#### Prepare Dataset
```bash
python scripts/prepare_dataset.py --audio-file data/raw/audio.wav --demo-mode
```

#### Verify Silence
```bash
python scripts/verify_silence.py --dataset data/datasets/my_dataset --verbose
```

#### Train Model
```bash
python scripts/train.py --dataset data/datasets/my_dataset
```

## 📅 November 2025 Updates

### Main Pipeline Implementation (2025-11-11)
- **New `main.py`**: Complete orchestrated pipeline for download → prepare → verify → train
- **Automated Verification**: Dataset preparation now automatically runs silence verification
- **Smart Cleanup**: Asks user to remove failed segments after verification (with confirmation)
- **Resume Support**: Checkpoint detection with safe resume (uses second-to-last checkpoint)
- **Config Organization**: Separate configs for pipeline, dataset, and training
- **Interactive Prompts**: Always asks before reprocessing, downloading, or removing segments
- **3-Column Metadata**: Updated to LJSpeech format (filename|text|text)

### Codebase Organization (2025-11-11)
- **Cleaned Root**: Moved old/debug scripts to `scripts/old/` and `scripts/debug/`
- **Utility Scripts**: Moved tools to `scripts/tools/` (audio_cleaner, fix_metadata, etc.)
- **Documentation**: Added `MAIN_PIPELINE_GUIDE.md` with complete usage examples
- **Entry Point**: `main.py` is now the recommended entry point for all workflows

### Debug Session: Phrase Split Ambiguity & Silence Gap QA
- **Observation**: Whisper word boundaries can be tightly overlapping but audio contains a real silence, OR reported gap by pydub silence detection can be mid-word, cutting off a word fragment (e.g., silence detected in 'ships').
- **Silence Detection Limitation**: Pydub's amplitude-based detection is insufficient for soft speech, breaths, or certain word-ending consonants. This can cause silence gap detection to fire inside actual words.
- **Debug Approach**: Utility script extracts relevant audio segments using both Whisper and detected gaps, with wide context, for manual listening and analysis.
- **Policy**: All ambiguous or failed silence gaps should be manually inspected. Automated pass rate is not a guarantee of data fitness. Exclude any chunk that does not terminate/start with sufficient *real* silence as judged by listening, not algorithm.

