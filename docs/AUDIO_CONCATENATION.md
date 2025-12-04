# Audio Concatenation Feature - Documentation

## Overview

This feature extends the TTS training pipeline to support two audio source types:
1. **YouTube videos** (existing functionality)
2. **Pre-downloaded audio files** (new functionality)

The pre-downloaded files workflow allows you to use a folder of audio files (e.g., 600+ MP3 files) by concatenating them into larger chunks before feeding them into the existing preprocessing pipeline.

## How It Works

### YouTube Workflow (Existing)
```
YouTube URLs → Download → Preprocess → Dataset
```

### Pre-downloaded Files Workflow (New)
```
Audio Files → Concatenate into Chunks → Preprocess → Dataset
```

The concatenation step groups multiple small audio files into larger chunks (e.g., 1-hour files), inserting configurable silence between each file. These chunks are then processed exactly like YouTube downloads.

## Configuration

### 1. Pipeline Configuration (`configs/pipeline.json`)

Add the `audio_source` field:

```json
{
  "audio_source": "youtube",  // or "files"
  "youtube_urls": [...],
  "raw_audio_dir": "data/raw",
  "dataset_path": "data/datasets/my_dataset",
  "output_model_dir": "models/finetuned",
  "auto_resume_training": false
}
```

**Options:**
- `"youtube"`: Use YouTube download workflow
- `"files"`: Use pre-downloaded files concatenation workflow

### 2. Dataset Configuration (`configs/dataset.json`)

Add the `audio_concatenation` section:

```json
{
  // ... existing settings ...
  
  "audio_concatenation": {
    "enabled": false,
    "input_dir": "data/raw/matthew_dataset",
    "file_pattern": "*.mp3",
    "target_chunk_duration_minutes": 60,
    "silence_between_files_ms": 500,
    "sort_order": "filename",
    "temp_output_dir": "data/raw/concatenated",
    "cleanup_temp_files": false,
    "max_files_per_chunk": null
  }
}
```

**Parameters:**

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `enabled` | boolean | Enable concatenation feature | `false` |
| `input_dir` | string | Directory containing audio files | Required |
| `file_pattern` | string | Glob pattern for matching files | `"*.mp3"` |
| `target_chunk_duration_minutes` | integer | Target duration per chunk (minutes) | `60` |
| `silence_between_files_ms` | integer | Silence duration between files (ms) | `500` |
| `sort_order` | string | Sort files by: `"filename"`, `"size"`, `"date"`, `"duration"` | `"filename"` |
| `temp_output_dir` | string | Output directory for concatenated chunks | Required |
| `cleanup_temp_files` | boolean | Delete chunks after pipeline completes | `false` |
| `max_files_per_chunk` | integer/null | Max files per chunk (overrides duration) | `null` |

## Usage

### Interactive Mode

Run the main pipeline without arguments:

```bash
python main.py
```

You'll be prompted to select audio source:
```
SELECT AUDIO SOURCE
======================================================================
1) YouTube videos
2) Pre-downloaded audio files

Select audio source (1 or 2):
```

### Configuration Mode

Set `audio_source` in `configs/pipeline.json`:

```bash
# For YouTube
python main.py

# For pre-downloaded files (with prompt confirmation)
python main.py
```

### Skip Flags

Control which steps to run:

```bash
# Skip concatenation (use existing chunks)
python main.py --skip-concatenate

# Skip concatenation and preparation (train only)
python main.py --skip-concatenate --skip-prepare

# Process everything from scratch
python main.py
```

## Example Workflows

### Example 1: Matthew Voice Dataset (600+ MP3 files)

**Setup:**
1. Place MP3 files in `data/raw/matthew_dataset/`
2. Update `configs/dataset.json`:
   ```json
   "audio_concatenation": {
     "enabled": true,
     "input_dir": "data/raw/matthew_dataset",
     "file_pattern": "*.mp3",
     "target_chunk_duration_minutes": 60,
     "silence_between_files_ms": 500,
     "sort_order": "filename",
     "temp_output_dir": "data/raw/concatenated",
     "cleanup_temp_files": false
   }
   ```
3. Update `configs/pipeline.json`:
   ```json
   "audio_source": "files"
   ```
4. Run: `python main.py`

**What Happens:**
- Scans `data/raw/matthew_dataset/` for `*.mp3` files
- Sorts by filename
- Concatenates files into 60-minute chunks with 500ms silence
- Creates: `data/raw/concatenated/concatenated_chunk_001.wav`, `concatenated_chunk_002.wav`, etc.
- Feeds chunks into existing preprocessing pipeline
- Generates final dataset in `data/datasets/my_dataset/`

### Example 2: Testing with Smaller Chunks

For testing, use shorter chunk durations:

```json
"audio_concatenation": {
  "target_chunk_duration_minutes": 10,  // 10-minute chunks
  "max_files_per_chunk": 50,            // Or limit by file count
  ...
}
```

### Example 3: Different Audio Formats

For WAV files:
```json
"audio_concatenation": {
  "input_dir": "data/raw/my_wavs",
  "file_pattern": "*.wav",
  ...
}
```

For multiple formats:
```json
"file_pattern": "*.{mp3,wav,flac}"  // Note: This may require shell expansion
```

## Directory Structure

```
data/
├── raw/
│   ├── matthew_dataset/          # Input: Pre-downloaded MP3 files
│   │   ├── file_001.mp3
│   │   ├── file_002.mp3
│   │   └── ... (600+ files)
│   └── concatenated/             # Temp: Concatenated chunks
│       ├── concatenated_chunk_001.wav
│       ├── concatenated_chunk_002.wav
│       └── ...
└── datasets/
    └── my_dataset/               # Output: Final training dataset
        ├── metadata.csv
        └── wavs/
            ├── 00001.wav
            ├── 00002.wav
            └── ...
```

## Standalone Usage

The concatenation module can be used independently:

```bash
# Using the module directly
python -m src.pipeline.concatenate \
    --input-dir data/raw/matthew_dataset \
    --output-dir data/raw/concatenated \
    --pattern "*.mp3" \
    --duration 60 \
    --silence 500 \
    --sort filename
```

Or import in your own scripts:

```python
from src.pipeline.concatenate import concatenate_audio_chunks

chunks = concatenate_audio_chunks(
    input_dir="data/raw/matthew_dataset",
    output_dir="data/raw/concatenated",
    file_pattern="*.mp3",
    target_duration_minutes=60,
    silence_duration_ms=500,
    sort_order="filename"
)
```

## Testing

Test the concatenation module:

```bash
python scripts/test_concatenation.py
```

This runs validation tests and optionally creates test chunks.

## Troubleshooting

### "No files matching pattern found"
- Check `input_dir` path is correct
- Verify `file_pattern` matches your files
- Ensure files are readable

### "Failed to load audio file"
- Corrupted audio files are skipped with warnings
- Check file formats are supported (MP3, WAV, FLAC, etc.)
- Install required codecs: `pip install pydub ffmpeg-python`

### "Config validation failed"
- Ensure all required fields are present in `dataset.json`
- Check `input_dir` exists
- Verify numeric parameters are positive

### Memory Issues with Large Files
- Reduce `target_chunk_duration_minutes`
- Use `max_files_per_chunk` to limit chunk size
- Process in batches

## Performance Considerations

### Concatenation Speed
- **Filename sort**: Fastest
- **Size/Date sort**: Fast (filesystem metadata)
- **Duration sort**: Slower (requires loading each file)

### Chunk Duration Recommendations
- **Short files (< 1 min each)**: 60-120 minute chunks
- **Medium files (1-5 min each)**: 30-60 minute chunks
- **Long files (> 5 min each)**: Consider using directly without concatenation

### Storage
- Temporary chunks are WAV format (uncompressed)
- Set `cleanup_temp_files: true` to save space after processing
- Keep `cleanup_temp_files: false` during development for faster iteration

## Integration with Existing Pipeline

The concatenation step integrates seamlessly:

1. **Before preprocessing**: Chunks are created first
2. **During preprocessing**: Chunks are processed like any audio file
3. **After preprocessing**: Optional cleanup of temporary chunks

The rest of the pipeline (transcription, dataset creation, training) remains unchanged.

## Advanced Features

### Custom Sort Orders

Implement custom sorting by modifying `get_audio_files()` in `src/pipeline/concatenate.py`:

```python
# Sort by duration (existing)
files.sort(key=lambda p: get_duration(p))

# Sort by numeric prefix in filename
files.sort(key=lambda p: int(p.stem.split('_')[0]))

# Sort by filesize
files.sort(key=lambda p: p.stat().st_size)
```

### Silence Detection

The module uses pydub for audio processing. You can customize silence insertion:

```python
from pydub import AudioSegment

# Create custom silence (fade in/out)
silence = AudioSegment.silent(duration=500)
silence = silence.fade_in(100).fade_out(100)
```

### Batch Processing

Process multiple input directories:

```python
input_dirs = [
    "data/raw/speaker1",
    "data/raw/speaker2"
]

for input_dir in input_dirs:
    concatenate_audio_chunks(
        input_dir=input_dir,
        output_dir=f"data/raw/concatenated/{Path(input_dir).name}",
        ...
    )
```

## Dependencies

The concatenation feature requires:
- `pydub`: Audio processing
- `ffmpeg`: Audio codec support

Install with:
```bash
pip install pydub
# Also ensure ffmpeg is installed on your system
```

## Future Enhancements

Possible improvements:
- [ ] Parallel processing for faster concatenation
- [ ] Automatic silence detection at file boundaries
- [ ] Support for metadata preservation
- [ ] Audio quality analysis and filtering
- [ ] Resume interrupted concatenation
- [ ] Progress bars for long operations

## API Reference

### `concatenate_audio_chunks()`

Main concatenation function.

**Parameters:**
- `input_dir` (str): Input directory path
- `output_dir` (str): Output directory path
- `file_pattern` (str): Glob pattern for files
- `target_duration_minutes` (int): Target chunk duration
- `silence_duration_ms` (int): Silence between files
- `sort_order` (str): Sort method
- `max_files_per_chunk` (int|None): Max files per chunk
- `chunk_prefix` (str): Output filename prefix

**Returns:** List[str] - Paths to created chunks

### `validate_concatenation_config()`

Validates configuration dictionary.

**Parameters:**
- `config` (dict): Configuration to validate

**Returns:** bool - True if valid

### `cleanup_concatenated_files()`

Removes temporary concatenated chunks.

**Parameters:**
- `output_dir` (str): Directory containing chunks
- `chunk_prefix` (str): Chunk filename prefix

**Returns:** None

### `get_audio_files()`

Discovers and sorts audio files.

**Parameters:**
- `input_dir` (str): Directory to search
- `file_pattern` (str): Glob pattern
- `sort_order` (str): Sort method

**Returns:** List[Path] - Sorted file paths

## Support

For issues or questions:
1. Check troubleshooting section above
2. Review configuration files
3. Run test suite: `python scripts/test_concatenation.py`
4. Check logs for detailed error messages
