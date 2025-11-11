"""Whisper and WhisperX transcription with word-level timestamps"""

import json
from pathlib import Path


def transcribe_with_whisperx(
    audio_file: str,
    model_size: str = "base",
    language: str = "en",
    alignment_mode: str = "word",
    compute_type: str = "auto",
    save_path: str = None,
    load_if_exists: bool = True
) -> dict:
    """
    Transcribe audio file with WhisperX, getting word-level timestamps with forced alignment.
    
    Args:
        audio_file: Path to audio file
        model_size: Whisper model size (tiny, base, small, medium, large-v1, large-v2, large-v3)
        language: Language code (e.g., "en")
        alignment_mode: Alignment mode ("raw", "segment", "word") - use "word" for best accuracy
        compute_type: Compute type ("int8", "int8_float16", "int16", "float16", "auto")
        save_path: Optional path to save transcription result (JSON format)
        load_if_exists: If True, load saved transcription if it exists instead of re-running
    
    Returns:
        WhisperX transcription result with segments and word timestamps
    """
    # Check if saved transcription exists
    if save_path and load_if_exists:
        save_file = Path(save_path)
        if save_file.exists():
            print(f"✓ Found saved transcription at {save_path}")
            print("  Loading saved result (skipping transcription)...")
            with open(save_file, 'r', encoding='utf-8') as f:
                result = json.load(f)
            segments = result.get("segments", [])
            print(f"✓ Loaded transcription: {len(segments)} segments")
            return result
    
    print(f"\n🤖 Loading WhisperX model ({model_size})...")
    
    try:
        import whisperx
    except ImportError:
        print("❌ ERROR: whisperx not installed!")
        print("   Install with: pip install whisperx")
        raise
    
    # Detect device
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
    except ImportError:
        device = "cpu"
    
    # Auto-select compute_type for GPU
    if compute_type == "auto":
        if device == "cuda":
            compute_type = "float16"  # Use float16 for GPU (faster, less memory)
        else:
            compute_type = "int8"  # Use int8 for CPU
    
    print(f"✓ Using device: {device.upper()} (compute_type: {compute_type})")
    
    # Load Whisper model
    model = whisperx.load_model(model_size, device=device, compute_type=compute_type)
    print(f"✓ Whisper model loaded")
    
    # Transcribe audio
    print("\n🎯 Transcribing audio...")
    audio = whisperx.load_audio(audio_file)
    result = model.transcribe(audio, language=language)
    
    print(f"✓ Transcription complete! Found {len(result['segments'])} segments")
    
    # Align for word-level timestamps
    print("\n🔗 Running forced alignment for precise word boundaries...")
    try:
        model_a, metadata = whisperx.load_align_model(language_code=language, device=device)
        result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
        print(f"✓ Alignment complete! Mode: {alignment_mode}")
    except Exception as e:
        print(f"⚠️  Warning: Alignment failed: {e}")
        print("   Using unaligned timestamps...")
    
    # Save transcription if save_path is provided
    if save_path:
        save_file = Path(save_path)
        save_file.parent.mkdir(parents=True, exist_ok=True)
        with open(save_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        print(f"💾 Saved transcription to {save_path}")
    
    return result


def transcribe_with_whisper(
    audio_file: str,
    model_size: str = "base",
    language: str = "en",
    device: str = None,
    save_path: str = None,
    load_if_exists: bool = True
) -> dict:
    """
    Transcribe audio file with Whisper, getting word-level timestamps.
    
    Args:
        audio_file: Path to audio file
        model_size: Whisper model size (tiny, base, small, medium, large)
        language: Language code (e.g., "en")
        device: Device to use ("cuda" or "cpu"), auto-detect if None
        save_path: Optional path to save transcription result (JSON format)
        load_if_exists: If True, load saved transcription if it exists instead of re-running
    
    Returns:
        Whisper transcription result with segments and word timestamps
    """
    # Check if saved transcription exists
    if save_path and load_if_exists:
        save_file = Path(save_path)
        if save_file.exists():
            print(f"✓ Found saved transcription at {save_path}")
            print("  Loading saved result (skipping transcription)...")
            with open(save_file, 'r', encoding='utf-8') as f:
                result = json.load(f)
            segments = result.get("segments", [])
            print(f"✓ Loaded transcription: {len(segments)} segments")
            return result
    
    print(f"\n🤖 Loading Whisper model ({model_size})...")
    
    try:
        import whisper
    except ImportError:
        print("❌ ERROR: openai-whisper not installed!")
        print("   Install with: pip install openai-whisper")
        raise
    
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    
    try:
        model = whisper.load_model(model_size, device=device)
        print(f"✓ Whisper model loaded on {device.upper()}")
    except Exception as e:
        print(f"⚠️  Error loading on {device}: {e}")
        if device == "cuda":
            print("Falling back to CPU...")
            model = whisper.load_model(model_size, device="cpu")
            print("✓ Whisper model loaded on CPU")
        else:
            raise
    
    # Transcribe with word-level timestamps
    print("\n🎯 Transcribing with word-level timestamps...")
    print("   This gives us precise word boundaries (no mid-word cuts!)")
    print("   This may take a few minutes...")
    
    result = model.transcribe(
        audio_file,
        language=language,
        word_timestamps=True,  # Critical: Get word boundaries!
        verbose=False
    )
    
    segments = result["segments"]
    print(f"✓ Transcription complete! Found {len(segments)} segments")
    
    # Save transcription if save_path is provided
    if save_path:
        save_file = Path(save_path)
        save_file.parent.mkdir(parents=True, exist_ok=True)
        with open(save_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        print(f"💾 Saved transcription to {save_path}")
    
    return result

