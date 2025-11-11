"""Voice cloning using XTTS zero-shot mode"""

from pathlib import Path
from TTS.api import TTS


def clone_voice(
    text: str,
    speaker_wav: str,
    output_path: str = "outputs/audio/cloned_voice.wav",
    language: str = "en",
    model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"
) -> str:
    """
    Clone a voice using XTTS zero-shot voice cloning.
    
    Args:
        text: Text to synthesize
        speaker_wav: Path to speaker voice sample
        output_path: Path to save output audio
        language: Language code (e.g., "en")
        model_name: XTTS model name
    
    Returns:
        Path to generated audio file
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    print("Loading XTTS model...")
    tts = TTS(model_name=model_name, progress_bar=True, gpu=True)
    
    print("Generating speech with cloned voice...")
    tts.tts_to_file(
        text=text.strip(),
        speaker_wav=speaker_wav,
        language=language,
        file_path=str(output_file)
    )
    
    print(f"✅ Done! Output saved to: {output_file}")
    return str(output_file)

