
import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig
from TTS.config.shared_configs import BaseDatasetConfig
torch.serialization.add_safe_globals([XttsConfig, XttsAudioConfig, BaseDatasetConfig])
from TTS.tts.models import xtts
if hasattr(xtts, "XttsArgs"):
    torch.serialization.add_safe_globals([xtts.XttsArgs])
from TTS.api import TTS

# Path to a sample wav from your dataset
voice_sample = "tts_dataset/wavs/audio_00008.wav"
output_path = "my_voice_output.wav"
text = "This is a demo of instant voice cloning using XTTS zero-shot mode."

# Load XTTS model
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=True, gpu=True)

# Synthesize speech
tts.tts_to_file(
    text=text,
    speaker_wav=voice_sample,
    language="en",
    file_path=output_path
)

print(f"Done! Output saved to {output_path}")