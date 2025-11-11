"""Utility functions"""

from .metadata import fix_metadata_format
from .audio_verification import (
    detect_trailing_silence,
    verify_audio_ends_with_silence,
    verify_dataset_silence
)

__all__ = [
    "fix_metadata_format",
    "detect_trailing_silence",
    "verify_audio_ends_with_silence",
    "verify_dataset_silence",
]

