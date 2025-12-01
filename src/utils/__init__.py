"""Utility functions"""

from .audio_verification import (
    detect_trailing_silence,
    verify_audio_ends_with_silence,
    verify_dataset_silence
)

__all__ = [
    "detect_trailing_silence",
    "verify_audio_ends_with_silence",
    "verify_dataset_silence",
]

