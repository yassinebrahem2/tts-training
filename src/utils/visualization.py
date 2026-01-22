from pathlib import Path
from typing import List, Optional
import random
import logging


def generate_waveform_images(
    file_paths: List[str],
    out_dir: Path,
    sample_count: int = 10,
    sr: int = 22050,
    dpi: int = 100,
    seed: Optional[int] = None
) -> List[Path]:
    """Generate waveform PNGs for randomly selected audio files.

    - Lazy-loads heavy dependencies (`librosa`, `matplotlib`, `numpy`) so the
      caller doesn't pay import cost unless this function is used.
    - Returns list of saved image paths.
    """
    if seed is not None:
        random.seed(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    files = list(file_paths)
    count = min(sample_count, len(files))
    if count <= 0:
        logging.warning("No files to generate waveforms for")
        return []

    sampled = random.sample(files, count)
    saved_paths: List[Path] = []

    # Lazy imports
    try:
        import librosa
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        logging.exception("Could not import plotting libraries: %s", e)
        return []

    for idx, p in enumerate(sampled):
        try:
            y, _ = librosa.load(p, sr=sr, mono=True)
            duration = len(y) / sr if sr > 0 else len(y)
            times = np.linspace(0, duration, num=len(y)) if len(y) > 0 else np.array([])

            fig = plt.figure(figsize=(10, 2.5), dpi=dpi)
            if len(times) > 0:
                plt.fill_between(times, y, color="#4C72B0")
            plt.xlim(0, duration)
            plt.xlabel("")
            plt.ylabel("")
            plt.title(Path(p).name)
            plt.tight_layout()

            out_path = out_dir / f"waveform_{idx:03d}_{Path(p).stem}.png"
            fig.savefig(out_path)
            plt.close(fig)

            saved_paths.append(out_path)
        except Exception:
            logging.exception("Failed to generate waveform for %s", p)
            continue

    return saved_paths
