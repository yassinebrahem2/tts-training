#!/usr/bin/env python3
from pathlib import Path
import sys
import torch
from TTS.utils.synthesizer import Synthesizer

checkpoint = Path('backup/run7/run7-December-09-2025_11+37PM-a3459b7/best_model_24237.pth')
config = Path('backup/run7/run7-December-09-2025_11+37PM-a3459b7/config.json')
output_dir = Path('outputs/checkpoint_test_24237')
output_dir.mkdir(parents=True, exist_ok=True)
phrases = [
    "Where are you going? I'm going to the store. That's amazing!",
    "Beat, boot, bat, bot, but.",
    "Pin, spin, strength, extraordinary rhinoceros.",
    "Sister sold seashells by the seashore.",
    "Ahhhhhhhhhh.",
    "The cat sat on the mat.",
    "I think, therefore I am.",
    "I went to the store and bought extraordinary rhinoceros merchandise.",
    "Butter, going to, pin, spin, tip, pit.",
    "Sister, scissors, system, vision, treasure.",
    "I'm so excited! I'm furious! How wonderful! I'm so sad.",
    "Whatcha gonna do?",
]

def sanitize_filename(s: str, max_len: int = 32) -> str:
    keep = []
    for ch in s.lower():
        if ch.isalnum() or ch in (' ', '-', '_'):
            keep.append(ch)
        else:
            keep.append(' ')
    cleaned = ''.join(keep).strip()
    cleaned = '_'.join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip('_')
    return cleaned or 'phrase'

if not checkpoint.exists():
    print('ERROR: checkpoint not found:', checkpoint)
    sys.exit(2)
if not config.exists():
    print('ERROR: config not found:', config)
    sys.exit(2)

print('Loading checkpoint:', checkpoint)
use_cuda = torch.cuda.is_available()
print('Using CUDA:', use_cuda)
try:
    synth = Synthesizer(tts_checkpoint=str(checkpoint), tts_config_path=str(config), use_cuda=use_cuda)
    print('Generating individual phrase audio...')
    success = 0
    for idx, phrase in enumerate(phrases, start=1):
        fname = f'long_test_{idx:02d}_{sanitize_filename(phrase)}.wav'
        out = output_dir / fname
        try:
            print(f'  [{idx}/{len(phrases)}] Synthesizing -> {out.name}')
            wav = synth.tts(text=phrase)
            synth.save_wav(wav=wav, path=str(out))
            success += 1
        except Exception as e:
            print(f'    ✗ Failed to synthesize phrase {idx}:', e)
            continue

    print('\nDONE: {}/{} files created'.format(success, len(phrases)))
    if success == 0:
        sys.exit(1)
except Exception as e:
    print('FAILED:', e)
    sys.exit(1)

existing = list(output_dir.iterdir())
if any(p.name.startswith('long_test_') for p in existing):
    print('OUTPUT_EXISTS: files in', output_dir)
    sys.exit(0)
else:
    print('OUTPUT_MISSING')
    sys.exit(3)
