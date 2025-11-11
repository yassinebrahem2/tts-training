"""Test fine-tuned TTS models"""

import glob
import os
import torch
from pathlib import Path
from typing import Optional, Tuple
from TTS.utils.synthesizer import Synthesizer


def find_latest_model(output_dir: str = "models/finetuned") -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Find the latest training directory and best model.
    
    Returns:
        Tuple of (model_path, config_path, training_dir) or (None, None, None) if not found
    """
    training_dirs = glob.glob(f'{output_dir}/finetune_custom-*')
    
    if not training_dirs:
        print(f"Error: No training directory found in {output_dir}/")
        return None, None, None
    
    # Get latest training directory
    latest_dir = max(training_dirs, key=lambda x: os.path.getmtime(x))
    print(f"Found training directory: {latest_dir}")

    # Gather model candidates inside the latest dir
    best_models = sorted(glob.glob(f'{latest_dir}/best_model*.pth'))
    checkpoints = sorted(glob.glob(f'{latest_dir}/checkpoint_*.pth'))

    # Default: pick best_model if present else latest checkpoint
    def choose_default():
        if best_models:
            return best_models[0], "best_model"
        if checkpoints:
            return checkpoints[-1], "checkpoint"
        return None, None
                           
    # If running in a TTY, ask the user which model to use
    if os.isatty(0):
        print(f"Using training directory: {latest_dir}")
        options = []
        idx = 1
        if best_models:
            for m in best_models:
                options.append((m, 'best_model'))
                print(f"  {idx}) Best model: {os.path.basename(m)}")
                idx += 1
        if checkpoints:
            for m in checkpoints:
                options.append((m, 'checkpoint'))
                print(f"  {idx}) Checkpoint: {os.path.basename(m)}")
                idx += 1

        print(f"  {idx}) Use latest training directory default")

        try:
            choice = input("Select model to use by number (or press Enter for default): ").strip()
        except EOFError:
            choice = ''

        if choice == '':
            model_path, model_type = choose_default()
        else:
            try:
                choice_i = int(choice) - 1
                if 0 <= choice_i < len(options):
                    model_path, model_type = options[choice_i]
                else:
                    model_path, model_type = choose_default()
            except Exception:
                print("Invalid selection, falling back to default.")
                model_path, model_type = choose_default()
    else:
        # Not a TTY (e.g., CI), just pick default silently
        model_path, model_type = choose_default()
    
    config_path = f'{latest_dir}/config.json'
    
    if not os.path.exists(config_path):
        print(f"Error: Config not found at {config_path}")
        return None, None, None
    
    print(f"Using model: {model_path} ({model_type})")
    print(f"Using config: {config_path}")
    
    return model_path, config_path, latest_dir


def test_model(
    model_path: str,
    config_path: str,
    test_sentences: Optional[list] = None,
    output_dir: str = "outputs/audio"
) -> bool:
    """
    Test the model with various sentences.
    
    Args:
        model_path: Path to model checkpoint
        config_path: Path to config file
        test_sentences: List of test sentences. If None, uses defaults
        output_dir: Directory to save test outputs
    
    Returns:
        True if successful, False otherwise
    """
    if test_sentences is None:
        test_sentences = [
            "Hello, this is a test of my fine-tuned voice model.",
            "The quick brown fox jumps over the lazy dog.",
            "This is machine generated speech using text to speech technology.",
            "How are you today? I hope you are doing well.",
            "This model was trained on a custom dataset for voice cloning.",
        ]
    
    print("\nLoading model...")
    try:
        use_cuda = torch.cuda.is_available()
        synthesizer = Synthesizer(
            tts_checkpoint=model_path,
            tts_config_path=config_path,
            use_cuda=use_cuda
        )
        print(f"Using device: {'CUDA' if use_cuda else 'CPU'}")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\nTrying alternative loading method...")
        try:
            synthesizer = Synthesizer(
                tts_checkpoint=model_path,
                tts_config_path=config_path,
                use_cuda=use_cuda,
                vocoder_checkpoint=None,
                vocoder_config=None,
            )
        except Exception as e2:
            print(f"Alternative method also failed: {e2}")
            return False
    
    print("Model loaded successfully!")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\nGenerating test audio files in {output_path}/\n")
    
    for i, text in enumerate(test_sentences):
        try:
            output_file = output_path / f"test_{i:02d}.wav"
            print(f"  Generating: {text[:50]}...")
            
            # Generate audio
            wav = synthesizer.tts(text=text)
            
            # Save to file
            synthesizer.save_wav(wav=wav, path=str(output_file))
            print(f"  ✓ Saved: {output_file}\n")
        except Exception as e:
            print(f"  ✗ Error generating audio: {e}\n")
            continue
    
    return True

