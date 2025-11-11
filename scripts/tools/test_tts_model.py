#!/usr/bin/env python3
"""Test fine-tuned TTS model"""

import glob
import os
import torch
from pathlib import Path
from TTS.utils.synthesizer import Synthesizer

def find_latest_model():
    """Find the latest training directory and best model"""
    training_dirs = glob.glob('finetuned_model/finetune_custom-*')
    
    if not training_dirs:
        print("Error: No training directory found in finetuned_model/")
        return None, None, None
    
    # Get latest training directory
    latest_dir = max(training_dirs, key=lambda x: os.path.getmtime(x))
    print(f"Found training directory: {latest_dir}")

    # Gather model candidates inside the latest dir
    best_models = sorted(glob.glob(f'{latest_dir}/best_model*.pth'))
    checkpoints = sorted(glob.glob(f'{latest_dir}/checkpoint_*.pth'))

    # Non-interactive default: pick best_model if present else latest checkpoint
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
                    # If they picked the last 'default' option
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

def test_model(model_path, config_path):
    """Test the model with various sentences"""
    
    print("\nLoading model...")
    try:
        # Use Synthesizer instead of TTS API for fine-tuned models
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
            # Alternative: Load with explicit vocoder settings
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
    
    # Test sentences
    test_sentences = [
        "Hello, this is a test of my fine-tuned voice model.",
        "The quick brown fox jumps over the lazy dog.",
        "This is machine generated speech using text to speech technology.",
        "How are you today? I hope you are doing well.",
        "This model was trained on a custom dataset for voice cloning.",
    ]
    
    output_dir = Path("test_outputs")
    output_dir.mkdir(exist_ok=True)
    
    print(f"\nGenerating test audio files in {output_dir}/\n")
    
    for i, text in enumerate(test_sentences):
        try:
            output_file = output_dir / f"test_{i:02d}.wav"
            print(f"  Generating: {text[:50]}...")
            
            # Generate audio
            wav = synthesizer.tts(text=text)
            
            # Save to file
            synthesizer.save_wav(wav=wav, path=str(output_file))
            print(f"  ✓ Saved: {output_file}\n")
        except Exception as e:
            print(f"  ✗ Error generating audio: {e}\n")
            # Continue with other sentences instead of failing completely
            continue
    
    return True

def main():
    print("=" * 70)
    print("TTS Model Testing Script")
    print("=" * 70 + "\n")
    
    # Find model
    model_path, config_path, training_dir = find_latest_model()
    
    if not model_path:
        print("Failed to find model")
        return
    
    print()
    
    # Test model
    success = test_model(model_path, config_path)
    
    if success:
        print("\n" + "=" * 70)
        print("Testing completed!")
        print("=" * 70)
        print("\nGenerated audio files are in: test_outputs/")
        print("You can now listen to them to evaluate model quality")
        print("\nTips for evaluation:")
        print("  - Check for naturalness and clarity")
        print("  - Listen for pronunciation accuracy")
        print("  - Note any artifacts or robotic sound")
        print("  - Compare similarity to your training voice")
    else:
        print("\nTesting encountered errors - check output above")

if __name__ == "__main__":
    main()