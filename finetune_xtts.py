import subprocess
import os

tts_exe = os.path.join("venv", "Scripts", "tts.exe")  # Adjust path if needed

command = [
    tts_exe,
    "--model_name", "tts_models/multilingual/multi-dataset/xtts_v2",
    "--data_path", "tts_dataset",
    "--output_path", "my_custom_voice_model",
    "--language_idx", "en",
    "--eval_split", "0.1",
    "--epochs", "10"
]

print("Running XTTS fine-tuning via Coqui TTS CLI...")
result = subprocess.run(command, capture_output=True, text=True)

print(result.stdout)
if result.returncode != 0:
    print("Error:", result.stderr)
else:
    print("Fine-tuning complete! Model saved to my_custom_voice_model")