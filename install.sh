#!/bin/bash

# Install PyTorch 2.4.1 (stable version with working cuDNN)
echo "Installing PyTorch 2.4.1..."
pip install torch==2.4.1 torchaudio==2.4.1 torchvision==0.19.1

# Install WhisperX (will use the already installed PyTorch)
echo "Installing WhisperX..."
pip install --no-deps whisperx

# Install WhisperX dependencies
echo "Installing WhisperX dependencies..."
pip install ctranslate2 faster-whisper pyannote-audio

# Install Coqui TTS (supports Python 3.12)
echo "Installing Coqui TTS..."
pip install coqui-tts

# Install remaining requirements
echo "Installing remaining requirements..."
pip install -r requirements.txt

echo ""
echo "Installation complete!"
echo "Note: Using PyTorch 2.4.1 - stable version with working cuDNN 9.1"
