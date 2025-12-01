#!/bin/bash

set -e  # Exit on error

echo "=================================="
echo "TTS Training Environment Setup"
echo "=================================="
echo ""

# Step 1: Install PyTorch 2.4.1 (stable version with working cuDNN)
echo "Step 1: Installing PyTorch 2.4.1 with CUDA support..."
pip install torch==2.4.1 torchaudio==2.4.1 torchvision==0.19.1
echo "✓ PyTorch installed"
echo ""

# Step 2: Install WhisperX without dependencies (to avoid torch version conflict)
echo "Step 2: Installing WhisperX 3.7.4 (without dependencies)..."
pip install --no-deps whisperx==3.7.4
echo "✓ WhisperX installed"
echo ""

# Step 3: Install WhisperX dependencies
echo "Step 3: Installing WhisperX dependencies..."
pip install ctranslate2 faster-whisper pyannote-audio
echo "✓ WhisperX dependencies installed"
echo ""

# Step 4: Install NeMo text processing without dependencies
echo "Step 4: Installing NeMo text processing..."
pip install --no-deps nemo_text_processing==1.1.0
echo "✓ NeMo text processing installed"
echo ""

# Step 5: Install NeMo dependencies
echo "Step 5: Installing NeMo dependencies..."
pip install pynini==2.1.6.post1 cdifflib editdistance sacremoses wget
echo "✓ NeMo dependencies installed"
echo ""

# Step 6: Install Coqui TTS
echo "Step 6: Installing Coqui TTS..."
pip install coqui-tts
echo "✓ Coqui TTS installed"
echo ""

# Step 7: Install remaining requirements
echo "Step 7: Installing remaining requirements..."
pip install -r requirements.txt
echo "✓ Remaining requirements installed"
echo ""

echo "=================================="
echo "✅ Installation complete!"
echo "=================================="
echo ""
echo "Installed versions:"
echo "  - PyTorch: 2.4.1 (with CUDA 12.1 support)"
echo "  - WhisperX: 3.7.4"
echo "  - NeMo Text Processing: 1.1.0"
echo "  - Coqui TTS: Latest"
echo ""
echo "To verify installation:"
echo "  python -c 'import torch; print(\"CUDA available:\", torch.cuda.is_available())'"
echo "  python scripts/test_text_normalization.py"
echo ""
