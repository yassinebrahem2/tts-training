#!/bin/bash

# Install CUDA 12.1-enabled PyTorch (more stable, compatible with WhisperX)
pip install torch==2.5.1 torchaudio==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121

# Install WhisperX
pip install whisperx

# Install remaining requirements
pip install -r requirements.txt
