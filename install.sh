#!/bin/bash

# Install CUDA 12.8-enabled PyTorch first (required by WhisperX v3.7.4)
pip install torch==2.8.0 torchaudio==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128

# Install WhisperX
pip install whisperx

# Install remaining requirements
pip install -r requirements.txt
