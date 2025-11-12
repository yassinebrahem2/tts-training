#!/bin/bash

# Install CUDA-enabled PyTorch first
pip install torch==2.7.1+cu118 torchaudio==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Install WhisperX without dependencies (to avoid torch conflicts)
pip install whisperx --no-deps

# Install remaining requirements
pip install -r requirements.txt
