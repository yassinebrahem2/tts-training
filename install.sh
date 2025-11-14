#!/bin/bash

# Install CUDA 11.8-enabled PyTorch (matching working local environment)
pip install torch==2.7.1+cu118 torchaudio==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Install WhisperX
pip install whisperx

# Install remaining requirements
pip install -r requirements.txt
