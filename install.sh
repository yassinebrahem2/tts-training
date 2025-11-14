#!/bin/bash

# Install WhisperX (which will install its required PyTorch 2.8.0)
pip install whisperx

# Install torchvision compatible with torch 2.8.0
pip install torchvision==0.23.0

# Install remaining requirements
pip install -r requirements.txt
