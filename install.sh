#!/bin/bash

# Install WhisperX (which will install its required PyTorch 2.8.0)
pip install whisperx

# Fix torchvision compatibility
pip install torchvision --upgrade

# Install remaining requirements
pip install -r requirements.txt
