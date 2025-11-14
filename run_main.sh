#!/bin/bash

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Activate virtual environment
source "${SCRIPT_DIR}/venv/bin/activate"

# Set cuDNN library path to fix "Unable to load libcudnn_cnn.so" error
export LD_LIBRARY_PATH="${SCRIPT_DIR}/venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}"

# Run main.py
python "${SCRIPT_DIR}/main.py" "$@"
