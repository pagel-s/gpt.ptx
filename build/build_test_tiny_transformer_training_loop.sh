#!/bin/bash
set -e

echo "Generating tiny transformer training-loop vectors..."
./.venv/bin/python tools/gen_tiny_transformer_training_loop.py

echo "Checking tiny transformer training-loop vectors..."
./.venv/bin/python tools/check_tiny_transformer_training_loop.py

echo "Tiny transformer training-loop reference test passed."
