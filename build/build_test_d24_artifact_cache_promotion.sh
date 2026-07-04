#!/bin/bash
set -e

echo "Checking D24 artifact cache promotion helper..."
./.venv/bin/python tools/check_d24_artifact_cache_promotion.py

echo "D24 artifact cache promotion test passed."
