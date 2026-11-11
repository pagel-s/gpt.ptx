#!/usr/bin/env bash
# Build the manifest writer. This utility needs neither CUDA nor Python.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
"${NASM:-nasm}" -f elf64 tools/manifest.asm -o build/manifest.o
ld -z noexecstack build/manifest.o -o build/manifest
echo "built build/manifest"
