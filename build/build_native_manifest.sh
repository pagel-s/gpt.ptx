#!/usr/bin/env bash
# Build the manifest writer. This utility needs neither CUDA nor Python.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
"${NASM:-nasm}" -f elf64 tools/native_manifest.asm -o build/native_manifest.o
ld -z noexecstack build/native_manifest.o -o build/native_manifest
echo "built build/native_manifest"
