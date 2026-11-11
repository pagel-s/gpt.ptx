#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${NASM:-nasm}" -Iasm/ -f elf64 tests/test_token_shards.asm -o build/test_token_shards.o
"${LD:-ld}" build/test_token_shards.o -o build/test_token_shards
bash tests/test_token_shards.sh
