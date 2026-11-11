#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${NASM:-nasm}" -Iasm/ -f elf64 tests/test_token_embedding_scatter.asm -o build/test_token_embedding_scatter.o
"${LD:-ld}" build/test_token_embedding_scatter.o -o build/test_token_embedding_scatter
./build/test_token_embedding_scatter
echo 'TOKEN EMBEDDING SCATTER VERIFIED: dimensions128/192, duplicate IDs, microbatch accumulation and bounds.'
