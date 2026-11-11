# Native byte tokenizer

`build/byte_tokens` converts raw bytes to flat **little-endian int32** token IDs
and back. Every byte maps to one ID in `0..255`, so UTF-8 text round-trips
exactly, including multibyte characters. It also preserves arbitrary binary data.
This is byte tokenization; it does not implement GPT-2/BPE tokenization.

```bash
bash build/build_native_byte_tokens.sh
./build/byte_tokens encode corpus.txt corpus_i32.bin
./build/byte_tokens decode corpus_i32.bin recovered.txt
./build/byte_tokens decode-i64 generated_tokens_i64.bin generated.txt
./build/byte_tokens encode - - < corpus.txt | ./build/byte_tokens decode - -
bash tests/test_native_byte_tokens.sh
```

The implementation is hand-written x86-64 assembly and uses Linux syscalls
directly. Building requires NASM and `ld`; running requires no Python, GPU, or
shared libraries. Set `NASM=/path/to/nasm` or `LD=/path/to/ld` when needed.
Input and output can each be `-` for standard input/output. Fixed-size buffers
support streams larger than memory, including tokens split between pipe reads.

`decode` reads int32 values; `decode-i64` reads the runtime's generated int64 IDs.
Decoder input must contain complete values in `0..255`; out-of-range,
negative and truncated tokens cause a nonzero exit. Explicit input/output paths
referring to the same regular file are rejected before truncation, including
hardlinks and symlinks. Errors can leave a partial output, which must be discarded.
Exit codes are `0` success, `1` I/O error, `2` usage/same-file error and `3`
malformed tokens.

Use a byte-vocabulary model/profile when training or decoding with this tool.
The flat i32 corpus format is compatible with the runtime's binary token shards.
Inference emits int64 generated IDs, which `decode-i64` reads directly.
