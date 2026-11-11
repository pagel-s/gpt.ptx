# Byte tokens

`build/byte_tokens` converts raw bytes to flat **little-endian int32** token IDs
and back. Each byte maps to one ID in `0..255`, preserving UTF-8 and arbitrary
binary data exactly.

```bash
bash build/build_tokens.sh
./build/byte_tokens encode corpus.txt corpus_i32.bin
./build/byte_tokens decode corpus_i32.bin recovered.txt
./build/byte_tokens encode - - < corpus.txt | ./build/byte_tokens decode - -
bash tests/test_byte_tokens.sh
```

The implementation uses x86-64 assembly and Linux syscalls. Build with NASM and
`ld`; set `NASM=/path/to/nasm` or `LD=/path/to/ld` when needed. Input and output
can each be `-` for standard input/output. Fixed-size buffers support streams
larger than memory and tokens split between pipe reads.

`decode` reads flat int32 values; `decode-i64` reads flat int64 IDs. Input must
contain complete values in `0..255`. Malformed, out-of-range and truncated IDs
cause a nonzero exit. The tool rejects input/output paths referring to the same
regular file, including hardlinks and symlinks, before truncation. Discard
partial output after an error.

| Exit code | Meaning |
|---:|---|
| 0 | Success |
| 1 | I/O error |
| 2 | Usage or same-file error |
| 3 | Malformed tokens |

The corpus format matches the runtime's [token shards](shards.md). Generated
records contain a 16-byte `D24GENTK` header: eight magic bytes and an int64 count,
followed by int64 IDs. `build/generate.sh` validates and removes the header
automatically. To decode a record directly:

```bash
dd if=tests/benchmark_schedule/small_generated_tokens_i64.bin \
  bs=16 skip=1 status=none | ./build/byte_tokens decode-i64 - generated.txt
```
