# Held-out evaluation

Prepare separate training, validation and test text files, then encode each with
`build/byte_tokens`. Keep the validation and test portions outside the training
shards. Each byte becomes one token in `0..255`.

```bash
./build/byte_tokens encode data/validation.txt data/validation_i32.bin
bash build/evaluate.sh custom data/validation_i32.bin
bash build/evaluate.sh custom data/validation_i32.bin saved_snapshot
```

The first command scores the profile's selected weights. A snapshot suffix
selects a frozen promotion for the evaluation. Output includes the number of
targets and windows, mean cross entropy in nats, and bits per token. For this
byte vocabulary, bits per token is bits per byte. Lower cross entropy indicates
better prediction on that particular held-out corpus.

The assembly runtime reads a finite little-endian int32 token file and runs the
production forward kernels. It scores every next-token target once. For context
`S`, each window contains up to `S+1` tokens; adjacent windows share their boundary
token. The final window contributes only its valid targets. Causal attention
preserves those rows when the unused suffix is padded. A file needs at least two
complete tokens, and every ID must fit the vocabulary.

PTX computes each row's cross entropy. CPU assembly accumulates the row losses
in float64 and divides by the exact target count. Context restarts at each
window, matching the independent-context training objective. Report context
length alongside loss when comparing models.

Evaluation prepares a private single-sequence companion executable, including
when training uses a larger device batch or gradient accumulation. Its weights
come from the selected training snapshot. The source profile's parameters,
optimizer state, cursor and manifests remain selected. The shared runtime lock
serializes evaluation with training, promotion and generation.

For internal verification, the companion ELF accepts
`--evaluate TOKENS_I32 OUTPUT_RECORD`. A successful call writes a 64-byte
little-endian record: `BMCEVAL1`, version, target count, window count, context,
vocabulary size, float64 total loss and float64 mean loss. The public launcher
validates this record and prints readable metrics.
