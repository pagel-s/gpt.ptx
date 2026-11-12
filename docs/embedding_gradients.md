# Embedding state and gradients

The model build enables full embedding tables. The runtime builds dense WTE
gradients of shape `[vocab, dim]` and value-embedding gradients of shape
`[depth, vocab, dim]`. Each microbatch adds the token's hidden derivative to its
actual token-ID row. Repeated IDs accumulate in token order; untouched rows
remain zero. Optimizer-step means divide by the actual microbatch count after
accumulation.

`asm/token_embedding_scatter.inc` implements the CPU scatter and validates IDs
before changing destination elements. Test repeated IDs, microbatches, zero
rows, invalid IDs and widths 128/192 with:

```bash
bash build/build_test_token_embedding_scatter.sh
```

AdamW initializes each parameter chunk from the full image selected by
runtime-manifest entry 7, including WTE, LM head, residual scalars and
value-embedding tables. Entry 8 describes the value-embedding lookup tables.
A selected trained image can supply weights for a fresh run, which starts fresh
optimizer moments and a fresh schedule. An explicit `--resume` invocation restores
the complete training bundle, including parameters, optimizer moments, schedule
position and data cursor. See [state and recovery](workflow.md#state-and-recovery).
