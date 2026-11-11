# Native embedding state and gradients

`NATIVE_EMBEDDINGS=1` selects the full embedding-table path used by the native
byte profiles. The runtime builds dense WTE gradients of shape `[vocab, dim]`
and dense value-embedding gradients of shape `[depth, vocab, dim]`. Every
microbatch adds each token's hidden derivative into the row for its actual token
ID. Repeated IDs accumulate in token order; untouched rows remain zero. The
optimizer-step means divide by the actual microbatch count after accumulation.

The shared CPU implementation in `asm/token_embedding_scatter.inc` preserves
this order and rejects invalid IDs before changing any destination element.
`build/build_test_token_embedding_scatter.sh` exercises model widths 128 and
192, repeated IDs, repeated microbatches, zero rows and invalid IDs.

Native AdamW starts every parameter chunk from the full parameter image selected
by runtime-manifest entry 7. This includes WTE, LM head, residual scalars and
value-embedding tables; the bounded diagnostic fixture values are not used as
native initial model state. Entry 8 describes the value-embedding lookup tables.
An explicitly selected trained image can supply initial parameters for a new
run, but optimizer moments start fresh. This is not optimizer-state resume.

The legacy bounded fixture-gradient path remains available without this flag.
