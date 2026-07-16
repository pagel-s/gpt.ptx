"""Turn real text into a token file for the D24 real-data plugin.

Usage:
    python tools/make_dataset.py INPUT.txt OUTPUT_i32.bin [--tokenizer gpt2]
    python tools/make_dataset.py --download tinyshakespeare OUTPUT_i32.bin

Writes a flat int32 token stream (one id per int32). Point the trainer at it with
D24_DATASET_TOKENS=OUTPUT_i32.bin (the materialization folds ids into the model vocab).
Any tokenizer works; gpt2 (tiktoken) is the default. To use a native <=vocab tokenizer,
tokenize with it and dump int32 the same way -- the plugin is tokenizer-agnostic.
"""
import sys
from pathlib import Path

import numpy as np

SAMPLE_URLS = {
    "tinyshakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}


def get_text(args):
    if args and args[0] == "--download":
        import urllib.request

        name = args[1]
        url = SAMPLE_URLS.get(name)
        if not url:
            raise SystemExit(f"unknown sample {name}; known: {list(SAMPLE_URLS)}")
        print(f"downloading {name} ...", file=sys.stderr)
        return urllib.request.urlopen(url, timeout=60).read().decode("utf-8"), args[2:]
    path = Path(args[0])
    if not path.exists():
        raise SystemExit(f"input text not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace"), args[1:]


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        raise SystemExit(__doc__)
    text, rest = get_text(args)
    out = Path(rest[0])
    tokenizer = "gpt2"
    if "--tokenizer" in rest:
        tokenizer = rest[rest.index("--tokenizer") + 1]

    import tiktoken

    enc = tiktoken.get_encoding(tokenizer)
    ids = enc.encode(text, allowed_special=set())
    toks = np.asarray(ids, dtype=np.int32)
    out.parent.mkdir(parents=True, exist_ok=True)
    toks.tofile(out)
    print(
        f"wrote {toks.size} tokens ({toks.nbytes/1e6:.1f} MB) to {out} "
        f"[{tokenizer}, raw vocab {enc.n_vocab}, chars {len(text)}]"
    )


if __name__ == "__main__":
    main()
