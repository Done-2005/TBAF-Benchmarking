# Vendored reference implementation provenance

`bpe_tokenizer.py` in this directory is a byte-for-byte copy of:

- Source: `TOKENIZER_PAPER_BENCH_001/scripts/bpe_tokenizer.py`
- Source SHA-256: `f454c166d60b15fe2909008d60886dd4674de6749428a26fbbe4b0de7b42e0ca`
- Copied for TBAF: 2026-12-13

Reasons for vendoring instead of importing:

1. TBAF must be reproducible without depending on the prototype's mutable
   working tree.
2. The prototype directory is historical evidence and must not be modified.
3. The copy is hash-pinned in `configs/tbaf_config.json`; any change is a
   detectable identity change.

This implementation is a **benchmark reference only**. It is not an RTF or
NRTF product and carries no canonicality or release claim.
