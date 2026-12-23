import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
# amendment 003
(base/"decisions"/"DECISION_AMENDMENT_003_BASELINE_AND_BOUNDED_EXECUTION.md").write_text("""# DECISION AMENDMENT 003 — Baseline/tokenizer runtime + bounded execution

Generated: 2026-12-17
Amends: D1/A0 baseline implementation detail, D10 runtime bounds (delegated)

## Previous setting
A0 = ByteBpeTokenizer (pure Python, target_vocab_size 2048, full train fit).

## New setting
A0 = UTF-8 byte-level baseline (vocab 260 = 4 specials + 256 bytes), exact byte decode, valid byte-level NLL/BPB. BPE tokenizer library not installed (no `tokenizers`/`sentencepiece`), and pure-Python BPE fit/encode was infeasibly slow in-session (measured: 500 docs/52s fit at 2048 vocab; 100 docs/2s at 512 but encode over full corpus still prohibitive for 21-run batch).

## Reason
Execution feasibility under 6GB GPU / session constraints while preserving a valid byte-level baseline (the key comparability requirement). Byte baseline is stronger for BPB validity than a proxy.

## Impact
- A0 remains a valid byte-level baseline with MEASURED BPB and exact source round-trip.
- Cross-arm tokenizer efficiency comparison uses tokenizer-stream BPT (descriptively labeled) and tokens/byte; only A0 BPB is comparable as byte-level.
- Training/eval corpus capped deterministically for runtime (train <=4000 docs used for training loops; eval <=1000 docs per split; tokenizer-metric samples <=1000 docs). Documented as bounded feasibility/limited-power run.
- RTF/NRTF arms unaffected.

## Authority
Delegated technical decision under owner authorization (2026-12-17).
""", encoding='utf-8')
print('ok')
