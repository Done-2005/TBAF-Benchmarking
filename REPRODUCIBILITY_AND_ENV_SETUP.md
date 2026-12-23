# Reproducibility & Environment Setup (`Done-2005/TBAF-Benchmarking`)

> [!IMPORTANT]
> **Documentation Only — Setup Guide Not Executed.**
> The commands in Sections 3 and 4 are **reference setup instructions** derived from repository structure and historical manifests. They were **not** executed, compiled, or end-to-end tested as part of the Option 1 documentation polish. No training, inference, benchmark, or experiment was run.

---

## 1. Exact Pinned Tokenizer Repository (Repository A)

Canonical and engineering/experimental tokenizer crates are **not** duplicated in this repository. Reference **Repository A** at the exact verified commit:

- **Repository:** `https://github.com/Done-2005/RTF-NRTF-Tokenizer`
- **Pinned commit (full 40-char SHA):** `3ac8b213c170e3e5c92d7411bfc7636ada9b9438`
- **Canonical approved baseline:** `RTF 0.2.1` (`rtf_published/relational-token-framework/`)
- **Engineering / non-canonical packages evaluated by historical harnesses:**
  - Python: `rtf_engineering/rtf_v0_4_1/`, `experimental/nrtf-aww-cleanroom-v0_3_1/`
  - Rust: `rust/rtf_v4_rs/`, `rust/nrtf_v3_rs/`

---

## 2. Historically Recorded Environment Versions *(Evidence-Backed — Not Re-Verified Live)*

These versions are copied directly from existing historical evidence manifests (see [`DEPENDENCY_AND_TOOL_INVENTORY.md`](DEPENDENCY_AND_TOOL_INVENTORY.md)). Items without manifest evidence are marked `NOT_VERIFIED`:

| Component | Version Recorded in Historical Manifest | Verification Status |
|---|---|---|
| OS | Windows 11 Home Single Language `10.0.26300` (64-bit) | Recorded in historical Rust manifest |
| CPU / RAM | 13th Gen Intel Core `i5-13420H` / `15.71 GiB` | Recorded in historical Rust manifest |
| Python | `3.12.10` | Recorded in historical Python manifest |
| Rust (`rustc` / `cargo`) | `1.100.1` (`stable-x86_64-pc-windows-gnu`) | Recorded in historical Rust manifest |
| WinLibs (`dlltool.exe`) | `BrechtSanders.WinLibs.POSIX.UCRT` `16.2.0-14.0.0-r3` | Recorded in historical Rust manifest |
| Python `tokenizers` (BPE_2K bench) | `0.23.3` *(isolated venv; host wheel incompatible)* | Recorded in historical Python manifest |
| Python `matplotlib` (charts) | `3.11.2` | Recorded in historical inventory |
| Rust `tokenizers` (`bpe_2k_rs`) | `=0.23.2` (`fancy-regex`, locked in `Cargo.lock`) | Present in committed `Cargo.lock` |
| Python `torch`, `numpy`, other `tbaf/` / LM deps | `NOT_VERIFIED` | **Not locked or verified in manifests** |

---

## 3. Reference Python Setup Commands *(NOT Executed / NOT Tested Here)*

The snippet below shows the intended installation layout against a sibling clone of Repository A `@ 3ac8b213c170e3e5c92d7411bfc7636ada9b9438`. **It was not executed in this documentation pass:**

```powershell
# NOT EXECUTED in this polish pass — reference instructions only
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate

# Install canonical baseline RTF 0.2.1 from pinned Repo A clone (no duplication)
pip install --no-deps ..\RTF-NRTF-Tokenizer\rtf_published\relational-token-framework

# Optional engineering / non-canonical packages evaluated by Phase 8 / Python bench:
# pip install --no-deps ..\RTF-NRTF-Tokenizer\rtf_engineering\rtf_v0_4_1
# pip install --no-deps ..\RTF-NRTF-Tokenizer\experimental\nrtf-aww-cleanroom-v0_3_1

# Optional benchmark/plot packages (torch/numpy versions remain NOT_VERIFIED):
# pip install tokenizers==0.23.3 matplotlib==3.11.2 pytest
```

> **Caveat:** Historical Python benchmark execution used an isolated `venv_py_bpe0233` with `tokenizers==0.23.3` because the host environment held an incompatible wheel. Current PyPI availability of every pinned version was **not** checked in this documentation pass.

---

## 4. Reference Rust Workspace Assembly *(NOT Built / NOT Tested Here)*

- **3-Tokenizer Harness (`bench_cli`):** Requires `rtf_v4_rs` and `nrtf_v3_rs` from Repository A `@ 3ac8b213c170e3e5c92d7411bfc7636ada9b9438`. See [`rust_harnesses/CROSS_REPO_BUILD.md`](rust_harnesses/CROSS_REPO_BUILD.md) for the reference temporary-workspace assembly steps (original `Cargo.toml` is preserved unaltered; do **not** commit Repo A crates into Repo C). **Not compiled in this documentation pass.**
- **Standalone BPE Comparison Workspace (`bpe_comparison_001/`):** Contains its own `Cargo.toml` and `Cargo.lock`. **Not compiled in this documentation pass.**

---

## 5. Frozen Outputs & Verification Records

All frozen benchmark outputs, CSVs, diagnostic reports, figures, checksum manifests, and independent verification records live in **[`Done-2005/TBAF-Evidence`](https://github.com/Done-2005/TBAF-Evidence)** (`EVIDENCE_INDEX.md`).
