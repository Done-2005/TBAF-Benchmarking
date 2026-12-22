# TBAF-Benchmarking — Benchmark Suites, Scripts & Comparative Charts

**Repository role:** Quantitative benchmark suites, execution scripts, machine-readable CSV/JSON results, and publication-grade figures (with source CSVs and plotting scripts) evaluating **RTF** (`0.2.1`, `0.3.0`, `0.4.0`), **NRTF\*** (`0.1.0`, `0.2.0`, `0.3.0`, strictly `NON_CANONICAL_INTERNAL_PROTOTYPE_*`), and `BPE` controls.

> [!IMPORTANT]
> **Measurement & Interpretation Discipline**
> - **Tokenizer intrinsic metrics are separate from language-model metrics.** Faster CPU tokenization or lower tokens/byte (`tok/B`) does not imply superior downstream LM quality.
> - **Lossy legacy symbol decode (`RTF 0.2.1` `54.71 MB/s`, `NRTF 0.1.0*` `41.57 MB/s`) is NOT comparable** to bit-exact raw-byte SHA-256 reconstruction (`RTF 0.3.0`/`0.4.0`, `NRTF 0.2.0*`/`0.3.0*`).
> - **Phase 8 LM runs are bounded CPython-stdlib-only 600-step diagnostics** (`n=3` seeds) with unequal vocabulary sizes, parameter budgets, and epoch exposure; **no general BPE superiority is claimed.**

---

## Repository Directory Map

| Directory | Research Phase | What Lives Here |
|---|---|---|
| [`tbaf/`](tbaf/) | Phase 4 | Dependency-free intrinsic harness (`PREREGISTRATION_PROTOCOL.md`, `intrinsic_metrics/`, `performance/`, `robustness/`, `tests/`) *(Note: original locked BPE/char/POC wheels excluded from GitHub; standalone `pytest` expects those local artifacts)* |
| [`publication_figures_redesign/`](publication_figures_redesign/) | Phase 4 | Redesigned Phase 4 figures (`PNG_300DPI`, `SVG`, CSVs) & verification manifests |
| [`phase6_remediation_benchmark/`](phase6_remediation_benchmark/) | Phase 6 Remediation | Corrected 50-run evaluations, idle CPU scaling benchmarks, `RemFig1`–`RemFig6`, remediation scripts & stats |
| [`phase7_tokenizer_validation/`](phase7_tokenizer_validation/) | Phase 7 | Before/after CPU benchmarks (`RTF 0.3.0` vs `0.2.1`, `NRTF 0.2.0*` vs `0.1.0*`), scripts & regression tests (`phase7_lm_runs.json` excluded publicly per `DEF-P7-01`) |
| [`phase8_final_benchmark/`](phase8_final_benchmark/) | Phase 8 | Idle multi-repeat (`repeat=5, warmup=1`) CPU/reconstruction/OOV benchmarks, `phase8_lm_bounded_runs.json`, `P8Fig1`–`P8Fig3`, scripts & 9-test shared suite |
| [`phase8_comparative_charts/`](phase8_comparative_charts/) | Phase 8 Supplementary Audit | Complete 12-chart version-evolution suite (`CompFig01`–`CompFig12` in `PNG_300DPI`, `SVG`, `Source_Data`), `scripts/generate_phase8_comparative_audit.py`, `PHASE8_CHART_CATALOG.md`, `MANIFEST.sha256` |
| [`phase8_paper_style_comparative_charts/`](phase8_paper_style_comparative_charts/) | Final Technical Audit | 10 paper-style comparison charts (`ToycStyle_Fig01`–`Fig10` PNG/SVG/CSV), `scripts/generate_toyc_style_charts.py`, `PAPER_STYLE_CHART_CATALOG.md`, `PAPER_STYLE_CHART_VALIDATION_REPORT.md`, `MANIFEST.sha256` |
| [`phase10_comprehensive_comparison/`](phase10_comprehensive_comparison/) | Phase 10 Audit | 10 validated Phase 10 charts (`Fig01`–`Fig10` PNG_300DPI/SVG/Source_Data), generation & validation scripts (`1,097/1,097` checks), master/BPB CSVs, `PHASE10_PUBLICATION_REVIEW_ERRATA.md` *(notes `MiB/s` vs `MB/s`, `bg_cpu_pct`, and minor visual overlaps)*, `MANIFEST.sha256` |

---

## Benchmark Suites & Evaluated Datasets

| Dataset | Test Docs | Total Bytes | Domains / Notes |
|---|---:|---:|---|
| **`gsm8k_main`** | `1,319` | `729,560` *(~0.73 MB)* | Math reasoning prose (`RTF 0.4.0`: `0.9721 tok/B`; `NRTF 0.3.0*`: `0.5098 tok/B`) |
| **`cpython_stdlib`** | `179` | `1,301,038` *(~1.30 MB)* | Standard-library Python code (`RTF 0.4.0`: `0.6975 tok/B`, `12.73 MiB/s` raw decode; `NRTF 0.3.0*`: `0.4047 tok/B`, `22.28 MiB/s`) |
| **`mbpp_sanitized`** | `257` | `119,956` *(~0.12 MB)* | Compact Python code snippets (`RTF 0.4.0`: `1.2227 tok/B`; `NRTF 0.3.0*`: `0.6260 tok/B`) |

*(Raw datasets are not mirrored into GitHub; manifests and exact corpus SHA-256 checks are preserved inside the JSON/CSV records.)*

---

## Reproducing Benchmarks, Tests & Charts

### 1. Run Phase 8 Shared Regression Suite
First install the tokenizer packages from [`Done-2005/RTF-NRTF-Tokenizer`](https://github.com/Done-2005/RTF-NRTF-Tokenizer) (see its `INSTALL_AND_QUICKSTART.md`), then run:

```powershell
pytest phase8_final_benchmark/tests -q
```

### 2. Regenerate the 12 Comparative Charts (`CompFig01`–`CompFig12`)
Requires Python 3.10+ with `matplotlib` (and local Phase 6/7/8 CSV/JSON inputs documented inside the script):

```powershell
python phase8_comparative_charts/scripts/generate_phase8_comparative_audit.py
```

### 3. Legacy `tbaf/` Test Status on a Fresh Clone
On a clean GitHub clone without the excluded private `RTF_NRTF_OPTIMIZER_POC` wheel or un-redacted CRLF reference blobs, running `pytest` inside `tbaf/` reported `93 passed, 18 failed, 2 skipped, 24 errors` (expected `HashMismatchError` and missing external wheel fixtures are documented rather than suppressed).

---

## Metric Definitions

- **Tokens per byte (`tok/B`):** Total emitted tokens divided by UTF-8 input bytes (lower = shorter sequences, **not** identical to compressed disk bytes).
- **`enc_mean_mb_s` / `dec_mean_mb_s`:** Mean CPU throughput (`repeat=5` timed runs after `1` warm-up run). Note: `benchmark_phase8.py` divides by `1024 * 1024` (**binary MiB/s**) despite `*_mb_s` field names and logs `bg_cpu_pct = 12.11%–16.67%` without enforcing an idle threshold; Phase 6 remediation uses **decimal MB/s** (`1e6`). See `phase10_comprehensive_comparison/PHASE10_PUBLICATION_REVIEW_ERRATA.md`. Always inspect `decode_bench_mode` (`raw_byte_decode` vs `legacy_string_or_sym_decode`).
- **OOV % vs. Fallback %:** Fraction of unknown `<unk>` IDs (`0.00%` in Phase 7/8) vs. fraction of emitted byte-fallback tokens (`B_xx` / `<0x..>`).
- **Exact byte parity %:** Percentage of documents where `original_bytes == reconstructed_bytes` and SHA-256 digests match cleanly.
- **Byte-exact BPB / `value_known_acc`:** Downstream LM bits per original UTF-8 byte (valid only on bit-exact lossless arms) and known-value prediction accuracy (not directly comparable across different token vocabularies or epoch counts).

---

## Related Repositories

- **Cross-Repository Map:** [`REPOSITORY_NAVIGATION.md`](REPOSITORY_NAVIGATION.md)
- **Tokenizer Source Packages:** [`Done-2005/RTF-NRTF-Tokenizer`](https://github.com/Done-2005/RTF-NRTF-Tokenizer)
- **Research Evidence & Audits:** [`Done-2005/TBAF-Evidence`](https://github.com/Done-2005/TBAF-Evidence)
