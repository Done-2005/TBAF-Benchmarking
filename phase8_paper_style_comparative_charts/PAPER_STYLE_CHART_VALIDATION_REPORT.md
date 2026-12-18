# Paper-Style Comparison Charts Validation Report (`04_Paper_Style_Toyc_Format_Charts`)

**Audit Verdict:** **`ALL_10_CHARTS_VALIDATED_0_ERRORS`**  
**Visual Reference:** Layout, frame borders, major/minor grids, classic `tab10` palette, twin-axis overlays, `1x` parity lines, muted hardware footers, and black-and-white flow diagram style adapted strictly from `toyc (2).pdf` (Figures 1–15). **Zero text, claims, or numbers were copied from `toyc (2).pdf`.**

---

## 1. Automated Source-Data & Mathematical Audit (`audit_10_toyc_charts.py`)

Every row across all 10 `Source_Data/*.csv` files was programmatically re-checked against raw `remediated_cpu_scaling.json`, `remediated_statistical_summary.json`, `phase8_benchmark_full.json`, `phase7_lm_runs.json`, and `phase8_lm_bounded_runs.json` (`TOTAL CHART VALIDATION ERRORS: 0`):

| Figure | PNG Size | SVG Size | CSV Rows Checked | Duplicates / Errors | Verification Summary & Boundary Notes |
|---|---:|---:|---:|---:|---|
| **`ToycStyle_Fig01_AllArms_MeanEncodePerDoc_Stdlib`** | `259,595 B` | `110,599 B` | `48` | `0 / 0` | Log-log sweep (`n = 1, 5, 10, 25, 50, 100, 250, 500`, `repeats=10`); `mean_encode_s_per_doc` verified exact vs `(encode_mean_ms / 1000) / batch_size_docs`; NRTF labeled non-canonical. |
| **`ToycStyle_Fig02_SideBySide_EncodeVsDecode_CPUScaling`** | `375,836 B` | `151,142 B` | `40` | `0 / 0` | Separate Encode vs. Decode panels; footer explicitly flags that Phase 6 `RTF_FLAT` / `NRTF_0.1.0*` decode is legacy lossy symbol decode, not Phase 8 byte-exact decode. |
| **`ToycStyle_Fig03_PerCorpus_RTF_Version_Breakdown`** | `379,704 B` | `138,148 B` | `9` | `0 / 0` | Track A (`0.2.1 -> 0.3.0 -> 0.4.0`) across GSM8K, CPython Stdlib, MBPP (`repeat=5`); log decode scale includes callout warning that `0.2.1` (`54.71 MB/s`) is lossy symbol decode. |
| **`ToycStyle_Fig04_PerCorpus_NRTF_Prototype_Breakdown`** | `372,408 B` | `147,149 B` | `9` | `0 / 0` | Track B (`0.1.0* -> 0.2.0* -> 0.3.0*`) strictly separated & titled `NON_CANONICAL_INTERNAL_PROTOTYPE_*`. |
| **`ToycStyle_Fig05_BatchAmortization_Latency_vs_Throughput`** | `242,223 B` | `98,752 B` | `8` | `0 / 0` | Twin-axis plot on `BPE_2K_BATCH` CPython Stdlib: red curve `(encode_mean_ms/1000)/(batch_utf8_bytes/1024)` matches left axis; blue dashed curve matches `encode_mb_s`. |
| **`ToycStyle_Fig06_TimingVariance_Std_AcrossArms`** | `279,728 B` | `113,036 B` | `40` | `0 / 0` | `encode_sd_s` verified exact against `encode_sd_ms / 1000` (`repeats=10`). |
| **`ToycStyle_Fig07_Speedup_RelativeTo_Phase7Baseline`** | `254,068 B` | `126,093 B` | `6` | `0 / 0` | Independent Track A (`0.4.0 / 0.3.0`) & Track B (`0.3.0* / 0.2.0*`) speedup panels (`3.05x` RTF Stdlib decode; `3.97x` NRTF* Stdlib decode) vs dashed `1.0x` parity line. |
| **`ToycStyle_Fig08_ScalingSpeedup_RelativeTo_RTF_Baseline`** | `225,543 B` | `107,538 B` | `32` | `0 / 0` | Verified `(RTF_FLAT encode_mean_ms / arm encode_mean_ms)` matches `encode_speedup_vs_rtf` identically across `n=1..500`. |
| **`ToycStyle_Fig09_ResearchValidation_LM_BPB_And_TokensPerByte`** | `396,990 B` | `179,503 B` | `12` | `0 / 0` | Recomputed all 6 `test_bpb` means & SDs (`ddof=1`) from raw JSONs + `BYTE_260` Stdlib (`2.879 BPB`) from `remediated_statistical_summary.json`; explicitly separates `BPB` from `tok/B` and discloses unmatched params/epochs (`3.29M–13.08M`) & missing GSM8K/MBPP P8 LM. |
| **`ToycStyle_Fig10_RTF_vs_NRTF_Architecture_Flowchart`** | `282,275 B` | `140,763 B` | `4` | `0 / 0` | Verified clean separation (`ZERO CROSS-IMPORTS` divider) between Track A (`RTF 0.4.0`) and Track B (`NRTF 0.3.0*`). |

---

## 2. Visual Inspection & Cosmetic Corrections Applied

- All 10 rendered PNGs were opened and visually inspected:
  - Fixed legend placement overlap on `Fig01` and `Fig08` (`center` / `center left` inside clean plot whitespace), tuned `Fig02` Right panel legend to `(0.42, 0.58)` so zero points/curves clip, and widened the top input box on `Fig10` (`w=3.30`) so text fits completely cleanly.
  - All 10 `SVG` & `Source_Data/*.csv` files regenerated synchronously after visual fixes (`208/208` CSV rows re-checked, `0` errors).
