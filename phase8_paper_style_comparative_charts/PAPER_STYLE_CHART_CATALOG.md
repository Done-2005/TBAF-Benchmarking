# Paper-Style Comparative Chart Catalog (`phase8_paper_style_comparative_charts`)

10 charts styled visually after `toyc (2).pdf` (Figs 1-15) using only verified Phase 6 Remediation, Phase 7, and Phase 8 JSON/CSV observations (`0` errors across `208` CSV rows).

| Chart File | Reference Style | Source Dataset / JSON | Rows |
|---|---|---|---:|
| `ToycStyle_Fig01_AllArms_MeanEncodePerDoc_Stdlib` | `toyc` Fig 4 log-log curve | `remediated_cpu_scaling.json` | 48 |
| `ToycStyle_Fig02_SideBySide_EncodeVsDecode_CPUScaling` | `toyc` Fig 7 dual panel | `remediated_cpu_scaling.json` | 40 |
| `ToycStyle_Fig03_PerCorpus_RTF_Version_Breakdown` | `toyc` Figs 8-9 per-corpus | `phase8_benchmark_full.json` | 9 |
| `ToycStyle_Fig04_PerCorpus_NRTF_Prototype_Breakdown` | `toyc` Figs 10-11 (non-canon) | `phase8_benchmark_full.json` | 9 |
| `ToycStyle_Fig05_BatchAmortization_Latency_vs_Throughput` | `toyc` Fig 13 twin-axis | `remediated_cpu_scaling.json` | 8 |
| `ToycStyle_Fig06_TimingVariance_Std_AcrossArms` | `toyc` Fig 14 std variance | `remediated_cpu_scaling.json` | 40 |
| `ToycStyle_Fig07_Speedup_RelativeTo_Phase7Baseline` | `toyc` Fig 15 1x baseline | `phase8_benchmark_full.json` | 6 |
| `ToycStyle_Fig08_ScalingSpeedup_RelativeTo_RTF_Baseline` | `toyc` Fig 15 scaling curve | `remediated_cpu_scaling.json` | 32 |
| `ToycStyle_Fig09_ResearchValidation_LM_BPB_And_TokensPerByte` | Dual validation panel | P6/P7/P8 LM JSONs & `phase8_benchmark_full.json` | 12 |
| `ToycStyle_Fig10_RTF_vs_NRTF_Architecture_Flowchart` | `toyc` Figs 2-3 flowchart | Verified Track A/B architectures & benchmarks | 4 |
