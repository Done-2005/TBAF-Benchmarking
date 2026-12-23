use nrtf_v3_rs::{AwwCleanroomTokenizerV3, AwwTokenizerConfigV3, CANONICAL_STATUS, NrtfEncodeStats};
use rtf_v4_rs::{EncodeStats, RTFTokenizerV4, RtfConfig};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut h = Sha256::new();
    h.update(bytes);
    let dig = h.finalize();
    let mut s = String::with_capacity(64);
    for &b in &dig {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

fn load_jsonl_texts(path: &Path) -> Vec<String> {
    let raw = fs::read_to_string(path).expect("read jsonl");
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).expect("parse jsonl line");
            v["text"].as_str().expect("text field").to_string()
        })
        .collect()
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn stdev(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64;
    var.sqrt()
}

fn median(xs: &[f64]) -> f64 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = s.len() / 2;
    if s.len() % 2 == 0 {
        (s[mid - 1] + s[mid]) / 2.0
    } else {
        s[mid]
    }
}

fn p95(xs: &[f64]) -> f64 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((0.95 * s.len() as f64).ceil() as usize).clamp(1, s.len()) - 1;
    s[idx]
}

#[derive(Serialize)]
struct BenchSummaryRow {
    dataset: String,
    engine: String,
    governance_status: String,
    docs: usize,
    utf8_bytes: usize,
    total_tokens: usize,
    tokens_per_byte: f64,
    vocab_size: usize,
    vocab_utilization_pct: f64,
    oov_unk_count: usize,
    fallback_val_or_byte_tokens: usize,
    fallback_val_or_byte_pct: f64,
    effective_pair_fallback_tokens: usize,
    effective_pair_fallback_pct: f64,
    exact_byte_sha256_hits: usize,
    exact_byte_pct: f64,
    fit_seconds: f64,
    warmup: usize,
    repeats: usize,
    enc_mean_mb_s_decimal: f64,
    enc_sd_mb_s_decimal: f64,
    enc_median_mb_s_decimal: f64,
    enc_p95_s: f64,
    dec_mean_mb_s_decimal: f64,
    dec_sd_mb_s_decimal: f64,
    dec_median_mb_s_decimal: f64,
    dec_p95_s: f64,
}

fn main() {
    let ws = PathBuf::from(r"C:\Users\Done m s\RTF-V5");
    let ds_root = ws.join(r"TBAF_PHASE6_CONFIRMATORY_VALIDATION_001\datasets_prepared");
    let out_dir = ws.join(r"RTF_NRTF_RUST_ACCEL_001\results");
    fs::create_dir_all(&out_dir).expect("create results dir");

    let warmup = 2usize;
    let repeats = 10usize;
    let datasets = [
        ("gsm8k_main", "gsm8k"),
        ("cpython_stdlib", "cpython_stdlib"),
        ("mbpp_sanitized", "mbpp"),
    ];

    let mut summary_rows: Vec<BenchSummaryRow> = Vec::new();
    let mut raw_timings_csv = String::from("dataset,engine,operation,repeat_idx,utf8_bytes,elapsed_s,rate_mb_s_decimal\n");
    let mut per_doc_csv = String::from("dataset,engine,doc_idx,orig_bytes,dec_bytes,exact_equal,orig_sha256,dec_sha256\n");
    let mut anatomy_md = String::from("# Rust Token Anatomy & Fallback Diagnostics (Decimal MB/s, Full SHA-256 Logs)\n\n");
    anatomy_md.push_str("**Note:** Separate crates (`rtf_v4_rs` v0.4.1 and `nrtf_v3_rs` v0.3.1* non-canonical). Zero cross-imports. All rates are **decimal MB/s (`bytes / 1e6 / s`)**.\n\n");

    for (ds_name, ds_sub) in datasets {
        let train_docs = load_jsonl_texts(&ds_root.join(ds_sub).join("train.jsonl"));
        let test_docs = load_jsonl_texts(&ds_root.join(ds_sub).join("test.jsonl"));
        let total_bytes: usize = test_docs.iter().map(|d| d.len()).sum();
        let mb_dec = total_bytes as f64 / 1e6;

        // ---------------- TRACK A: RTF 0.4.1 (Rust) ----------------
        let t_fit = Instant::now();
        let mut rtf = RTFTokenizerV4::new(RtfConfig::default()).expect("rtf cfg");
        rtf.fit_texts(&train_docs).expect("rtf fit");
        let rtf_fit_s = t_fit.elapsed().as_secs_f64();

        let mut rtf_stats = EncodeStats::default();
        let mut rtf_encoded = Vec::with_capacity(test_docs.len());
        let mut rtf_used = HashSet::new();
        let mut rtf_unk = 0usize;
        let mut rtf_hits = 0usize;
        for (idx, d) in test_docs.iter().enumerate() {
            let ids = rtf.encode_text_with_stats(d, &mut rtf_stats).expect("rtf enc");
            for &id in &ids {
                rtf_used.insert(id);
                if id == rtf_v4_rs::UNK_ID {
                    rtf_unk += 1;
                }
            }
            let dec = rtf.decode_bytes(&ids, true, true).expect("rtf dec");
            let oh = sha256_hex(d.as_bytes());
            let dh = sha256_hex(&dec);
            let eq = dec == d.as_bytes() && oh == dh;
            if eq {
                rtf_hits += 1;
            }
            per_doc_csv.push_str(&format!("{ds_name},RTF_0_4_1_RUST,{idx},{},{},{eq},{oh},{dh}\n", d.len(), dec.len()));
            rtf_encoded.push(ids);
        }
        let rtf_tot_tok: usize = rtf_encoded.iter().map(|s| s.len()).sum();
        for _ in 0..warmup {
            for d in &test_docs {
                std::hint::black_box(rtf.encode_text(d).expect("rtf enc"));
            }
        }
        let mut rtf_enc_s = Vec::with_capacity(repeats);
        let mut rtf_enc_mbs = Vec::with_capacity(repeats);
        for r in 0..repeats {
            let t0 = Instant::now();
            for d in &test_docs {
                std::hint::black_box(rtf.encode_text(d).expect("rtf enc"));
            }
            let dt = t0.elapsed().as_secs_f64();
            let rate = mb_dec / dt;
            rtf_enc_s.push(dt);
            rtf_enc_mbs.push(rate);
            raw_timings_csv.push_str(&format!("{ds_name},RTF_0_4_1_RUST,encode,{r},{total_bytes},{dt:.9},{rate:.6}\n"));
        }
        for _ in 0..warmup {
            for ids in &rtf_encoded {
                std::hint::black_box(rtf.decode_bytes(ids, true, false).expect("rtf dec"));
            }
        }
        let mut rtf_dec_s = Vec::with_capacity(repeats);
        let mut rtf_dec_mbs = Vec::with_capacity(repeats);
        for r in 0..repeats {
            let t0 = Instant::now();
            for ids in &rtf_encoded {
                std::hint::black_box(rtf.decode_bytes(ids, true, false).expect("rtf dec"));
            }
            let dt = t0.elapsed().as_secs_f64();
            let rate = mb_dec / dt;
            rtf_dec_s.push(dt);
            rtf_dec_mbs.push(rate);
            raw_timings_csv.push_str(&format!("{ds_name},RTF_0_4_1_RUST,decode,{r},{total_bytes},{dt:.9},{rate:.6}\n"));
        }
        // Save RTF snapshot
        rtf.save(out_dir.join(format!("rtf_0_4_1_{ds_name}.json"))).expect("save rtf");
        println!(
            "[{ds_name:14}] RTF_0_4_1_RUST  | V={:5} util={:5.2}% | tok/B={:.4} | fb={:5.2}% (pairs {:5.2}%) | SHA256={}/{} | enc={:6.2} ± {:4.2} MB/s | dec={:6.2} ± {:4.2} MB/s",
            rtf.vocab_size(),
            100.0 * rtf_used.len() as f64 / rtf.vocab_size() as f64,
            rtf_tot_tok as f64 / total_bytes as f64,
            100.0 * rtf_stats.fallback_value_tokens as f64 / rtf_tot_tok as f64,
            100.0 * rtf_stats.fallback_pair_tokens as f64 / rtf_tot_tok as f64,
            rtf_hits,
            test_docs.len(),
            mean(&rtf_enc_mbs), stdev(&rtf_enc_mbs),
            mean(&rtf_dec_mbs), stdev(&rtf_dec_mbs),
        );
        summary_rows.push(BenchSummaryRow {
            dataset: ds_name.into(),
            engine: "RTF_0_4_1_RUST".into(),
            governance_status: "RTF_V0_4_1_RUST_PORT_OF_BOUNDED_PATCH".into(),
            docs: test_docs.len(),
            utf8_bytes: total_bytes,
            total_tokens: rtf_tot_tok,
            tokens_per_byte: rtf_tot_tok as f64 / total_bytes as f64,
            vocab_size: rtf.vocab_size(),
            vocab_utilization_pct: 100.0 * rtf_used.len() as f64 / rtf.vocab_size() as f64,
            oov_unk_count: rtf_unk,
            fallback_val_or_byte_tokens: rtf_stats.fallback_value_tokens,
            fallback_val_or_byte_pct: 100.0 * rtf_stats.fallback_value_tokens as f64 / rtf_tot_tok as f64,
            effective_pair_fallback_tokens: rtf_stats.fallback_pair_tokens,
            effective_pair_fallback_pct: 100.0 * rtf_stats.fallback_pair_tokens as f64 / rtf_tot_tok as f64,
            exact_byte_sha256_hits: rtf_hits,
            exact_byte_pct: 100.0 * rtf_hits as f64 / test_docs.len() as f64,
            fit_seconds: rtf_fit_s,
            warmup,
            repeats,
            enc_mean_mb_s_decimal: mean(&rtf_enc_mbs),
            enc_sd_mb_s_decimal: stdev(&rtf_enc_mbs),
            enc_median_mb_s_decimal: median(&rtf_enc_mbs),
            enc_p95_s: p95(&rtf_enc_s),
            dec_mean_mb_s_decimal: mean(&rtf_dec_mbs),
            dec_sd_mb_s_decimal: stdev(&rtf_dec_mbs),
            dec_median_mb_s_decimal: median(&rtf_dec_mbs),
            dec_p95_s: p95(&rtf_dec_s),
        });

        anatomy_md.push_str(&format!("## {ds_name} ({} docs, {total_bytes} bytes)\n\n", test_docs.len()));
        anatomy_md.push_str(&format!(
            "### RTF 0.4.1 (Rust) — `{rtf_tot_tok}` tokens (`{:.4} tok/B`)\n- `T:` = `{}` | `R:` = `{}` (`{:.2}%`) | `V:` = `{}` | `EOS:` = `{}`\n- `WHITESPACE` pair tokens = `{}` (`{:.2}%` of total tokens)\n- `UTF8_BYTE` fallback `V:B_xx` = `{}` (`{:.2}%`) → **`(R, V)` pair tokens = `{}` (`{:.2}%` of total tokens)**\n",
            rtf_tot_tok as f64 / total_bytes as f64,
            rtf_stats.t_tokens,
            rtf_stats.r_tokens,
            100.0 * rtf_stats.r_tokens as f64 / rtf_tot_tok as f64,
            rtf_stats.v_tokens,
            rtf_stats.eos_tokens,
            rtf_stats.ws_pair_tokens,
            100.0 * rtf_stats.ws_pair_tokens as f64 / rtf_tot_tok as f64,
            rtf_stats.fallback_value_tokens,
            100.0 * rtf_stats.fallback_value_tokens as f64 / rtf_tot_tok as f64,
            rtf_stats.fallback_pair_tokens,
            100.0 * rtf_stats.fallback_pair_tokens as f64 / rtf_tot_tok as f64,
        ));
        let mut roles: Vec<_> = rtf_stats.role_counts.iter().collect();
        roles.sort_by(|a, b| b.1.cmp(a.1));
        anatomy_md.push_str("- Top non-fallback roles: ");
        for (i, (k, v)) in roles.iter().take(8).enumerate() {
            if i > 0 { anatomy_md.push_str(", "); }
            anatomy_md.push_str(&format!("`{k}` ({v})"));
        }
        anatomy_md.push('\n');
        let mut fb_roles: Vec<_> = rtf_stats.fallback_by_role.iter().collect();
        fb_roles.sort_by(|a, b| b.1.cmp(a.1));
        anatomy_md.push_str("- Fallback `V:B_xx` bytes by triggering role: ");
        for (i, (k, v)) in fb_roles.iter().take(8).enumerate() {
            if i > 0 { anatomy_md.push_str(", "); }
            anatomy_md.push_str(&format!("`{k}` ({v})"));
        }
        anatomy_md.push_str("\n\n");

        // ---------------- TRACK B: NRTF 0.3.1* (Rust, non-canonical) ----------------
        let t_fit = Instant::now();
        let mut nrtf = AwwCleanroomTokenizerV3::new(AwwTokenizerConfigV3::default()).expect("nrtf cfg");
        nrtf.fit(&train_docs).expect("nrtf fit");
        let nrtf_fit_s = t_fit.elapsed().as_secs_f64();

        let mut nrtf_stats = NrtfEncodeStats::default();
        let mut nrtf_encoded = Vec::with_capacity(test_docs.len());
        let mut nrtf_used = HashSet::new();
        let mut nrtf_unk = 0usize;
        let mut nrtf_hits = 0usize;
        for (idx, d) in test_docs.iter().enumerate() {
            let ids = nrtf.encode_with_stats(d, true, &mut nrtf_stats).expect("nrtf enc");
            for &id in &ids {
                nrtf_used.insert(id);
                if id == nrtf_v3_rs::UNK {
                    nrtf_unk += 1;
                }
            }
            let dec = nrtf.decode_bytes(&ids, true, true, true).expect("nrtf dec");
            let oh = sha256_hex(d.as_bytes());
            let dh = sha256_hex(&dec);
            let eq = dec == d.as_bytes() && oh == dh;
            if eq {
                nrtf_hits += 1;
            }
            per_doc_csv.push_str(&format!("{ds_name},NRTF_0_3_1_RUST,{idx},{},{},{eq},{oh},{dh}\n", d.len(), dec.len()));
            nrtf_encoded.push(ids);
        }
        let nrtf_tot_tok: usize = nrtf_encoded.iter().map(|s| s.len()).sum();
        for _ in 0..warmup {
            for d in &test_docs {
                std::hint::black_box(nrtf.encode(d, true).expect("nrtf enc"));
            }
        }
        let mut nrtf_enc_s = Vec::with_capacity(repeats);
        let mut nrtf_enc_mbs = Vec::with_capacity(repeats);
        for r in 0..repeats {
            let t0 = Instant::now();
            for d in &test_docs {
                std::hint::black_box(nrtf.encode(d, true).expect("nrtf enc"));
            }
            let dt = t0.elapsed().as_secs_f64();
            let rate = mb_dec / dt;
            nrtf_enc_s.push(dt);
            nrtf_enc_mbs.push(rate);
            raw_timings_csv.push_str(&format!("{ds_name},NRTF_0_3_1_RUST,encode,{r},{total_bytes},{dt:.9},{rate:.6}\n"));
        }
        for _ in 0..warmup {
            for ids in &nrtf_encoded {
                std::hint::black_box(nrtf.decode_bytes(ids, true, true, true).expect("nrtf dec"));
            }
        }
        let mut nrtf_dec_s = Vec::with_capacity(repeats);
        let mut nrtf_dec_mbs = Vec::with_capacity(repeats);
        for r in 0..repeats {
            let t0 = Instant::now();
            for ids in &nrtf_encoded {
                std::hint::black_box(nrtf.decode_bytes(ids, true, true, true).expect("nrtf dec"));
            }
            let dt = t0.elapsed().as_secs_f64();
            let rate = mb_dec / dt;
            nrtf_dec_s.push(dt);
            nrtf_dec_mbs.push(rate);
            raw_timings_csv.push_str(&format!("{ds_name},NRTF_0_3_1_RUST,decode,{r},{total_bytes},{dt:.9},{rate:.6}\n"));
        }
        nrtf.save(out_dir.join(format!("nrtf_0_3_1_{ds_name}.json"))).expect("save nrtf");
        println!(
            "[{ds_name:14}] NRTF_0_3_1_RUST | V={:5} util={:5.2}% | tok/B={:.4} | fb={:5.2}%                | SHA256={}/{} | enc={:6.2} ± {:4.2} MB/s | dec={:6.2} ± {:4.2} MB/s",
            nrtf.vocab_size(),
            100.0 * nrtf_used.len() as f64 / nrtf.vocab_size() as f64,
            nrtf_tot_tok as f64 / total_bytes as f64,
            100.0 * nrtf_stats.byte_fallback_tokens as f64 / nrtf_tot_tok as f64,
            nrtf_hits,
            test_docs.len(),
            mean(&nrtf_enc_mbs), stdev(&nrtf_enc_mbs),
            mean(&nrtf_dec_mbs), stdev(&nrtf_dec_mbs),
        );
        summary_rows.push(BenchSummaryRow {
            dataset: ds_name.into(),
            engine: "NRTF_0_3_1_RUST".into(),
            governance_status: CANONICAL_STATUS.into(),
            docs: test_docs.len(),
            utf8_bytes: total_bytes,
            total_tokens: nrtf_tot_tok,
            tokens_per_byte: nrtf_tot_tok as f64 / total_bytes as f64,
            vocab_size: nrtf.vocab_size(),
            vocab_utilization_pct: 100.0 * nrtf_used.len() as f64 / nrtf.vocab_size() as f64,
            oov_unk_count: nrtf_unk,
            fallback_val_or_byte_tokens: nrtf_stats.byte_fallback_tokens,
            fallback_val_or_byte_pct: 100.0 * nrtf_stats.byte_fallback_tokens as f64 / nrtf_tot_tok as f64,
            effective_pair_fallback_tokens: nrtf_stats.byte_fallback_tokens,
            effective_pair_fallback_pct: 100.0 * nrtf_stats.byte_fallback_tokens as f64 / nrtf_tot_tok as f64,
            exact_byte_sha256_hits: nrtf_hits,
            exact_byte_pct: 100.0 * nrtf_hits as f64 / test_docs.len() as f64,
            fit_seconds: nrtf_fit_s,
            warmup,
            repeats,
            enc_mean_mb_s_decimal: mean(&nrtf_enc_mbs),
            enc_sd_mb_s_decimal: stdev(&nrtf_enc_mbs),
            enc_median_mb_s_decimal: median(&nrtf_enc_mbs),
            enc_p95_s: p95(&nrtf_enc_s),
            dec_mean_mb_s_decimal: mean(&nrtf_dec_mbs),
            dec_sd_mb_s_decimal: stdev(&nrtf_dec_mbs),
            dec_median_mb_s_decimal: median(&nrtf_dec_mbs),
            dec_p95_s: p95(&nrtf_dec_s),
        });

        anatomy_md.push_str(&format!(
            "### NRTF 0.3.1* (Rust, non-canonical) — `{nrtf_tot_tok}` tokens (`{:.4} tok/B`)\n- Direct span hits = `{}` (`{:.2}%`, incl. `{}` whitespace spans) | Subchunk hits = `{}` (`{:.2}%`) | `<0x..>` fallback bytes = `{}` (`{:.2}%`) | `EOS` = `{}`\n",
            nrtf_tot_tok as f64 / total_bytes as f64,
            nrtf_stats.direct_span_hits,
            100.0 * nrtf_stats.direct_span_hits as f64 / nrtf_tot_tok as f64,
            nrtf_stats.ws_span_hits,
            nrtf_stats.subchunk_hits,
            100.0 * nrtf_stats.subchunk_hits as f64 / nrtf_tot_tok as f64,
            nrtf_stats.byte_fallback_tokens,
            100.0 * nrtf_stats.byte_fallback_tokens as f64 / nrtf_tot_tok as f64,
            nrtf_stats.eos_tokens,
        ));
        let mut fbc: Vec<_> = nrtf_stats.fallback_by_class.iter().collect();
        fbc.sort_by(|a, b| b.1.cmp(a.1));
        anatomy_md.push_str("- Fallback `<0x..>` bytes by span class: ");
        for (i, (k, v)) in fbc.iter().enumerate() {
            if i > 0 { anatomy_md.push_str(", "); }
            anatomy_md.push_str(&format!("`{k}` ({v})"));
        }
        anatomy_md.push_str("\n\n");
    }

    fs::write(out_dir.join("raw_repeat_timings.csv"), raw_timings_csv).expect("write raw timings");
    fs::write(out_dir.join("per_doc_reconstruction_hashes.csv"), per_doc_csv).expect("write per doc hashes");
    fs::write(out_dir.join("token_anatomy_report.md"), anatomy_md).expect("write anatomy");
    let sum_json = serde_json::to_string_pretty(&summary_rows).expect("serialize summary");
    fs::File::create(out_dir.join("benchmark_summary.json"))
        .expect("create summary json")
        .write_all(sum_json.as_bytes())
        .expect("write summary json");

    println!("\nWrote results to {}", out_dir.display());
}
