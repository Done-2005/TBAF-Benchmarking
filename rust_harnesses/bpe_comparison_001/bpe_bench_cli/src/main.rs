use bpe_2k_rs::{Bpe2kTokenizer, CANONICAL_STATUS as BPE_STATUS, UNK as BPE_UNK};
use nrtf_v3_rs::{
    AwwCleanroomTokenizerV3, AwwTokenizerConfigV3, CANONICAL_STATUS as NRTF_STATUS,
    NrtfEncodeStats, UNK as NRTF_UNK,
};
use rtf_v4_rs::{EncodeStats, RTFTokenizerV4, RtfConfig, UNK_ID as RTF_UNK};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const CTX: usize = 256;
const WARMUP: usize = 2;
const REPEATS: usize = 10;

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

fn hash_token_vecs_u32(vecs: &[Vec<u32>]) -> String {
    let mut h = Sha256::new();
    for v in vecs {
        h.update((v.len() as u64).to_le_bytes());
        for &id in v {
            h.update(id.to_le_bytes());
        }
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let dig = h.finalize();
    let mut s = String::with_capacity(64);
    for &b in &dig {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

fn hash_token_vecs_usize(vecs: &[Vec<usize>]) -> String {
    let mut h = Sha256::new();
    for v in vecs {
        h.update((v.len() as u64).to_le_bytes());
        for &id in v {
            h.update((id as u64).to_le_bytes());
        }
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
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

/// Exact replica of `run_phase6.py::chunk_ids`
fn chunk_ids_u32(ids: &[u32], ctx: usize) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    if ids.len() < 2 {
        return out;
    }
    let mut i = 0usize;
    while i < ids.len() - 1 {
        let end = (i + ctx).min(ids.len());
        if end - i >= 2 {
            out.push(ids[i..end].to_vec());
        }
        i += ctx;
    }
    out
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

fn min_val(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::INFINITY, f64::min)
}

fn max_val(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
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

#[derive(Serialize)]
struct ParityCheckRecord {
    dataset: String,
    expected_vocab_size: usize,
    actual_vocab_size: usize,
    vocab_match: bool,
    expected_test_raw_tokens: usize,
    actual_test_raw_tokens: usize,
    raw_token_count_match: bool,
    expected_test_chunks: Option<usize>,
    actual_test_chunks: Option<usize>,
    exact_chunk_mismatches: Option<usize>,
    exact_token_id_parity: Option<bool>,
    exact_byte_reconstruction_hits: usize,
    total_docs: usize,
    note: String,
}

#[derive(Serialize)]
struct SummaryRow {
    dataset: String,
    tokenizer: String,
    governance_status: String,
    docs: usize,
    utf8_bytes: usize,
    utf8_chars: usize,
    total_tokens: usize,
    tokens_per_byte: f64,
    bytes_per_token: f64,
    tokens_per_char: f64,
    vocab_size: usize,
    used_vocab_ids: usize,
    vocab_utilization_pct: f64,
    oov_unk_count: usize,
    fallback_count: usize,
    fallback_pct: f64,
    effective_pair_fallback_count: usize,
    effective_pair_fallback_pct: f64,
    fallback_semantics: String,
    fit_seconds: f64,
    warmup: usize,
    repeats: usize,
    enc_mean_s: f64,
    enc_sd_s: f64,
    enc_min_s: f64,
    enc_max_s: f64,
    enc_mean_mb_s_decimal: f64,
    enc_sd_mb_s_decimal: f64,
    enc_min_mb_s_decimal: f64,
    enc_max_mb_s_decimal: f64,
    enc_median_mb_s_decimal: f64,
    dec_mean_s: f64,
    dec_sd_s: f64,
    dec_min_s: f64,
    dec_max_s: f64,
    dec_mean_mb_s_decimal: f64,
    dec_sd_mb_s_decimal: f64,
    dec_min_mb_s_decimal: f64,
    dec_max_mb_s_decimal: f64,
    dec_median_mb_s_decimal: f64,
    exact_byte_matches: usize,
    exact_byte_pct: f64,
    determinism_all_repeats_exact: bool,
    ref_encoded_sha256: String,
}

#[derive(Serialize)]
struct TokenEffRow {
    dataset: String,
    tokenizer: String,
    docs: usize,
    utf8_bytes: usize,
    utf8_chars: usize,
    total_tokens: usize,
    tokens_per_byte: f64,
    bytes_per_token: f64,
    tokens_per_char: f64,
    vocab_size: usize,
    used_vocab_ids: usize,
    vocab_utilization_pct: f64,
    oov_unk_count: usize,
    fallback_count: usize,
    fallback_pct: f64,
    effective_pair_fallback_count: usize,
    effective_pair_fallback_pct: f64,
    structural_or_special_tokens: usize,
    structural_or_special_pct: f64,
    ws_tokens: usize,
    ws_pct: f64,
    semantics_note: String,
}

fn verify_bpe_against_phase6(
    ds_name: &str,
    bpe: &Bpe2kTokenizer,
    encoded: &[Vec<u32>],
    decoded_hits: usize,
    total_docs: usize,
    scratch_dir: &Path,
) -> ParityCheckRecord {
    let (exp_vocab, exp_test_tok, ref_chunks_file): (usize, usize, Option<&str>) = match ds_name {
        "gsm8k_main" => (2048, 252689, Some("gsm8k_main__BPE_2K_test_chunks.json")),
        "cpython_stdlib" => (2048, 429391, Some("cpython_stdlib__BPE_2K_test_chunks.json")),
        "mbpp_sanitized" => (1880, 49402, None),
        _ => panic!("unknown dataset {ds_name}"),
    };
    let actual_vocab = bpe.vocab_size();
    let actual_tok: usize = encoded.iter().map(|v| v.len()).sum();

    let (exp_n_chunks, act_n_chunks, mismatches, parity_ok, note) = if let Some(fname) = ref_chunks_file {
        let p = scratch_dir.join(fname);
        if p.exists() {
            let raw = fs::read_to_string(&p).expect("read p6 ref chunks");
            let expected_chunks: Vec<Vec<u32>> = serde_json::from_str(&raw).expect("parse ref chunks");
            let mut actual_chunks = Vec::new();
            for seq in encoded {
                actual_chunks.extend(chunk_ids_u32(seq, CTX));
            }
            let max_len = expected_chunks.len().max(actual_chunks.len());
            let mut mism = 0usize;
            for i in 0..max_len {
                match (expected_chunks.get(i), actual_chunks.get(i)) {
                    (Some(a), Some(b)) if a == b => {}
                    (Some(a), Some(b)) => {
                        if mism < 3 {
                            eprintln!("  [PARITY MISMATCH] {ds_name} chunk {i}: exp_len={} act_len={} exp[..8]={:?} act[..8]={:?}",
                                a.len(), b.len(), &a[..a.len().min(8)], &b[..b.len().min(8)]);
                        }
                        mism += 1;
                    }
                    _ => mism += 1,
                }
            }
            (
                Some(expected_chunks.len()),
                Some(actual_chunks.len()),
                Some(mism),
                Some(mism == 0),
                format!("Compared against Phase 6 cache encoded_splits.pkl test chunks ({fname})"),
            )
        } else {
            (None, None, None, None, "Scratch ref chunk file not found; count-only check".into())
        }
    } else {
        (
            None,
            None,
            None,
            None,
            "No Phase 6 encoded_splits.pkl retained for mbpp_sanitized; verified against tokenizer_benchmark_results.json (V=1880, test_tokens=49402)".into(),
        )
    };

    ParityCheckRecord {
        dataset: ds_name.into(),
        expected_vocab_size: exp_vocab,
        actual_vocab_size: actual_vocab,
        vocab_match: actual_vocab == exp_vocab,
        expected_test_raw_tokens: exp_test_tok,
        actual_test_raw_tokens: actual_tok,
        raw_token_count_match: actual_tok == exp_test_tok,
        expected_test_chunks: exp_n_chunks,
        actual_test_chunks: act_n_chunks,
        exact_chunk_mismatches: mismatches,
        exact_token_id_parity: parity_ok,
        exact_byte_reconstruction_hits: decoded_hits,
        total_docs,
        note,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let verify_only = args.iter().any(|a| a == "--verify-only");

    let ws = PathBuf::from(r"C:\Users\Done m s\RTF-V5");
    let ds_root = ws.join(r"TBAF_PHASE6_CONFIRMATORY_VALIDATION_001\datasets_prepared");
    let out_dir = ws.join(r"RTF_NRTF_RUST_BPE_BENCHMARK_001");
    let snap_dir = out_dir.join("snapshots");
    let scratch_dir = PathBuf::from(
        r"C:\Users\Done m s\.gemini\antigravity\brain\c49499cb-186c-40cb-abb0-3ba4a7a6aea9\scratch",
    );

    fs::create_dir_all(&snap_dir).expect("create output dirs");

    let datasets = [
        ("gsm8k_main", "gsm8k"),
        ("cpython_stdlib", "cpython_stdlib"),
        ("mbpp_sanitized", "mbpp"),
    ];

    let mut parity_records: Vec<ParityCheckRecord> = Vec::new();
    let mut bpe_models: Vec<(&str, Bpe2kTokenizer, f64, Vec<Vec<u32>>)> = Vec::new();

    println!("=== PHASE A: BPE_2K Exact Phase 6 Parity Verification Gate ===");
    let mut all_parity_ok = true;
    for (ds_name, ds_sub) in datasets {
        let train_docs = load_jsonl_texts(&ds_root.join(ds_sub).join("train.jsonl"));
        let test_docs = load_jsonl_texts(&ds_root.join(ds_sub).join("test.jsonl"));
        let t_fit = Instant::now();
        let mut bpe = Bpe2kTokenizer::default_2k();
        bpe.fit(&train_docs).expect("bpe fit");
        let fit_s = t_fit.elapsed().as_secs_f64();

        let mut encoded = Vec::with_capacity(test_docs.len());
        let mut hits = 0usize;
        for d in &test_docs {
            let ids = bpe.encode(d).expect("bpe enc");
            let dec = bpe.decode_bytes(&ids).expect("bpe dec");
            if dec == d.as_bytes() {
                hits += 1;
            }
            encoded.push(ids);
        }

        let rec = verify_bpe_against_phase6(ds_name, &bpe, &encoded, hits, test_docs.len(), &scratch_dir);
        let ok = rec.vocab_match
            && rec.raw_token_count_match
            && rec.exact_token_id_parity.unwrap_or(true)
            && rec.exact_byte_reconstruction_hits == rec.total_docs;
        println!(
            "[{ds_name:14}] V={}/{} (match={}) | test_tok={}/{} (match={}) | chunk_mism={:?} | exact_byte={}/{} | fit={:.4}s | GATE={}",
            rec.actual_vocab_size,
            rec.expected_vocab_size,
            rec.vocab_match,
            rec.actual_test_raw_tokens,
            rec.expected_test_raw_tokens,
            rec.raw_token_count_match,
            rec.exact_chunk_mismatches,
            rec.exact_byte_reconstruction_hits,
            rec.total_docs,
            fit_s,
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            all_parity_ok = false;
        }
        parity_records.push(rec);
        bpe.save(snap_dir.join(format!("bpe_2k_{ds_name}_tokenizer.json")))
            .expect("save bpe snapshot");
        bpe_models.push((ds_name, bpe, fit_s, encoded));
    }

    fs::write(
        out_dir.join("bpe_2k_parity_check.json"),
        serde_json::to_string_pretty(&parity_records).expect("serialize parity"),
    )
    .expect("write parity json");

    if !all_parity_ok {
        eprintln!("STOP: BPE_2K parity gate FAILED against Phase 6 reference. Halting before benchmark.");
        std::process::exit(2);
    }
    println!("=== BPE_2K PARITY GATE: ALL 3 DATASETS PASSED ===\n");
    if verify_only {
        return;
    }

    println!("=== PHASE B: Unified 3-Tokenizer Release Benchmark (warmup={WARMUP}, repeats={REPEATS}, decimal MB/s) ===");

    let mut summary_rows: Vec<SummaryRow> = Vec::new();
    let mut eff_rows: Vec<TokenEffRow> = Vec::new();
    let mut raw_csv = String::from(
        "dataset,tokenizer,operation,repeat_idx,utf8_bytes,elapsed_s,rate_mb_s_decimal,determinism_match_ref\n",
    );
    let mut recon_csv = String::from(
        "dataset,tokenizer,doc_idx,orig_bytes,dec_bytes,exact_equal,orig_sha256,dec_sha256\n",
    );
    let mut anatomy_meta: Vec<serde_json::Value> = Vec::new();

    for (ds_idx, (ds_name, ds_sub)) in datasets.iter().enumerate() {
        let train_docs = load_jsonl_texts(&ds_root.join(ds_sub).join("train.jsonl"));
        let test_docs = load_jsonl_texts(&ds_root.join(ds_sub).join("test.jsonl"));
        let total_bytes: usize = test_docs.iter().map(|d| d.len()).sum();
        let total_chars: usize = test_docs.iter().map(|d| d.chars().count()).sum();
        let mb_dec = total_bytes as f64 / 1_000_000.0;

        // Precompute original SHA-256 once (identical bytes across all 3 arms)
        let orig_hashes: Vec<String> = test_docs.iter().map(|d| sha256_hex(d.as_bytes())).collect();

        // ---------------- 1. RTF 0.4.1 (Rust) ----------------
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
                if id == RTF_UNK {
                    rtf_unk += 1;
                }
            }
            let dec = rtf.decode_bytes(&ids, true, true).expect("rtf dec");
            let dh = sha256_hex(&dec);
            let eq = dec == d.as_bytes() && dh == orig_hashes[idx];
            if eq {
                rtf_hits += 1;
            } else {
                eprintln!("[RECON MISMATCH] {ds_name} RTF_0_4_1_RUST doc={idx} orig={} dec={}", d.len(), dec.len());
            }
            recon_csv.push_str(&format!(
                "{ds_name},RTF_0_4_1_RUST,{idx},{},{},{eq},{},{dh}\n",
                d.len(),
                dec.len(),
                orig_hashes[idx]
            ));
            rtf_encoded.push(ids);
        }
        let rtf_ref_hash = hash_token_vecs_usize(&rtf_encoded);
        let rtf_tot_tok: usize = rtf_encoded.iter().map(|s| s.len()).sum();

        for _ in 0..WARMUP {
            for d in &test_docs {
                std::hint::black_box(rtf.encode_text(d).expect("rtf enc"));
            }
        }
        let mut rtf_enc_s = Vec::with_capacity(REPEATS);
        let mut rtf_enc_mbs = Vec::with_capacity(REPEATS);
        let mut rtf_det_ok = true;
        let mut rep_enc_buf: Vec<Vec<usize>> = Vec::with_capacity(test_docs.len());
        for r in 0..REPEATS {
            rep_enc_buf.clear();
            let t0 = Instant::now();
            for d in &test_docs {
                rep_enc_buf.push(rtf.encode_text(d).expect("rtf enc"));
            }
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&rep_enc_buf);
            let rate = mb_dec / dt;
            let det = hash_token_vecs_usize(&rep_enc_buf) == rtf_ref_hash;
            if !det {
                rtf_det_ok = false;
            }
            rtf_enc_s.push(dt);
            rtf_enc_mbs.push(rate);
            raw_csv.push_str(&format!("{ds_name},RTF_0_4_1_RUST,encode,{r},{total_bytes},{dt:.9},{rate:.6},{det}\n"));
        }

        for _ in 0..WARMUP {
            for ids in &rtf_encoded {
                std::hint::black_box(rtf.decode_bytes(ids, true, true).expect("rtf dec"));
            }
        }
        let mut rtf_dec_s = Vec::with_capacity(REPEATS);
        let mut rtf_dec_mbs = Vec::with_capacity(REPEATS);
        let mut rep_dec_buf: Vec<Vec<u8>> = Vec::with_capacity(test_docs.len());
        for r in 0..REPEATS {
            rep_dec_buf.clear();
            let t0 = Instant::now();
            for ids in &rtf_encoded {
                rep_dec_buf.push(rtf.decode_bytes(ids, true, true).expect("rtf dec"));
            }
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&rep_dec_buf);
            let rate = mb_dec / dt;
            let det = rep_dec_buf
                .iter()
                .zip(test_docs.iter())
                .all(|(dec, d)| dec.as_slice() == d.as_bytes());
            if !det {
                rtf_det_ok = false;
            }
            rtf_dec_s.push(dt);
            rtf_dec_mbs.push(rate);
            raw_csv.push_str(&format!("{ds_name},RTF_0_4_1_RUST,decode,{r},{total_bytes},{dt:.9},{rate:.6},{det}\n"));
        }

        let rtf_struct = rtf_stats.t_tokens + rtf_stats.r_tokens + rtf_stats.eos_tokens;
        println!(
            "[{ds_name:14}] RTF_0_4_1_RUST  | V={:5} util={:5.2}% | tok={:7} ({:.4} tok/B) | fb={:5.2}% (pairs {:5.2}%) | enc={:6.2}±{:4.2} MB/s | dec={:6.2}±{:4.2} MB/s | exact={}/{} det={rtf_det_ok}",
            rtf.vocab_size(),
            100.0 * rtf_used.len() as f64 / rtf.vocab_size() as f64,
            rtf_tot_tok,
            rtf_tot_tok as f64 / total_bytes as f64,
            100.0 * rtf_stats.fallback_value_tokens as f64 / rtf_tot_tok as f64,
            100.0 * rtf_stats.fallback_pair_tokens as f64 / rtf_tot_tok as f64,
            mean(&rtf_enc_mbs), stdev(&rtf_enc_mbs),
            mean(&rtf_dec_mbs), stdev(&rtf_dec_mbs),
            rtf_hits, test_docs.len(),
        );
        summary_rows.push(SummaryRow {
            dataset: (*ds_name).into(),
            tokenizer: "RTF_0_4_1_RUST".into(),
            governance_status: "RTF_V0_4_1_RUST_PORT_OF_BOUNDED_PATCH (canonical remains RTF 0.2.1)".into(),
            docs: test_docs.len(),
            utf8_bytes: total_bytes,
            utf8_chars: total_chars,
            total_tokens: rtf_tot_tok,
            tokens_per_byte: rtf_tot_tok as f64 / total_bytes as f64,
            bytes_per_token: total_bytes as f64 / rtf_tot_tok as f64,
            tokens_per_char: rtf_tot_tok as f64 / total_chars as f64,
            vocab_size: rtf.vocab_size(),
            used_vocab_ids: rtf_used.len(),
            vocab_utilization_pct: 100.0 * rtf_used.len() as f64 / rtf.vocab_size() as f64,
            oov_unk_count: rtf_unk,
            fallback_count: rtf_stats.fallback_value_tokens,
            fallback_pct: 100.0 * rtf_stats.fallback_value_tokens as f64 / rtf_tot_tok as f64,
            effective_pair_fallback_count: rtf_stats.fallback_pair_tokens,
            effective_pair_fallback_pct: 100.0 * rtf_stats.fallback_pair_tokens as f64 / rtf_tot_tok as f64,
            fallback_semantics: "V:B_xx byte-value atoms only; each unseen byte emits 2 tokens (R:UTF8_BYTE + V:B_xx)".into(),
            fit_seconds: rtf_fit_s,
            warmup: WARMUP,
            repeats: REPEATS,
            enc_mean_s: mean(&rtf_enc_s),
            enc_sd_s: stdev(&rtf_enc_s),
            enc_min_s: min_val(&rtf_enc_s),
            enc_max_s: max_val(&rtf_enc_s),
            enc_mean_mb_s_decimal: mean(&rtf_enc_mbs),
            enc_sd_mb_s_decimal: stdev(&rtf_enc_mbs),
            enc_min_mb_s_decimal: min_val(&rtf_enc_mbs),
            enc_max_mb_s_decimal: max_val(&rtf_enc_mbs),
            enc_median_mb_s_decimal: median(&rtf_enc_mbs),
            dec_mean_s: mean(&rtf_dec_s),
            dec_sd_s: stdev(&rtf_dec_s),
            dec_min_s: min_val(&rtf_dec_s),
            dec_max_s: max_val(&rtf_dec_s),
            dec_mean_mb_s_decimal: mean(&rtf_dec_mbs),
            dec_sd_mb_s_decimal: stdev(&rtf_dec_mbs),
            dec_min_mb_s_decimal: min_val(&rtf_dec_mbs),
            dec_max_mb_s_decimal: max_val(&rtf_dec_mbs),
            dec_median_mb_s_decimal: median(&rtf_dec_mbs),
            exact_byte_matches: rtf_hits,
            exact_byte_pct: 100.0 * rtf_hits as f64 / test_docs.len() as f64,
            determinism_all_repeats_exact: rtf_det_ok,
            ref_encoded_sha256: rtf_ref_hash,
        });
        eff_rows.push(TokenEffRow {
            dataset: (*ds_name).into(),
            tokenizer: "RTF_0_4_1_RUST".into(),
            docs: test_docs.len(),
            utf8_bytes: total_bytes,
            utf8_chars: total_chars,
            total_tokens: rtf_tot_tok,
            tokens_per_byte: rtf_tot_tok as f64 / total_bytes as f64,
            bytes_per_token: total_bytes as f64 / rtf_tot_tok as f64,
            tokens_per_char: rtf_tot_tok as f64 / total_chars as f64,
            vocab_size: rtf.vocab_size(),
            used_vocab_ids: rtf_used.len(),
            vocab_utilization_pct: 100.0 * rtf_used.len() as f64 / rtf.vocab_size() as f64,
            oov_unk_count: rtf_unk,
            fallback_count: rtf_stats.fallback_value_tokens,
            fallback_pct: 100.0 * rtf_stats.fallback_value_tokens as f64 / rtf_tot_tok as f64,
            effective_pair_fallback_count: rtf_stats.fallback_pair_tokens,
            effective_pair_fallback_pct: 100.0 * rtf_stats.fallback_pair_tokens as f64 / rtf_tot_tok as f64,
            structural_or_special_tokens: rtf_struct,
            structural_or_special_pct: 100.0 * rtf_struct as f64 / rtf_tot_tok as f64,
            ws_tokens: rtf_stats.ws_pair_tokens,
            ws_pct: 100.0 * rtf_stats.ws_pair_tokens as f64 / rtf_tot_tok as f64,
            semantics_note: "Structured [T,R,V] stream; structural = T:+R:+EOS; ws = WHITESPACE (R,V) pairs; fallback = 2x pair".into(),
        });
        anatomy_meta.push(serde_json::json!({
            "dataset": ds_name,
            "tokenizer": "RTF_0_4_1_RUST",
            "t_tokens": rtf_stats.t_tokens,
            "r_tokens": rtf_stats.r_tokens,
            "v_tokens": rtf_stats.v_tokens,
            "eos_tokens": rtf_stats.eos_tokens,
            "ws_pair_tokens": rtf_stats.ws_pair_tokens,
            "fallback_value_tokens": rtf_stats.fallback_value_tokens,
            "fallback_pair_tokens": rtf_stats.fallback_pair_tokens,
            "fallback_by_role": rtf_stats.fallback_by_role,
        }));

        // ---------------- 2. NRTF 0.3.1* (Rust, non-canonical) ----------------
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
                if id == NRTF_UNK {
                    nrtf_unk += 1;
                }
            }
            let dec = nrtf.decode_bytes(&ids, true, true, true).expect("nrtf dec");
            let dh = sha256_hex(&dec);
            let eq = dec == d.as_bytes() && dh == orig_hashes[idx];
            if eq {
                nrtf_hits += 1;
            } else {
                eprintln!("[RECON MISMATCH] {ds_name} NRTF_0_3_1_RUST doc={idx} orig={} dec={}", d.len(), dec.len());
            }
            recon_csv.push_str(&format!(
                "{ds_name},NRTF_0_3_1_RUST,{idx},{},{},{eq},{},{dh}\n",
                d.len(),
                dec.len(),
                orig_hashes[idx]
            ));
            nrtf_encoded.push(ids);
        }
        let nrtf_ref_hash = hash_token_vecs_usize(&nrtf_encoded);
        let nrtf_tot_tok: usize = nrtf_encoded.iter().map(|s| s.len()).sum();

        for _ in 0..WARMUP {
            for d in &test_docs {
                std::hint::black_box(nrtf.encode(d, true).expect("nrtf enc"));
            }
        }
        let mut nrtf_enc_s = Vec::with_capacity(REPEATS);
        let mut nrtf_enc_mbs = Vec::with_capacity(REPEATS);
        let mut nrtf_det_ok = true;
        for r in 0..REPEATS {
            rep_enc_buf.clear();
            let t0 = Instant::now();
            for d in &test_docs {
                rep_enc_buf.push(nrtf.encode(d, true).expect("nrtf enc"));
            }
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&rep_enc_buf);
            let rate = mb_dec / dt;
            let det = hash_token_vecs_usize(&rep_enc_buf) == nrtf_ref_hash;
            if !det {
                nrtf_det_ok = false;
            }
            nrtf_enc_s.push(dt);
            nrtf_enc_mbs.push(rate);
            raw_csv.push_str(&format!("{ds_name},NRTF_0_3_1_RUST,encode,{r},{total_bytes},{dt:.9},{rate:.6},{det}\n"));
        }

        for _ in 0..WARMUP {
            for ids in &nrtf_encoded {
                std::hint::black_box(nrtf.decode_bytes(ids, true, true, true).expect("nrtf dec"));
            }
        }
        let mut nrtf_dec_s = Vec::with_capacity(REPEATS);
        let mut nrtf_dec_mbs = Vec::with_capacity(REPEATS);
        for r in 0..REPEATS {
            rep_dec_buf.clear();
            let t0 = Instant::now();
            for ids in &nrtf_encoded {
                rep_dec_buf.push(nrtf.decode_bytes(ids, true, true, true).expect("nrtf dec"));
            }
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&rep_dec_buf);
            let rate = mb_dec / dt;
            let det = rep_dec_buf
                .iter()
                .zip(test_docs.iter())
                .all(|(dec, d)| dec.as_slice() == d.as_bytes());
            if !det {
                nrtf_det_ok = false;
            }
            nrtf_dec_s.push(dt);
            nrtf_dec_mbs.push(rate);
            raw_csv.push_str(&format!("{ds_name},NRTF_0_3_1_RUST,decode,{r},{total_bytes},{dt:.9},{rate:.6},{det}\n"));
        }

        println!(
            "[{ds_name:14}] NRTF_0_3_1_RUST | V={:5} util={:5.2}% | tok={:7} ({:.4} tok/B) | fb={:5.2}%                | enc={:6.2}±{:4.2} MB/s | dec={:6.2}±{:4.2} MB/s | exact={}/{} det={nrtf_det_ok}",
            nrtf.vocab_size(),
            100.0 * nrtf_used.len() as f64 / nrtf.vocab_size() as f64,
            nrtf_tot_tok,
            nrtf_tot_tok as f64 / total_bytes as f64,
            100.0 * nrtf_stats.byte_fallback_tokens as f64 / nrtf_tot_tok as f64,
            mean(&nrtf_enc_mbs), stdev(&nrtf_enc_mbs),
            mean(&nrtf_dec_mbs), stdev(&nrtf_dec_mbs),
            nrtf_hits, test_docs.len(),
        );
        summary_rows.push(SummaryRow {
            dataset: (*ds_name).into(),
            tokenizer: "NRTF_0_3_1_RUST".into(),
            governance_status: format!("{NRTF_STATUS} (non-canonical; G14 PARTIAL)"),
            docs: test_docs.len(),
            utf8_bytes: total_bytes,
            utf8_chars: total_chars,
            total_tokens: nrtf_tot_tok,
            tokens_per_byte: nrtf_tot_tok as f64 / total_bytes as f64,
            bytes_per_token: total_bytes as f64 / nrtf_tot_tok as f64,
            tokens_per_char: nrtf_tot_tok as f64 / total_chars as f64,
            vocab_size: nrtf.vocab_size(),
            used_vocab_ids: nrtf_used.len(),
            vocab_utilization_pct: 100.0 * nrtf_used.len() as f64 / nrtf.vocab_size() as f64,
            oov_unk_count: nrtf_unk,
            fallback_count: nrtf_stats.byte_fallback_tokens,
            fallback_pct: 100.0 * nrtf_stats.byte_fallback_tokens as f64 / nrtf_tot_tok as f64,
            effective_pair_fallback_count: nrtf_stats.byte_fallback_tokens,
            effective_pair_fallback_pct: 100.0 * nrtf_stats.byte_fallback_tokens as f64 / nrtf_tot_tok as f64,
            fallback_semantics: "Single <0xXX> byte token per unseen byte (1 token per fallback byte)".into(),
            fit_seconds: nrtf_fit_s,
            warmup: WARMUP,
            repeats: REPEATS,
            enc_mean_s: mean(&nrtf_enc_s),
            enc_sd_s: stdev(&nrtf_enc_s),
            enc_min_s: min_val(&nrtf_enc_s),
            enc_max_s: max_val(&nrtf_enc_s),
            enc_mean_mb_s_decimal: mean(&nrtf_enc_mbs),
            enc_sd_mb_s_decimal: stdev(&nrtf_enc_mbs),
            enc_min_mb_s_decimal: min_val(&nrtf_enc_mbs),
            enc_max_mb_s_decimal: max_val(&nrtf_enc_mbs),
            enc_median_mb_s_decimal: median(&nrtf_enc_mbs),
            dec_mean_s: mean(&nrtf_dec_s),
            dec_sd_s: stdev(&nrtf_dec_s),
            dec_min_s: min_val(&nrtf_dec_s),
            dec_max_s: max_val(&nrtf_dec_s),
            dec_mean_mb_s_decimal: mean(&nrtf_dec_mbs),
            dec_sd_mb_s_decimal: stdev(&nrtf_dec_mbs),
            dec_min_mb_s_decimal: min_val(&nrtf_dec_mbs),
            dec_max_mb_s_decimal: max_val(&nrtf_dec_mbs),
            dec_median_mb_s_decimal: median(&nrtf_dec_mbs),
            exact_byte_matches: nrtf_hits,
            exact_byte_pct: 100.0 * nrtf_hits as f64 / test_docs.len() as f64,
            determinism_all_repeats_exact: nrtf_det_ok,
            ref_encoded_sha256: nrtf_ref_hash,
        });
        eff_rows.push(TokenEffRow {
            dataset: (*ds_name).into(),
            tokenizer: "NRTF_0_3_1_RUST".into(),
            docs: test_docs.len(),
            utf8_bytes: total_bytes,
            utf8_chars: total_chars,
            total_tokens: nrtf_tot_tok,
            tokens_per_byte: nrtf_tot_tok as f64 / total_bytes as f64,
            bytes_per_token: total_bytes as f64 / nrtf_tot_tok as f64,
            tokens_per_char: nrtf_tot_tok as f64 / total_chars as f64,
            vocab_size: nrtf.vocab_size(),
            used_vocab_ids: nrtf_used.len(),
            vocab_utilization_pct: 100.0 * nrtf_used.len() as f64 / nrtf.vocab_size() as f64,
            oov_unk_count: nrtf_unk,
            fallback_count: nrtf_stats.byte_fallback_tokens,
            fallback_pct: 100.0 * nrtf_stats.byte_fallback_tokens as f64 / nrtf_tot_tok as f64,
            effective_pair_fallback_count: nrtf_stats.byte_fallback_tokens,
            effective_pair_fallback_pct: 100.0 * nrtf_stats.byte_fallback_tokens as f64 / nrtf_tot_tok as f64,
            structural_or_special_tokens: nrtf_stats.eos_tokens,
            structural_or_special_pct: 100.0 * nrtf_stats.eos_tokens as f64 / nrtf_tot_tok as f64,
            ws_tokens: nrtf_stats.ws_span_hits,
            ws_pct: 100.0 * nrtf_stats.ws_span_hits as f64 / nrtf_tot_tok as f64,
            semantics_note: "Flat span stream; special = EOS only (no T:/R:); ws = whitespace span hits; fallback = 1x <0xXX>".into(),
        });
        anatomy_meta.push(serde_json::json!({
            "dataset": ds_name,
            "tokenizer": "NRTF_0_3_1_RUST",
            "direct_span_hits": nrtf_stats.direct_span_hits,
            "ws_span_hits": nrtf_stats.ws_span_hits,
            "subchunk_hits": nrtf_stats.subchunk_hits,
            "byte_fallback_tokens": nrtf_stats.byte_fallback_tokens,
            "eos_tokens": nrtf_stats.eos_tokens,
            "fallback_by_class": nrtf_stats.fallback_by_class,
        }));

        // ---------------- 3. BPE_2K (Rust, HF tokenizers 0.23.2) ----------------
        let (_, ref bpe, bpe_fit_s, ref bpe_encoded) = bpe_models[ds_idx];
        let mut bpe_used = HashSet::new();
        let mut bpe_unk = 0usize;
        let mut bpe_hits = 0usize;
        for (idx, (d, ids)) in test_docs.iter().zip(bpe_encoded.iter()).enumerate() {
            for &id in ids {
                bpe_used.insert(id);
                if id == BPE_UNK {
                    bpe_unk += 1;
                }
            }
            let dec = bpe.decode_bytes(ids).expect("bpe dec");
            let dh = sha256_hex(&dec);
            let eq = dec == d.as_bytes() && dh == orig_hashes[idx];
            if eq {
                bpe_hits += 1;
            } else {
                eprintln!("[RECON MISMATCH] {ds_name} BPE_2K_RUST doc={idx} orig={} dec={}", d.len(), dec.len());
            }
            recon_csv.push_str(&format!(
                "{ds_name},BPE_2K_RUST,{idx},{},{},{eq},{},{dh}\n",
                d.len(),
                dec.len(),
                orig_hashes[idx]
            ));
        }
        let bpe_ref_hash = hash_token_vecs_u32(bpe_encoded);
        let bpe_tot_tok: usize = bpe_encoded.iter().map(|s| s.len()).sum();
        let bpe_specials = test_docs.len() * 2; // BOS + EOS per doc

        for _ in 0..WARMUP {
            for d in &test_docs {
                std::hint::black_box(bpe.encode(d).expect("bpe enc"));
            }
        }
        let mut bpe_enc_s = Vec::with_capacity(REPEATS);
        let mut bpe_enc_mbs = Vec::with_capacity(REPEATS);
        let mut bpe_det_ok = true;
        let mut rep_bpe_enc_buf: Vec<Vec<u32>> = Vec::with_capacity(test_docs.len());
        for r in 0..REPEATS {
            rep_bpe_enc_buf.clear();
            let t0 = Instant::now();
            for d in &test_docs {
                rep_bpe_enc_buf.push(bpe.encode(d).expect("bpe enc"));
            }
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&rep_bpe_enc_buf);
            let rate = mb_dec / dt;
            let det = hash_token_vecs_u32(&rep_bpe_enc_buf) == bpe_ref_hash;
            if !det {
                bpe_det_ok = false;
            }
            bpe_enc_s.push(dt);
            bpe_enc_mbs.push(rate);
            raw_csv.push_str(&format!("{ds_name},BPE_2K_RUST,encode,{r},{total_bytes},{dt:.9},{rate:.6},{det}\n"));
        }

        for _ in 0..WARMUP {
            for ids in bpe_encoded {
                std::hint::black_box(bpe.decode_bytes(ids).expect("bpe dec"));
            }
        }
        let mut bpe_dec_s = Vec::with_capacity(REPEATS);
        let mut bpe_dec_mbs = Vec::with_capacity(REPEATS);
        for r in 0..REPEATS {
            rep_dec_buf.clear();
            let t0 = Instant::now();
            for ids in bpe_encoded {
                rep_dec_buf.push(bpe.decode_bytes(ids).expect("bpe dec"));
            }
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&rep_dec_buf);
            let rate = mb_dec / dt;
            let det = rep_dec_buf
                .iter()
                .zip(test_docs.iter())
                .all(|(dec, d)| dec.as_slice() == d.as_bytes());
            if !det {
                bpe_det_ok = false;
            }
            bpe_dec_s.push(dt);
            bpe_dec_mbs.push(rate);
            raw_csv.push_str(&format!("{ds_name},BPE_2K_RUST,decode,{r},{total_bytes},{dt:.9},{rate:.6},{det}\n"));
        }

        println!(
            "[{ds_name:14}] BPE_2K_RUST     | V={:5} util={:5.2}% | tok={:7} ({:.4} tok/B) | fb= N/A (0 unk)        | enc={:6.2}±{:4.2} MB/s | dec={:6.2}±{:4.2} MB/s | exact={}/{} det={bpe_det_ok}",
            bpe.vocab_size(),
            100.0 * bpe_used.len() as f64 / bpe.vocab_size() as f64,
            bpe_tot_tok,
            bpe_tot_tok as f64 / total_bytes as f64,
            mean(&bpe_enc_mbs), stdev(&bpe_enc_mbs),
            mean(&bpe_dec_mbs), stdev(&bpe_dec_mbs),
            bpe_hits, test_docs.len(),
        );
        summary_rows.push(SummaryRow {
            dataset: (*ds_name).into(),
            tokenizer: "BPE_2K_RUST".into(),
            governance_status: format!("{BPE_STATUS} (HF tokenizers 0.23.2 ByteLevel BPE)"),
            docs: test_docs.len(),
            utf8_bytes: total_bytes,
            utf8_chars: total_chars,
            total_tokens: bpe_tot_tok,
            tokens_per_byte: bpe_tot_tok as f64 / total_bytes as f64,
            bytes_per_token: total_bytes as f64 / bpe_tot_tok as f64,
            tokens_per_char: bpe_tot_tok as f64 / total_chars as f64,
            vocab_size: bpe.vocab_size(),
            used_vocab_ids: bpe_used.len(),
            vocab_utilization_pct: 100.0 * bpe_used.len() as f64 / bpe.vocab_size() as f64,
            oov_unk_count: bpe_unk,
            fallback_count: 0,
            fallback_pct: 0.0,
            effective_pair_fallback_count: 0,
            effective_pair_fallback_pct: 0.0,
            fallback_semantics: "No separate fallback mechanism; full 256-byte ByteLevel initial alphabet guarantees 0 OOV (single-byte base merges are native vocabulary tokens, not fallback-tagged)".into(),
            fit_seconds: bpe_fit_s,
            warmup: WARMUP,
            repeats: REPEATS,
            enc_mean_s: mean(&bpe_enc_s),
            enc_sd_s: stdev(&bpe_enc_s),
            enc_min_s: min_val(&bpe_enc_s),
            enc_max_s: max_val(&bpe_enc_s),
            enc_mean_mb_s_decimal: mean(&bpe_enc_mbs),
            enc_sd_mb_s_decimal: stdev(&bpe_enc_mbs),
            enc_min_mb_s_decimal: min_val(&bpe_enc_mbs),
            enc_max_mb_s_decimal: max_val(&bpe_enc_mbs),
            enc_median_mb_s_decimal: median(&bpe_enc_mbs),
            dec_mean_s: mean(&bpe_dec_s),
            dec_sd_s: stdev(&bpe_dec_s),
            dec_min_s: min_val(&bpe_dec_s),
            dec_max_s: max_val(&bpe_dec_s),
            dec_mean_mb_s_decimal: mean(&bpe_dec_mbs),
            dec_sd_mb_s_decimal: stdev(&bpe_dec_mbs),
            dec_min_mb_s_decimal: min_val(&bpe_dec_mbs),
            dec_max_mb_s_decimal: max_val(&bpe_dec_mbs),
            dec_median_mb_s_decimal: median(&bpe_dec_mbs),
            exact_byte_matches: bpe_hits,
            exact_byte_pct: 100.0 * bpe_hits as f64 / test_docs.len() as f64,
            determinism_all_repeats_exact: bpe_det_ok,
            ref_encoded_sha256: bpe_ref_hash,
        });
        eff_rows.push(TokenEffRow {
            dataset: (*ds_name).into(),
            tokenizer: "BPE_2K_RUST".into(),
            docs: test_docs.len(),
            utf8_bytes: total_bytes,
            utf8_chars: total_chars,
            total_tokens: bpe_tot_tok,
            tokens_per_byte: bpe_tot_tok as f64 / total_bytes as f64,
            bytes_per_token: total_bytes as f64 / bpe_tot_tok as f64,
            tokens_per_char: bpe_tot_tok as f64 / total_chars as f64,
            vocab_size: bpe.vocab_size(),
            used_vocab_ids: bpe_used.len(),
            vocab_utilization_pct: 100.0 * bpe_used.len() as f64 / bpe.vocab_size() as f64,
            oov_unk_count: bpe_unk,
            fallback_count: 0,
            fallback_pct: 0.0,
            effective_pair_fallback_count: 0,
            effective_pair_fallback_pct: 0.0,
            structural_or_special_tokens: bpe_specials,
            structural_or_special_pct: 100.0 * bpe_specials as f64 / bpe_tot_tok as f64,
            ws_tokens: 0,
            ws_pct: 0.0,
            semantics_note: "ByteLevel BPE stream; special = BOS+EOS (2/doc); whitespace merged inside ByteLevel tokens (not separately counted as 0); no fallback tag".into(),
        });
    }

    // Write benchmark_summary.csv
    let mut sum_csv = String::from(
        "dataset,tokenizer,governance_status,docs,utf8_bytes,utf8_chars,total_tokens,tokens_per_byte,bytes_per_token,tokens_per_char,vocab_size,used_vocab_ids,vocab_utilization_pct,oov_unk_count,fallback_count,fallback_pct,effective_pair_fallback_count,effective_pair_fallback_pct,fit_seconds,warmup,repeats,enc_mean_s,enc_sd_s,enc_min_s,enc_max_s,enc_mean_mb_s_decimal,enc_sd_mb_s_decimal,enc_min_mb_s_decimal,enc_max_mb_s_decimal,enc_median_mb_s_decimal,dec_mean_s,dec_sd_s,dec_min_s,dec_max_s,dec_mean_mb_s_decimal,dec_sd_mb_s_decimal,dec_min_mb_s_decimal,dec_max_mb_s_decimal,dec_median_mb_s_decimal,exact_byte_matches,exact_byte_pct,determinism_all_repeats_exact,ref_encoded_sha256,fallback_semantics\n",
    );
    for r in &summary_rows {
        sum_csv.push_str(&format!(
            "{},{},\"{}\",{},{},{},{},{:.6},{:.6},{:.6},{},{},{:.4},{},{},{:.4},{},{:.4},{:.6},{},{},{:.9},{:.9},{:.9},{:.9},{:.4},{:.4},{:.4},{:.4},{:.4},{:.9},{:.9},{:.9},{:.9},{:.4},{:.4},{:.4},{:.4},{:.4},{},{:.4},{},{},\"{}\"\n",
            r.dataset, r.tokenizer, r.governance_status, r.docs, r.utf8_bytes, r.utf8_chars,
            r.total_tokens, r.tokens_per_byte, r.bytes_per_token, r.tokens_per_char,
            r.vocab_size, r.used_vocab_ids, r.vocab_utilization_pct, r.oov_unk_count,
            r.fallback_count, r.fallback_pct, r.effective_pair_fallback_count, r.effective_pair_fallback_pct,
            r.fit_seconds, r.warmup, r.repeats,
            r.enc_mean_s, r.enc_sd_s, r.enc_min_s, r.enc_max_s,
            r.enc_mean_mb_s_decimal, r.enc_sd_mb_s_decimal, r.enc_min_mb_s_decimal, r.enc_max_mb_s_decimal, r.enc_median_mb_s_decimal,
            r.dec_mean_s, r.dec_sd_s, r.dec_min_s, r.dec_max_s,
            r.dec_mean_mb_s_decimal, r.dec_sd_mb_s_decimal, r.dec_min_mb_s_decimal, r.dec_max_mb_s_decimal, r.dec_median_mb_s_decimal,
            r.exact_byte_matches, r.exact_byte_pct, r.determinism_all_repeats_exact, r.ref_encoded_sha256,
            r.fallback_semantics
        ));
    }

    // Write token_efficiency_comparison.csv
    let mut eff_csv = String::from(
        "dataset,tokenizer,docs,utf8_bytes,utf8_chars,total_tokens,tokens_per_byte,bytes_per_token,tokens_per_char,vocab_size,used_vocab_ids,vocab_utilization_pct,oov_unk_count,fallback_count,fallback_pct,effective_pair_fallback_count,effective_pair_fallback_pct,structural_or_special_tokens,structural_or_special_pct,ws_tokens,ws_pct,semantics_note\n",
    );
    for e in &eff_rows {
        eff_csv.push_str(&format!(
            "{},{},{},{},{},{},{:.6},{:.6},{:.6},{},{},{:.4},{},{},{:.4},{},{:.4},{},{:.4},{},{:.4},\"{}\"\n",
            e.dataset, e.tokenizer, e.docs, e.utf8_bytes, e.utf8_chars,
            e.total_tokens, e.tokens_per_byte, e.bytes_per_token, e.tokens_per_char,
            e.vocab_size, e.used_vocab_ids, e.vocab_utilization_pct, e.oov_unk_count,
            e.fallback_count, e.fallback_pct, e.effective_pair_fallback_count, e.effective_pair_fallback_pct,
            e.structural_or_special_tokens, e.structural_or_special_pct, e.ws_tokens, e.ws_pct, e.semantics_note
        ));
    }

    fs::write(out_dir.join("benchmark_summary.csv"), sum_csv).expect("write benchmark_summary.csv");
    fs::write(out_dir.join("benchmark_summary.json"), serde_json::to_string_pretty(&summary_rows).unwrap()).expect("write json");
    fs::write(out_dir.join("raw_repeat_timings.csv"), raw_csv).expect("write raw_repeat_timings.csv");
    fs::write(out_dir.join("token_efficiency_comparison.csv"), eff_csv).expect("write token_efficiency_comparison.csv");
    fs::write(out_dir.join("reconstruction_verification.csv"), recon_csv).expect("write reconstruction_verification.csv");
    fs::write(out_dir.join("anatomy_metadata.json"), serde_json::to_string_pretty(&anatomy_meta).unwrap()).expect("write anatomy_metadata.json");

    println!("\n=== BENCHMARK COMPLETE — Outputs written to {} ===", out_dir.display());
}
