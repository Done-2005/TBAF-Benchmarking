use std::collections::HashSet;
use std::path::Path;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer;
use tokenizers::{AddedToken, TokenizerImpl};

pub const SPECIALS: [&str; 4] = ["<pad>", "<unk>", "<bos>", "<eos>"];
pub const PAD: u32 = 0;
pub const UNK: u32 = 1;
pub const BOS: u32 = 2;
pub const EOS: u32 = 3;
pub const TARGET_VOCAB_SIZE: usize = 2048;
pub const MIN_FREQUENCY: u64 = 2;
pub const CANONICAL_STATUS: &str = "REFERENCE_BPE_2048";

type HfTokenizer = TokenizerImpl<
    BPE,
    tokenizers::NormalizerWrapper,
    ByteLevelPreTokenizer,
    tokenizers::PostProcessorWrapper,
    ByteLevelDecoder,
>;

/// Independent reproduction of Phase 6 `Bpe2kArm` (`benchmark_tokenizers.py:85-115`):
/// - Model: `BPE::default()`
/// - Pre-tokenizer: `ByteLevel(add_prefix_space=false, trim_offsets=true, use_regex=true)`
/// - Decoder: `ByteLevel(add_prefix_space=true, trim_offsets=true, use_regex=true)` (library default)
/// - Trainer: `BpeTrainer(vocab_size=2048, special_tokens=["<pad>","<unk>","<bos>","<eos>"],
///             min_frequency=2, initial_alphabet=ByteLevel.alphabet())`
/// - Encode: `[BOS] + tok.encode(text, add_special_tokens=false).ids + [EOS]`
/// - Decode: filter out `{PAD, UNK, BOS, EOS}`, then `tok.decode(clean, skip_special_tokens=false)`
pub struct Bpe2kTokenizer {
    target_vocab_size: usize,
    tok: Option<HfTokenizer>,
    vocab_size: usize,
}

impl Bpe2kTokenizer {
    pub fn new(target_vocab_size: usize) -> Self {
        Self {
            target_vocab_size,
            tok: None,
            vocab_size: 0,
        }
    }

    pub fn default_2k() -> Self {
        Self::new(TARGET_VOCAB_SIZE)
    }

    pub fn fit(&mut self, texts: &[String]) -> Result<(), String> {
        let mut tok: HfTokenizer = TokenizerImpl::new(BPE::default());

        let pre = ByteLevelPreTokenizer::new(false, true, true);
        let dec = ByteLevelDecoder::default();
        tok.with_pre_tokenizer(Some(pre));
        tok.with_decoder(Some(dec));

        let special_tokens: Vec<AddedToken> = SPECIALS
            .iter()
            .map(|&s| AddedToken::from(s.to_string(), true))
            .collect();

        let alphabet: HashSet<char> = ByteLevelPreTokenizer::alphabet().into_iter().collect();

        let mut trainer = BpeTrainerBuilder::new()
            .vocab_size(self.target_vocab_size)
            .min_frequency(MIN_FREQUENCY)
            .show_progress(false)
            .special_tokens(special_tokens)
            .initial_alphabet(alphabet)
            .build();

        tok.train(&mut trainer, texts.iter().map(|s| s.as_str()))
            .map_err(|e| format!("BPE_2K train failed: {e}"))?;

        self.vocab_size = tok.get_vocab_size(true);
        self.tok = Some(tok);
        Ok(())
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn target_vocab_size(&self) -> usize {
        self.target_vocab_size
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let tok = self.tok.as_ref().ok_or("BPE_2K not fitted")?;
        let enc = tok
            .encode(text, false)
            .map_err(|e| format!("BPE_2K encode failed: {e}"))?;
        let ids = enc.get_ids();
        let mut out = Vec::with_capacity(ids.len() + 2);
        out.push(BOS);
        out.extend_from_slice(ids);
        out.push(EOS);
        Ok(out)
    }

    pub fn decode_string(&self, ids: &[u32]) -> Result<String, String> {
        let tok = self.tok.as_ref().ok_or("BPE_2K not fitted")?;
        let clean: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&i| i != PAD && i != UNK && i != BOS && i != EOS)
            .collect();
        tok.decode(&clean, false)
            .map_err(|e| format!("BPE_2K decode failed: {e}"))
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, String> {
        Ok(self.decode_string(ids)?.into_bytes())
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let tok = self.tok.as_ref().ok_or("BPE_2K not fitted")?;
        tok.save(path, false)
            .map_err(|e| format!("BPE_2K save failed: {e}"))
    }
}
