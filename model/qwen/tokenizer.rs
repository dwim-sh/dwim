//! The tokenizer of Qwen's vocabularies: byte-level BPE, with the split
//! into words that is theirs.

use crate::model::{Result, Tokenizer, gguf::Metadata};

/// The regular expression Qwen's tokenizers split text into words with.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The tokenizer of the vocabulary a GGUF file of a Qwen model carries.
/// Qwen4's splits text as the ones before it do, and takes a word that is
/// a token of the vocabulary as that token, whatever the merges would make
/// of it. Fails if the file says its text is split another way.
pub fn tokenizer(gguf: &Metadata) -> Result<Tokenizer> {
    let tokenizer = Tokenizer::from_gguf(gguf, PATTERN);
    match gguf.str("tokenizer.ggml.pre")? {
        "qwen2" | "qwen35" => tokenizer,
        "qwen4" => Ok(tokenizer?.with_whole_words()),
        pre => Err(format!("the '{pre}' pre-tokenizer is not supported").into()),
    }
}

impl Tokenizer {
    /// A tokenizer over a tiny vocabulary for tests: a token per byte, one
    /// merge, and the special tokens of Qwen's chat format.
    #[cfg(test)]
    pub fn tiny() -> Self {
        Self::over(&crate::model::qwen::format::SPECIAL_TOKENS, PATTERN)
    }
}
