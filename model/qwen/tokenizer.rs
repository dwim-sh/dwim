//! The tokenizer of Qwen's vocabularies: byte-level BPE, with the split
//! into words that is theirs.

use crate::model::{Result, Tokenizer, gguf::Metadata};

/// The regular expression Qwen's tokenizers split text into words with.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The tokenizer of the vocabulary a GGUF file of a Qwen model carries.
/// It takes a word that is a token of the vocabulary as that token,
/// whatever the merges would make of it. Fails if the file says its text
/// is split another way than Qwen4's is.
pub fn tokenizer(gguf: &Metadata) -> Result<Tokenizer> {
    match gguf.str("tokenizer.ggml.pre")? {
        "qwen4" => Ok(Tokenizer::from_gguf(gguf, PATTERN)?.with_whole_words()),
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
