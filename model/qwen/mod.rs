//! The Qwen4 models: what is known of them that is theirs alone. They are
//! of one family, with one chat format and one way of calling tools.

pub mod format;
mod tokenizer;

use std::sync::Arc;

use crate::model::{Effort, File, Format, Result, Sampling, Weights, gguf::Metadata};

pub use format::ChatMl;
pub use tokenizer::tokenizer;

/// The first of the two files holding Qwen4-35B-A3B, which names the
/// other.
const FILE: &str = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";

/// Where Qwen4-35B-A3B comes from: Qwen ships no GGUF of its own, so
/// Unsloth's conversion of `Qwen/Qwen4-35B-A3B`, quantized with an
/// importance matrix, in two files. The first, 24.7 GB, is the network:
/// the experts' matrices, which are most of it, as Q4_K, Q5_K and Q6_K,
/// the other matrices as Q8_0, the output projection as Q6_K, and the
/// embedding table as IQ4_NL. The second, 11.5 GB, is the table of
/// n-grams alone, as IQ4_NL, which stays on disk: a token reads sixteen
/// rows of it.
pub const QWEN4_35B: Weights = Weights {
    repo: "unsloth/Qwen4-35B-A3B-GGUF",
    revision: "85a51187d937d87d799be9a10fa30732ee31432c",
    file: FILE,
    drafter: None,
    files: &[
        File {
            name: FILE,
            digest: "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8",
            size: 24_719_106_144,
        },
        File {
            name: "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            digest: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
            size: 11_520_258_240,
        },
    ],
};

/// How a Qwen4 model's tokens are sampled where no file of it says: as
/// the file of Qwen4-35B-A3B Unsloth converted says.
pub const SAMPLING: Sampling = Sampling {
    temperature: 1.0,
    top_k: 20,
    top_p: 0.95,
    min_p: 0.0,
    seed: 0,
};

/// The chat format of a Qwen model, over the vocabulary its GGUF file
/// carries.
pub fn format(gguf: &Metadata) -> Result<Arc<dyn Format>> {
    Ok(Arc::new(ChatMl::new(tokenizer(gguf)?)?))
}

/// The line Qwen4's template opens the system prompt with for an effort:
/// it has `xhigh`, `high` and `low`, and no `medium`, which is not asked
/// of it.
pub const fn effort(effort: Effort) -> &'static str {
    match effort {
        Effort::Xhigh => "Reasoning effort is set to xhigh.",
        Effort::High | Effort::Medium => "Reasoning effort is set to high.",
        Effort::Low => "Reasoning effort is set to low.",
    }
}
