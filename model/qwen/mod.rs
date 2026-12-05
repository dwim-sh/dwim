//! The Qwen models: what is known of them that is theirs alone. They are
//! of one family, with one chat format and one way of calling tools, so a
//! conversation with one reads much the same to another: Qwen4's template
//! writes the same tags as Qwen3.8's, spaced its own way.

pub mod format;
mod tokenizer;

use std::sync::Arc;

use crate::model::{Effort, File, Format, Result, Sampling, Weights, gguf::Metadata};

pub use format::{ChatMl, Template};
pub use tokenizer::tokenizer;

/// The file holding Qwen3.8-27B.
const FILE: &str = "Qwen3.8-27B-Q4_0.gguf";

/// Where Qwen3.8-27B comes from: Qwen ships no GGUF of its own, so
/// bartowski's conversion of `Qwen/Qwen3.8-27B`, quantized with an
/// importance matrix. Its Q4_0 file holds most matrices in 4-bit blocks of
/// 32 with an f16 scale, the first layers' down projections as Q4_1, the
/// linear attention's output projections as Q8_0, and the output and a few
/// query projections as Q6_K; the norms and the small linear attention
/// tensors are f32.
pub const QWEN_27B: Weights = Weights {
    repo: "bartowski/Qwen3.8-27B-GGUF",
    revision: "87410e7b9a5c21e6ca70c0c9cc5237de909fe621",
    file: FILE,
    drafter: None,
    files: &[File {
        name: FILE,
        digest: "5eb1de39e9b42aa7f99f1a4fe149d1952cc8103c698cf380b15a43d47e72b7c7",
    }],
};

/// The first of the two files holding Qwen4-35B-A3B, which names the
/// other.
const QWEN4_FILE: &str = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";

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
    file: QWEN4_FILE,
    drafter: None,
    files: &[
        File {
            name: QWEN4_FILE,
            digest: "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8",
        },
        File {
            name: "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            digest: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        },
    ],
};

/// How a Qwen model's tokens are sampled where no file of it says, at a
/// host: as its makers recommend for work with tools.
pub const SAMPLING: Sampling = Sampling {
    temperature: 0.6,
    top_k: 20,
    top_p: 0.95,
    min_p: 0.0,
    seed: 0,
};

/// How Qwen4's tokens are sampled where no file of it says: as the file
/// Unsloth converted says.
pub const QWEN4_SAMPLING: Sampling = Sampling {
    temperature: 1.0,
    top_k: 20,
    top_p: 0.95,
    min_p: 0.0,
    seed: 0,
};

/// The chat format of a Qwen model as `template` writes it, over the
/// vocabulary its GGUF file carries.
pub fn format(gguf: &Metadata, template: Template) -> Result<Arc<dyn Format>> {
    Ok(Arc::new(ChatMl::of(tokenizer(gguf)?, template)?))
}

/// The line Qwen4's template opens the system prompt with for an effort:
/// it has `xhigh`, `high` and `low`, and no `medium`, which is asked for
/// as `high`, the template's own choice when none is named.
pub const fn qwen4_effort(effort: Effort) -> &'static str {
    match effort {
        Effort::Xhigh => "Reasoning effort is set to xhigh.",
        Effort::High | Effort::Medium => "Reasoning effort is set to high.",
        Effort::Low => "Reasoning effort is set to low.",
    }
}
