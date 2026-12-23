//! OpenRouter as a chat completions provider: its dialect, model IDs,
//! and OAuth PKCE browser sign-in.

pub mod login;

use serde_json::{Value, json};

use crate::{
    model::{Effort, Model},
    providers::{
        Kind,
        completions::{Dialect, RequestMeta},
    },
};

/// The environment variable read for OpenRouter's API key, ahead of any
/// key stored from signing in.
pub const ENV_KEY: &str = "OPENROUTER_API_KEY";

/// OpenRouter's chat completions endpoint URL.
pub const URL: &str = "https://openrouter.ai/api/v1/chat/completions";

/// OpenRouter's chat completions dialect.
pub struct OpenRouter;

impl Dialect for OpenRouter {
    fn kind(&self) -> Kind {
        Kind::OpenRouter
    }

    /// Adds what OpenRouter is asked in its own way: usage and cost
    /// reporting, sampling `top_k`, reasoning effort (or `"none"`), and
    /// throughput-sorted routing — an agent waits on every reply, and of
    /// Inkling 2 Mini's 1,157 replies on SWE-bench Verified Mini 15 took
    /// thirty seconds or more, a tenth of the total time, for a few hundred
    /// tokens each.
    fn prepare_request(&self, body: &mut Value, meta: RequestMeta<'_>) {
        body["usage"] = json!({ "include": true });
        body["provider"] = json!({ "sort": "throughput" });
        body["top_k"] = json!(meta.sampling.top_k);
        body["reasoning"] = json!({ "effort": meta.effort.map_or("none", Effort::name) });
    }

    fn auth_refused_hint(&self) -> &'static str {
        "/login signs in again"
    }
}

/// `model` as OpenRouter names it.
pub fn model_id(model: Model) -> &'static str {
    match model {
        Model::Qwen35b => "qwen/qwen4-35b-a3b",
        Model::Qwen4Max => "qwen/qwen4-max",
        Model::InklingMini => "thinkingmachines/inkling-2-mini",
        Model::InklingSmall => "thinkingmachines/inkling-2-small",
    }
}
