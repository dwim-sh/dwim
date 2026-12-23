//! Vercel's AI Gateway as a chat completions provider: its dialect and
//! model IDs.
//!
//! The gateway makes keys in its dashboard only, so signing in from here
//! is pasting a key made there.

use serde_json::{Value, json};

use crate::{
    model::{Effort, Model},
    providers::{
        Kind,
        completions::{Dialect, RequestMeta},
    },
};

/// The environment variable read for the gateway's API key, ahead of any
/// key stored from signing in.
pub const ENV_KEY: &str = "AI_GATEWAY_API_KEY";

/// Vercel AI Gateway's chat completions endpoint URL.
pub const URL: &str = "https://ai-gateway.vercel.sh/v1/chat/completions";

/// Vercel AI Gateway's chat completions dialect.
pub struct Vercel;

impl Dialect for Vercel {
    fn kind(&self) -> Kind {
        Kind::Vercel
    }

    /// Adds what the gateway is asked in its own way: usage reporting as
    /// the last event of the stream, and reasoning effort (or `"none"`).
    /// The gateway lists no `top_k` parameter, so that is left to the
    /// upstream provider.
    fn prepare_request(&self, body: &mut Value, meta: RequestMeta<'_>) {
        body["stream_options"] = json!({ "include_usage": true });
        body["reasoning"] = json!({ "effort": meta.effort.map_or("none", Effort::name) });
    }

    fn auth_refused_hint(&self) -> &'static str {
        "make another in the Vercel dashboard, and give it with /login"
    }
}

/// `model` as the gateway names it.
pub fn model_id(model: Model) -> &'static str {
    match model {
        Model::Qwen35b => "alibaba/qwen4-35b-a3b",
        Model::Qwen4Max => "alibaba/qwen4-max",
        Model::InklingMini => "thinkingmachines/inkling-2-mini",
        Model::InklingSmall => "thinkingmachines/inkling-2-small",
    }
}
