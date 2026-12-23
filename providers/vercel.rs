//! Vercel's AI Gateway as a chat completions provider: its dialect, model
//! IDs, and API key lookup.
//!
//! The gateway makes keys in its dashboard only, so signing in from here
//! is pasting a key made there.

use serde_json::{Value, json};

use crate::{
    model::{Effort, Model, Result},
    providers::{
        Kind, Params,
        completions::{Client, Config, Dialect, RequestMeta},
        keys,
    },
};

/// The environment variable read for the gateway's API key, ahead of any
/// key stored from signing in.
pub const ENV_KEY: &str = "AI_GATEWAY_API_KEY";

const URL: &str = "https://ai-gateway.vercel.sh/v1/chat/completions";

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

/// Opens a client at Vercel's AI Gateway with the key in the environment
/// or stored from signing in.
pub fn open(params: Params) -> Result<Client> {
    let api_key = key()
        .ok_or_else(|| format!("there is no key to Vercel: /login takes one, or set {ENV_KEY}"))?;
    Ok(Client::new(
        Vercel,
        Config::new(URL, Some(api_key), model_id(params.model), params),
    ))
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

/// The API key for Vercel's AI Gateway, if there is one: the environment's,
/// or else the one kept from signing in.
pub fn key() -> Option<String> {
    keys::find(Kind::Vercel)
}
