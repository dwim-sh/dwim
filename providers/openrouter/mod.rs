//! OpenRouter as a chat completions provider: its dialect, model IDs,
//! API key lookup, and OAuth PKCE browser sign-in.

pub mod login;

use serde_json::{Value, json};

use crate::{
    model::{Effort, Model, Result},
    providers::{
        Kind, Params,
        completions::{Client, Config, Dialect, RequestMeta},
        keys,
    },
};

/// The environment variable read for OpenRouter's API key, ahead of any
/// key stored from signing in.
pub const ENV_KEY: &str = "OPENROUTER_API_KEY";

const URL: &str = "https://openrouter.ai/api/v1/chat/completions";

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

/// Opens a client at OpenRouter with the key in the environment or stored
/// from signing in.
pub fn open(params: Params) -> Result<Client> {
    let api_key = key().ok_or_else(|| {
        format!("there is no key to OpenRouter: /login signs in, or set {ENV_KEY}")
    })?;
    Ok(Client::new(
        OpenRouter,
        Config::new(URL, Some(api_key), model_id(params.model), params),
    ))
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

/// The API key for OpenRouter, if there is one: the environment's, or else
/// the one kept from signing in.
pub fn key() -> Option<String> {
    keys::find(Kind::OpenRouter)
}
