//! Vercel's AI Gateway as the host of a model: where it is asked, what it
//! is asked in its own way, and the key to it, which is the environment's
//! or one kept from signing in.
//!
//! The gateway makes keys in its dashboard only, so signing in to it from
//! here is giving a key made there.

use serde_json::{Value, json};

use crate::{
    model::{Effort, Model, Result, Sampling},
    providers::{
        Kind,
        hosted::{self, Host, Hosted},
    },
};

/// The environment variable the key to the gateway is read from, ahead
/// of the key kept from signing in.
pub const KEY: &str = "AI_GATEWAY_API_KEY";

/// Vercel's AI Gateway, as the host of a model.
pub const HOST: Host = Host {
    kind: Kind::Vercel,
    name: "Vercel",
    url: "https://ai-gateway.vercel.sh/v1/chat/completions",
    model,
    ask,
    key: KEY,
    refused: "make another in the Vercel dashboard, and give it with /login",
    continues: false,
    settle: None,
};

/// `model` at the gateway, with the key in the environment
/// or kept from signing in, reasoning at `effort`, with room for
/// `context` tokens of conversation, or as many as a model at a host has
/// unless told, sampled at `temperature`, or as the model's makers
/// recommend.
pub fn open(
    model: Model,
    effort: Effort,
    context: Option<usize>,
    temperature: Option<f32>,
) -> Result<Hosted> {
    let key = key()
        .ok_or_else(|| format!("there is no key to Vercel: /login takes one, or set {KEY}"))?;
    Ok(Hosted::new(&HOST, key, model, effort, context, temperature))
}

/// `model` as the gateway names it.
pub fn model(model: Model) -> &'static str {
    match model {
        Model::Qwen35b => "alibaba/qwen4-35b-a3b",
        Model::Qwen4Max => "alibaba/qwen4-max",
        Model::InklingMini => "thinkingmachines/inkling-2-mini",
        Model::InklingSmall => "thinkingmachines/inkling-2-small",
    }
}

/// The key to the gateway, if there is one: the environment's, or else
/// the one kept from signing in.
pub fn key() -> Option<String> {
    hosted::key::find(&HOST)
}

/// Whether there is a key to the gateway, which the user is never asked about,
/// as they may be when it is read.
pub fn has_key() -> bool {
    hosted::key::has(&HOST)
}

/// Adds to a request what the gateway is asked in its own way: to say
/// what the reply used, as the last event of the stream. The gateway
/// lists no way to sample from the likeliest tokens only, so that is left
/// to the provider. The model is asked to reason at `effort`, or not to
/// when there is none.
fn ask(body: &mut Value, _sampling: &Sampling, effort: Option<Effort>) {
    body["stream_options"] = json!({ "include_usage": true });
    body["reasoning"] = json!({ "effort": effort.map_or("none", Effort::name) });
}
