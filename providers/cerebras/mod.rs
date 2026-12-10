//! Cerebras as the host of a model: where it is asked, what it is asked
//! in its own way, and the key to it, which is the environment's or one
//! kept from signing in.
//!
//! Cerebras runs Qwen3.8-27B only. Its keys are made in its cloud
//! console, so signing in to it from here is giving a key made there.

use serde_json::{Value, json};

use crate::{
    model::{Effort, Model, Result, Sampling},
    providers::{
        Kind,
        hosted::{self, Host, Hosted},
    },
};

/// The environment variable the key to Cerebras is read from, ahead of
/// the key kept from signing in.
pub const KEY: &str = "CEREBRAS_API_KEY";

/// Cerebras, as the host of a model.
pub const HOST: Host = Host {
    kind: Kind::Cerebras,
    name: "Cerebras",
    url: "https://api.cerebras.ai/v1/chat/completions",
    model,
    ask,
    key: KEY,
    refused: "make another in the Cerebras cloud console, and give it with /login",
    continues: false,
    settle: None,
};

/// Qwen3.8-27B at Cerebras, with the key in the environment or kept
/// from signing in, reasoning at `effort`, with room for `context` tokens
/// of conversation, or as many as a model at a host has unless told,
/// sampled at `temperature`, or as the model's makers recommend. The large
/// models do not run there, nor Inkling 2 Mini.
pub fn open(
    model: Model,
    effort: Effort,
    context: Option<usize>,
    temperature: Option<f32>,
) -> Result<Hosted> {
    if model != Model::Qwen27b {
        return Err(format!("{model} does not run at Cerebras").into());
    }
    let key = key()
        .ok_or_else(|| format!("there is no key to Cerebras: /login takes one, or set {KEY}"))?;
    Ok(Hosted::new(&HOST, key, model, effort, context, temperature))
}

/// `model` as Cerebras names it. Only Qwen3.8-27B runs there; the
/// others are named as they would be, for [`open`] to refuse.
pub fn model(model: Model) -> &'static str {
    match model {
        Model::Qwen27b => "qwen-3.8-27b",
        Model::Qwen35b => "qwen-4-35b-a3b",
        Model::QwenMax => "qwen-3.8-2.4t-a95b",
        Model::Qwen4Max => "qwen-4-max",
        Model::InklingMini => "inkling-2-mini",
        Model::InklingSmall => "inkling-2-small",
    }
}

/// The key to Cerebras, if there is one: the environment's, or else the
/// one kept from signing in.
pub fn key() -> Option<String> {
    hosted::key::find(&HOST)
}

/// Adds to a request what Cerebras is asked in its own way. It says what
/// the reply used without being asked, and lists no way to sample from
/// the likeliest tokens only, so that is left to it.
/// The model is asked to reason at `effort`, or not to when there is
/// none, except at `xhigh`: Cerebras refuses to be asked for it, and
/// reasons at it unless asked otherwise.
fn ask(body: &mut Value, _sampling: &Sampling, effort: Option<Effort>) {
    if effort != Some(Effort::Xhigh) {
        body["reasoning_effort"] = json!(effort.map_or("none", Effort::name));
    }
}
