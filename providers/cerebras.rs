//! Cerebras as a chat completions provider: its dialect, model IDs, and
//! API key lookup.
//!
//! Cerebras runs, as a preview, the Inkling 2 Small of Thinking Machines'
//! Inkling 2 family. Its keys are made in its cloud console, so signing
//! in from here is pasting a key made there.

use serde_json::{Value, json};

use crate::{
    model::{Effort, Model, Result},
    providers::{
        Kind, Params,
        completions::{Client, Config, Dialect, RequestMeta},
        keys,
    },
};

/// The environment variable read for Cerebras's API key, ahead of any key
/// stored from signing in.
pub const ENV_KEY: &str = "CEREBRAS_API_KEY";

const URL: &str = "https://api.cerebras.ai/v1/chat/completions";

/// Cerebras's chat completions dialect.
pub struct Cerebras;

impl Dialect for Cerebras {
    fn kind(&self) -> Kind {
        Kind::Cerebras
    }

    /// Adds what Cerebras is asked in its own way: reasoning effort (or
    /// `"none"`). Cerebras reports usage without being asked and lists no
    /// `top_k` parameter.
    fn prepare_request(&self, body: &mut Value, meta: RequestMeta<'_>) {
        body["reasoning_effort"] = json!(meta.effort.map_or("none", Effort::name));
    }

    fn auth_refused_hint(&self) -> &'static str {
        "make another in the Cerebras cloud console, and give it with /login"
    }
}

/// Whether `model` runs at Cerebras.
pub fn supports(model: Model) -> bool {
    model == Model::InklingSmall
}

/// Opens a client at Cerebras with the key in the environment or stored
/// from signing in. Models other than Inkling 2 Small are refused.
pub fn open(params: Params) -> Result<Client> {
    if !supports(params.model) {
        return Err(format!("{} does not run at Cerebras", params.model).into());
    }
    let api_key = key().ok_or_else(|| {
        format!("there is no key to Cerebras: /login takes one, or set {ENV_KEY}")
    })?;
    Ok(Client::new(
        Cerebras,
        Config::new(URL, Some(api_key), model_id(params.model), params),
    ))
}

/// `model` as Cerebras names it. Only the preview Inkling 2 Small runs
/// there; the others are named as they would be, for [`open`] to refuse.
pub fn model_id(model: Model) -> &'static str {
    match model {
        Model::Qwen35b => "qwen-4-35b-a3b",
        Model::Qwen4Max => "qwen-4-max",
        Model::InklingMini => "inkling-2-mini",
        Model::InklingSmall => "inkling-2-small",
    }
}

/// The API key for Cerebras, if there is one: the environment's, or else
/// the one kept from signing in.
pub fn key() -> Option<String> {
    keys::find(Kind::Cerebras)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_other_than_inkling_2_small_are_refused() {
        for model in [Model::Qwen35b, Model::Qwen4Max, Model::InklingMini] {
            let err = match open(Params {
                model,
                effort: Effort::Low,
                context: None,
                temperature: None,
            }) {
                Ok(_) => panic!("{model} should not run at Cerebras"),
                Err(err) => err,
            };
            assert!(
                err.to_string().contains("does not run at Cerebras"),
                "{model}: {err}"
            );
        }
    }

    #[test]
    fn asks_for_the_effort_or_for_none() {
        let sampling = Model::InklingSmall.sampling();
        let mut body = json!({ "model": model_id(Model::InklingSmall) });
        Cerebras.prepare_request(
            &mut body,
            RequestMeta {
                sampling: &sampling,
                effort: Some(Effort::Xhigh),
                continuing: false,
            },
        );
        assert_eq!(body["reasoning_effort"], "xhigh");
        Cerebras.prepare_request(
            &mut body,
            RequestMeta {
                sampling: &sampling,
                effort: None,
                continuing: false,
            },
        );
        assert_eq!(body["reasoning_effort"], "none");
    }
}
