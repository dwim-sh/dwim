//! Cerebras as a chat completions provider: its dialect and supported
//! model IDs.
//!
//! Cerebras runs, as a preview, the Inkling 2 Small of Thinking Machines'
//! Inkling 2 family. Its keys are made in its cloud console, so signing
//! in from here is pasting a key made there.

use serde_json::{Value, json};

use crate::{
    model::{Effort, Model},
    providers::{
        Kind,
        completions::{Dialect, RequestMeta},
    },
};

/// The environment variable read for Cerebras's API key, ahead of any key
/// stored from signing in.
pub const ENV_KEY: &str = "CEREBRAS_API_KEY";

/// Cerebras's chat completions endpoint URL.
pub const URL: &str = "https://api.cerebras.ai/v1/chat/completions";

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

/// `model` as Cerebras names it, or `None` if it does not run there.
pub fn model_id(model: Model) -> Option<&'static str> {
    match model {
        Model::InklingSmall => Some("inkling-2-small"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::{Params, open_completions};

    #[test]
    fn models_other_than_inkling_2_small_are_refused() {
        for model in [Model::Qwen35b, Model::Qwen4Max, Model::InklingMini] {
            let err = match open_completions(
                Kind::Cerebras,
                Params {
                    model,
                    effort: Effort::Low,
                    context: None,
                    temperature: None,
                },
                None,
            ) {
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
        let mut body = json!({ "model": model_id(Model::InklingSmall).unwrap() });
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
