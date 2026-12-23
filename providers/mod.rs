//! Where a session's model runs: what the harness reaches one through.
//!
//! A [`Provider`] is asked the way chat APIs are: with the whole conversation
//! each time, which it answers with a reply, keeping nothing the next
//! request depends on. What it has read of a conversation before is its
//! own to reuse. A [`Conversation`] is the session the harness holds on
//! one.
//!
//! There are two transports: [`dwim::Client`] for the local dwim server over
//! its Unix socket, and [`completions::Client`] for HTTP chat completions
//! providers — OpenRouter, Vercel's AI Gateway, Cerebras, or a server of the
//! user's own — each customized by a [`completions::Dialect`].

pub mod cerebras;
pub mod completions;
mod conversation;
pub mod dwim;
pub mod endpoint;
pub mod keys;
pub mod openrouter;
pub mod vercel;

use std::{fmt, ops::ControlFlow, str::FromStr};

use crate::model::{
    Answer, Chat, Chunk, Effort, Generation, Model, Reply, Result, Sampling, State, Turn,
};

pub use conversation::Conversation;

/// A model somewhere, asked with the whole conversation each time.
pub trait Provider: Send {
    /// Which provider this is.
    fn kind(&self) -> Kind;

    /// What the model runs on, as the transcript and status lines name it.
    fn target(&self) -> String;

    /// Ends the connection to the provider, if it holds one.
    fn close(&mut self) {}

    /// Number of tokens a conversation has room for in all.
    fn capacity(&self) -> usize;

    /// How the model's tokens are sampled.
    fn sampling(&self) -> Sampling;

    /// Number of tokens `turn` takes in a conversation.
    fn measure(&mut self, turn: &Turn) -> Result<usize>;

    /// Most tokens a plain answer to `message` takes with its framing, if
    /// it is limited to `limit` tokens.
    fn answer_tokens(&mut self, message: &str, limit: usize) -> Result<usize>;

    /// Reads `chat` without replying to it, so that a reply to it, or to
    /// what follows it, starts from there, reporting how many of the
    /// tokens it had yet to read it has read so far, out of how many.
    fn read(&mut self, chat: &Chat, on_progress: &mut dyn FnMut(usize, usize)) -> Result<State>;

    /// Replies to `chat`, which ends with a message from the user or the
    /// results of tool calls, streaming the reply to `on_chunk`, which
    /// ends it early by breaking.
    fn reply(
        &mut self,
        chat: &Chat,
        generation: &Generation,
        on_chunk: &mut dyn FnMut(Chunk) -> ControlFlow<()>,
    ) -> Result<Completion>;

    /// Answers the message `chat` ends with plainly, under `heads` in
    /// turn, each with its section's share of at most `limit` tokens,
    /// streaming the answer to `on_text`.
    fn answer(
        &mut self,
        chat: &Chat,
        heads: &[(&str, usize)],
        limit: usize,
        generation: &Generation,
        on_text: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<(Answer, State)>;
}

/// What a reply came to: the reply, its text as it was shown, which with
/// the reply's calls is the turn it adds to the conversation, the thought
/// behind it if the turn is to keep it, and where the conversation is
/// after it.
#[derive(Debug, Default, PartialEq)]
pub struct Completion {
    pub reply: Reply,
    pub text: String,
    pub thought: String,
    pub state: State,
}

/// Generation settings shared when opening a chat completions provider.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub model: Model,
    pub effort: Effort,
    pub context: Option<usize>,
    pub temperature: Option<f32>,
}

/// Opens an HTTP chat completions client for `kind`.
pub fn open_completions(
    kind: Kind,
    params: Params,
    served: Option<&endpoint::Served>,
) -> Result<completions::Client> {
    match kind {
        Kind::OpenRouter => open_cloud(openrouter::OpenRouter, openrouter::URL, params),
        Kind::Vercel => open_cloud(vercel::Vercel, vercel::URL, params),
        Kind::Cerebras => open_cloud(cerebras::Cerebras, cerebras::URL, params),
        Kind::Endpoint => {
            let served = served.ok_or_else(endpoint::nowhere)?;
            Ok(endpoint::open(served, params))
        }
        Kind::Local => Err("local provider uses the dwim server, not chat completions".into()),
    }
}

fn open_cloud(
    dialect: impl completions::Dialect + 'static,
    url: &str,
    params: Params,
) -> Result<completions::Client> {
    let kind = dialect.kind();
    let name = kind.name();
    let model_id = kind
        .model_id(params.model)
        .ok_or_else(|| format!("{} does not run at {name}", params.model))?;
    let api_key = keys::find(kind).ok_or_else(|| match kind.auth() {
        Auth::OAuth { env_var } => {
            format!("there is no key to {name}: /login signs in, or set {env_var}")
        }
        Auth::ApiKey { env_var, .. } => {
            format!("there is no key to {name}: /login takes one, or set {env_var}")
        }
        Auth::None | Auth::Endpoint => unreachable!(),
    })?;
    Ok(completions::Client::new(
        dialect,
        completions::Config::new(url, Some(api_key), model_id, params),
    ))
}

/// How the user authenticates with a provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Auth {
    /// Runs locally with no credentials.
    None,
    /// Browser OAuth sign-in, or an API key in `env_var`.
    OAuth { env_var: &'static str },
    /// An API key pasted from a dashboard, or in `env_var`.
    ApiKey {
        env_var: &'static str,
        hint: &'static str,
    },
    /// User-supplied server URL with an optional bearer token.
    Endpoint,
}

/// Which provider a session's model runs at.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kind {
    /// The dwim server, on this machine.
    Local,
    OpenRouter,
    /// Vercel's AI Gateway.
    Vercel,
    Cerebras,
    /// The user's own chat completions server.
    Endpoint,
}

impl Kind {
    /// Cloud providers, in default selection priority order.
    pub const CLOUD: [Kind; 3] = [Kind::OpenRouter, Kind::Vercel, Kind::Cerebras];

    /// The provider as it is named to the user.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Local => "Local",
            Kind::OpenRouter => "OpenRouter",
            Kind::Vercel => "Vercel",
            Kind::Cerebras => "Cerebras",
            Kind::Endpoint => "Endpoint",
        }
    }

    /// Whether the provider runs locally in the dwim server.
    pub fn is_local(self) -> bool {
        matches!(self, Kind::Local)
    }

    /// Whether `model` can run at this provider.
    pub fn supports(self, model: Model) -> bool {
        self.model_id(model).is_some()
    }

    /// `model` as this provider names it, or `None` if it does not run here.
    pub fn model_id(self, model: Model) -> Option<&'static str> {
        match self {
            Kind::Local => model.weights().map(|_| model.name()),
            Kind::Endpoint => Some(model.name()),
            Kind::OpenRouter => Some(openrouter::model_id(model)),
            Kind::Vercel => Some(vercel::model_id(model)),
            Kind::Cerebras => cerebras::model_id(model),
        }
    }

    /// The environment variable read for this provider's API key, if any.
    pub fn env_var(self) -> Option<&'static str> {
        match self.auth() {
            Auth::OAuth { env_var } | Auth::ApiKey { env_var, .. } => Some(env_var),
            Auth::None | Auth::Endpoint => None,
        }
    }

    /// How the user authenticates with this provider.
    pub fn auth(self) -> Auth {
        match self {
            Kind::Local => Auth::None,
            Kind::OpenRouter => Auth::OAuth {
                env_var: openrouter::ENV_KEY,
            },
            Kind::Vercel => Auth::ApiKey {
                env_var: vercel::ENV_KEY,
                hint: "Paste a key made in the Vercel dashboard, under AI Gateway",
            },
            Kind::Cerebras => Auth::ApiKey {
                env_var: cerebras::ENV_KEY,
                hint: "Paste a key made in the Cerebras cloud console",
            },
            Kind::Endpoint => Auth::Endpoint,
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Kind::Local => "local",
            Kind::OpenRouter => "openrouter",
            Kind::Vercel => "vercel",
            Kind::Cerebras => "cerebras",
            Kind::Endpoint => "endpoint",
        })
    }
}

impl FromStr for Kind {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, String> {
        match value {
            "local" => Ok(Kind::Local),
            "openrouter" => Ok(Kind::OpenRouter),
            "vercel" => Ok(Kind::Vercel),
            "cerebras" => Ok(Kind::Cerebras),
            "endpoint" => Ok(Kind::Endpoint),
            _ => Err(format!(
                "unknown provider '{value}' (expected local, openrouter, vercel, cerebras or endpoint)"
            )),
        }
    }
}
