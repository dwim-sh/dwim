//! What a dwim session and the server say to each other beside the OpenAI
//! API the server speaks to everyone.
//!
//! A reply is asked for as anyone asks for one, with `POST
//! /v1/chat/completions`, and streamed back as server-sent events. A
//! session of dwim's own asks for more than that API has a place for, in a
//! `dwim` field of the request, an [`Asked`], and is told more, in events
//! of their own that carry a `dwim` field, a [`Said`]: how a prompt is
//! being read, and what the reply came to, with where the conversation is
//! after it. A request without the field gets none of them.
//!
//! The rest is under `/dwim`, as JSON:
//!
//! - `GET /dwim` is answered with a [`Welcome`]: who the server is.
//! - `POST /dwim/retire` has the server go, and is answered with a
//!   [`Retired`].
//! - `POST /dwim/session` opens a session as an [`Open`] has it. The answer
//!   is a stream of events, [`Said::Status`] while the model loads and then
//!   [`Said::Opened`], that stays open for as long as the session does:
//!   the session ends when its client hangs up.
//! - `POST /dwim/measure` counts the tokens of a [`Measure`], and is
//!   answered with a [`Count`].
//! - `POST /dwim/interrupt` ends the reply being made for the session an
//!   [`Interrupt`] names. The reply is answered as it would have been.

use serde::{Deserialize, Serialize};

use crate::model::{Answer, Reply, Sampling, Size, State, Turn};

/// Who the server is: its build, its process, the model it has or is
/// loading, the device it runs on, the context it was asked for, if it was
/// asked for one, how many sessions it has room for, how many it has, and
/// how many requests it has answered that were no session's.
///
/// A session reads this from a server of any build, to find out whether to
/// replace it, so a field added to it has a default, for a server that
/// does not send it.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Welcome {
    pub build: String,
    pub pid: u32,
    pub model: String,
    pub device: String,
    pub context: Option<usize>,
    #[serde(default)]
    pub room: usize,
    pub sessions: usize,
    #[serde(default)]
    pub guests: usize,
}

/// The answer to a retirement: how many sessions the server exits after.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct Retired {
    pub sessions: usize,
}

/// A session to open: a conversation with the model, sampled at
/// `temperature`, or as the model's file recommends, with `speculate`
/// tokens drafted after each token picked.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct Open {
    pub temperature: Option<f32>,
    pub speculate: usize,
}

/// A session as opened: the number its requests name it by, the device the
/// model runs on, its size, the tokens a conversation has room for, and
/// how its tokens are sampled.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Opened {
    pub session: usize,
    pub device: String,
    pub size: Size,
    pub capacity: usize,
    pub sampling: Sampling,
}

/// What a session asks of a reply beside what the OpenAI API carries, as
/// the `dwim` field of its request.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct Asked {
    /// The session the request is of, which the model reads the
    /// conversation into. Without one, the request is anyone's.
    pub session: Option<usize>,
    /// Tokens of the context kept free: the reply stops short of them.
    #[serde(default)]
    pub reserve: usize,
    /// Most tokens a thought may run to, if they are limited, and what is
    /// written to close a thought ended early.
    #[serde(default)]
    pub thought_limit: Option<usize>,
    #[serde(default)]
    pub closing: Option<String>,
    /// The heads a plain answer is written under, each with its section's
    /// share of the request's `max_tokens`, if the request is for a plain
    /// answer and not a reply.
    #[serde(default)]
    pub heads: Option<Vec<(String, usize)>>,
}

/// What the server tells a session beside the reply's pieces, as the
/// `dwim` field of an event.
#[derive(Debug, Deserialize, PartialEq, Serialize)]
pub enum Said {
    /// What the server is doing while a request waits: loading the model
    /// when it is new, reading a prompt, or serving another session.
    Status(Status),
    /// The session is open.
    Opened(Opened),
    /// The conversation was read without a reply to it, as a request with
    /// `max_tokens` of 0 asks: where it is.
    Read(State),
    /// What a reply came to: the reply, with its calls as the model wrote
    /// them, its text as it was streamed, which with the calls is the turn
    /// the reply adds to the conversation, and where the conversation is
    /// after it.
    Reply {
        reply: Reply,
        text: String,
        state: State,
    },
    /// What a plain answer came to.
    Answered { answer: Answer, state: State },
}

/// What to count the tokens of.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub enum Measure {
    /// A turn, as it takes them when fed.
    Turn(Turn),
    /// A plain answer to `message` with its framing, at most, if it is
    /// limited to `limit` tokens.
    Answer { message: String, limit: usize },
}

/// A number of tokens.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct Count {
    pub tokens: usize,
}

/// The session whose reply is to end early.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct Interrupt {
    pub session: usize,
}

/// What the server is doing while a request waits.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub enum Status {
    /// Downloading one of the model's files: how many bytes so far, out of
    /// how many if that is known.
    Downloading {
        file: String,
        done: u64,
        total: Option<u64>,
    },
    /// The device the model is being loaded onto is open: its name.
    Device(String),
    /// How much room the model has for conversation, and the memory it
    /// takes with it.
    Sized(Size),
    /// How many of the model's tensors are loaded, out of how many.
    Weights { done: usize, total: usize },
    /// The model is reading a system prompt: how many of its tokens so
    /// far, out of how many.
    Prompting { read: usize, total: usize },
    /// The model is busy with another's request, and this one waits its
    /// turn.
    Busy,
    /// The server running is not as the session asks for, so the session
    /// asks it to go, to start another. The session tells itself this; a
    /// server never sends it.
    Restarting,
    /// No server was running as the session asks for, so the session
    /// started one and waits for it. The session tells itself this; a
    /// server never sends it.
    Starting,
    /// The session reached a server, and opens a conversation on it. The
    /// session tells itself this; a server never sends it.
    Opening,
}
