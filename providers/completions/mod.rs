//! HTTP chat completions API client shared by OpenRouter, Vercel's AI
//! Gateway, Cerebras, and user-run endpoints (such as llama.cpp and vLLM).
//! Provider-specific request formatting and behavior live behind [`Dialect`].
//!
//! The conversation goes as messages, and the provider writes the prompt
//! the model reads from them. The harness declares the tools in the
//! system prompt, as the model's chat template writes them; here they are
//! taken out of it and declared to the provider, whose template writes the
//! same declaration back. A provider that is not told of the tools may
//! drop a call the model writes, taking it for one and having nowhere to
//! put it. A reply's calls go as the calls they were, and their results as
//! messages from the tools.
//!
//! A reply's thought is kept with it, and goes back with the replies made
//! since the user's last message, as the model's chat template writes
//! them: asked again after a tool call without what it had thought, the
//! model works its plan out over again, at length, and calls another tool
//! in place of acting on it.
//!
//! What only a server of dwim's own can do is done without. A closing
//! cannot be written into a thought, and a provider is asked how much the
//! model reasons as an effort, not as a number of tokens, so a thought
//! that runs to its limit is ended here: the reply is dropped where it
//! is, and either continued from the partial thought where the dialect
//! supports it, or asked for again without a thought, with the thought so
//! far and the closing put to the model as a reminder to act on. A thought
//! it has all the same is held to the limit as the first was, a few
//! times over. A provider that refuses to disable reasoning, as OpenRouter
//! does for Inkling 2 Small, is asked for the least effort instead. A
//! plain answer is asked to write its headings itself, and tokens are
//! counted by what the provider said the last request took, with an
//! estimate of what was added since.

mod messages;
mod stream;

use std::{
    io::{BufReader, Read},
    ops::ControlFlow,
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use ureq::Agent;

use crate::{
    model::{
        Answer, Chat, Chunk, Effort, Generation, Model, Reply, Result, Sampling, State, Stats, Turn,
    },
    providers::{Completion, Kind, Params, Provider},
};

use messages::{FRAMING, encode, ended_thought, estimate, tokens_of};
use stream::{Failure, FailureKind, Outcome, Thinking, Usage};

pub use stream::has_reasoning_delta;

/// Default context window for chat completions sessions when none is
/// specified: half of what the models were trained with. Every request
/// sends the whole conversation, and is charged for it, so compacting
/// sooner costs less.
pub const DEFAULT_CONTEXT: usize = 131_072;

/// Most tokens a reply may run to, which every provider of the models
/// allows.
const MAX_REPLY: usize = 32_768;

/// Tokens a plain answer may think for, beside the tokens of the answer:
/// the provider counts both against the most a reply may run to.
const ANSWER_THOUGHT: usize = 2048;

/// Most times the thought of a reply is ended at its limit, which is
/// more than once only where a provider has the model think when it is
/// asked not to. The thought after the last is let run, for the reply
/// that has to come of it.
const ENDINGS: usize = 3;

/// Bytes of a thought to a token, about, as prose runs: a thought is
/// counted against its limit as it streams, in text.
const THOUGHT_BYTES: usize = 4;

/// How often a request that was refused for now, or did not get through,
/// is made again, and how long it waits first. A reply whose stream
/// fails is asked for again as often: on SWE-bench Verified Mini three
/// of Inkling 2 Mini's first five sessions at OpenRouter ended on
/// "Provider returned error" or "The operation was aborted" in a stream.
const RETRIES: [Duration; 2] = [Duration::from_secs(1), Duration::from_secs(4)];

/// Per-request metadata passed to [`Dialect::prepare_request`].
#[derive(Clone, Copy, Debug)]
pub struct RequestMeta<'a> {
    pub sampling: &'a Sampling,
    /// Requested reasoning effort, or `None` to disable reasoning.
    pub effort: Option<Effort>,
    /// Whether the request continues a truncated assistant thought.
    pub continuing: bool,
}

/// Provider-specific behavior on top of the standard chat completions API.
pub trait Dialect: Send + Sync {
    /// Which provider this dialect belongs to.
    fn kind(&self) -> Kind;

    /// Adds provider-specific fields to a chat completions request body:
    /// usage reporting, sampling options beyond `temperature` and `top_p`,
    /// reasoning effort (or disabling reasoning when `meta.effort` is `None`),
    /// and continuation fields when `meta.continuing` is set.
    fn prepare_request(&self, body: &mut Value, meta: RequestMeta<'_>);

    /// Guidance appended when the server rejects authentication (HTTP 401).
    fn auth_refused_hint(&self) -> &'static str;

    /// Whether the server may send reasoning inline inside `content` using
    /// `<think>` tags rather than in a separate reasoning field.
    fn inline_thinking(&self) -> bool {
        false
    }

    /// Whether the server supports continuing a truncated thought by
    /// appending a partial assistant message, preserving the cached prompt.
    fn supports_continuation(&self) -> bool {
        false
    }

    /// Waits for anything the server needs before a cut thought is
    /// continued, if anything.
    fn before_continue(&self, _agent: &Agent, _url: &str, _api_key: Option<&str>) {}
}

/// Connection and generation settings for a chat completions [`Client`].
pub struct Config {
    /// Chat completions endpoint URL.
    pub url: String,
    /// Bearer API key, if the server requires one.
    pub api_key: Option<String>,
    /// Model family and capabilities known to dwim.
    pub model: Model,
    /// Model identifier sent in request bodies.
    pub model_id: String,
    /// Reasoning effort requested for replies.
    pub effort: Effort,
    /// Context window capacity in tokens, or [`DEFAULT_CONTEXT`].
    pub context: Option<usize>,
    /// Sampling temperature override, or the model's default.
    pub temperature: Option<f32>,
}

impl Config {
    /// Builds a configuration from endpoint connection details and shared
    /// generation parameters.
    pub fn new(
        url: impl Into<String>,
        api_key: Option<String>,
        model_id: impl Into<String>,
        params: Params,
    ) -> Self {
        Self {
            url: url.into(),
            api_key,
            model: params.model,
            model_id: model_id.into(),
            effort: params.effort,
            context: params.context,
            temperature: params.temperature,
        }
    }
}

/// A model reached over an HTTP chat completions API.
pub struct Client {
    dialect: Box<dyn Dialect>,
    agent: Agent,
    url: String,
    api_key: Option<String>,
    model: Model,
    model_id: String,
    /// Whether a thought may come inline in `content`, until the server
    /// sends one apart from it.
    inline_thinking: bool,
    /// How much the model reasons before it replies.
    effort: Effort,
    /// Whether the provider has refused to disable reasoning.
    requires_reasoning: bool,
    /// Whether a thought cut at its budget is continued from where it
    /// stopped: where the dialect supports it, until the server refuses.
    continues: bool,
    capacity: usize,
    sampling: Sampling,
    stats: Stats,
    /// The conversation the provider last counted, and its tokens.
    counted: Option<(Chat, usize)>,
}

impl Client {
    /// Opens a chat completions client speaking `dialect` with `config`.
    pub fn new(dialect: impl Dialect + 'static, config: Config) -> Self {
        let agent = Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(30)))
            .build()
            .new_agent();
        let inline_thinking = dialect.inline_thinking();
        let continues = dialect.supports_continuation();
        let sampling = config.model.sampling();
        Self {
            dialect: Box::new(dialect),
            agent,
            url: config.url,
            api_key: config.api_key,
            model: config.model,
            model_id: config.model_id,
            inline_thinking,
            effort: config.model.effort(config.effort),
            requires_reasoning: false,
            continues,
            capacity: config.context.unwrap_or(DEFAULT_CONTEXT),
            sampling: Sampling {
                temperature: config.temperature.unwrap_or(sampling.temperature),
                ..sampling
            },
            stats: Stats::default(),
            counted: None,
        }
    }

    /// The model identifier sent in requests.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Tokens in `chat`: what the provider counted of it, and an estimate
    /// of the turns since.
    fn count(&self, chat: &Chat) -> usize {
        match &self.counted {
            Some((counted, tokens))
                if counted.system == chat.system && chat.turns.starts_with(&counted.turns) =>
            {
                tokens
                    + chat.turns[counted.turns.len()..]
                        .iter()
                        .map(estimate)
                        .sum::<usize>()
            }
            _ => tokens_of(&chat.system) + chat.turns.iter().map(estimate).sum::<usize>(),
        }
    }

    /// Asks for a reply to `messages`, with the tools they declare, of at
    /// most `limit` tokens, reasoned at `effort`, streaming it to
    /// `on_chunk`, and counts what it took. A thought that runs to the
    /// tokens of `ending`, if it has an ending, is ended with the closing
    /// there, as the model's own, and the reply is asked for again, of
    /// as many fewer tokens as the thought so far takes. Where the dialect
    /// continues a reply, it is asked to go on from the thought and the
    /// closing, as the reply's own, so that it keeps the prompt it has
    /// cached; a server that refuses that is asked the other way from then
    /// on. Otherwise the thought and the closing follow the message, and
    /// the reply is asked for without a thought, or with the least of one
    /// where the provider refuses that. A thought of that reply, if it has
    /// one, is ended the same way, [`ENDINGS`] times in all.
    fn complete(
        &mut self,
        (base_messages, tools): (Vec<Value>, Vec<Value>),
        limit: usize,
        effort: Effort,
        ending: Option<(usize, &str)>,
        mut on_chunk: impl FnMut(Chunk) -> ControlFlow<()>,
    ) -> Result<Outcome> {
        let most = ending.map(|(tokens, _)| tokens * THOUGHT_BYTES);
        let mut thought = String::new();
        let mut endings = 0;
        loop {
            // A reply has to come of the thought, so the one after the
            // last ending is let run.
            let most = most.filter(|_| endings < ENDINGS);
            let max_tokens = if endings == 0 {
                limit
            } else {
                limit.saturating_sub(thought.len().div_ceil(THOUGHT_BYTES))
            };
            let continuing = endings > 0 && self.continuing();
            let asked_for = if endings == 0 {
                let body = self.build_request(
                    base_messages.clone(),
                    &tools,
                    max_tokens,
                    RequestMeta {
                        sampling: &self.sampling,
                        effort: Some(effort),
                        continuing: false,
                    },
                );
                self.ask_within(&body, self.thinking(true), most, &mut on_chunk)
            } else if continuing {
                self.dialect
                    .before_continue(&self.agent, &self.url, self.api_key.as_deref());
                let body = self.build_request(
                    self.continued_messages(&base_messages, &thought),
                    &tools,
                    max_tokens,
                    RequestMeta {
                        sampling: &self.sampling,
                        effort: Some(effort),
                        continuing: true,
                    },
                );
                self.ask_within(&body, self.thinking(false), most, &mut on_chunk)
            } else {
                self.ask_unthinking(
                    &base_messages,
                    &tools,
                    max_tokens,
                    &thought,
                    most,
                    &mut on_chunk,
                )
            };
            let (outcome, over) = match asked_for {
                Err(failure) if continuing && failure.kind == FailureKind::Refused => {
                    self.continues = false;
                    continue;
                }
                asked_for => asked_for?,
            };
            if endings > 0 && !outcome.thought.trim().is_empty() {
                thought.push_str("\n\n");
            }
            let Some((_, closing)) = ending.filter(|_| over) else {
                if endings == 0 {
                    return Ok(outcome);
                }
                thought.push_str(outcome.thought.trim());
                return Ok(Outcome {
                    thought,
                    thought_ended: true,
                    ..outcome
                });
            };
            endings += 1;
            thought = format!("{thought}{}\n\n{closing}", outcome.thought.trim());
            if on_chunk(Chunk::Thought(&format!("\n\n{closing}\n"))).is_break() {
                return Ok(Outcome {
                    thought,
                    thought_ended: true,
                    ..outcome
                });
            }
        }
    }

    /// Builds a fresh chat completions request body from `messages` and
    /// `tools`, applying the dialect's fields for `meta`.
    fn build_request(
        &self,
        messages: Vec<Value>,
        tools: &[Value],
        max_tokens: usize,
        meta: RequestMeta<'_>,
    ) -> Value {
        let mut body = json!({
            "model": self.model_id(),
            "messages": messages,
            "stream": true,
            "max_tokens": max_tokens.clamp(1, MAX_REPLY),
            "temperature": self.sampling.temperature,
            "top_p": self.sampling.top_p,
        });
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools.to_vec());
        }
        self.dialect.prepare_request(&mut body, meta);
        body
    }

    /// Whether a thought cut at its budget is continued from where it was:
    /// where the dialect supports continuation, the server has not refused
    /// it, and the model's thought opens in the prompt.
    fn continuing(&self) -> bool {
        self.continues && self.model.opens_thought()
    }

    /// Base `messages` with a partial assistant message carrying the
    /// continued thought appended.
    fn continued_messages(&self, base: &[Value], thought: &str) -> Vec<Value> {
        let mut messages = base.to_vec();
        let start = self.model.thought_to_continue(thought);
        messages.push(json!({ "role": "assistant", "content": "", "reasoning": start }));
        messages
    }

    /// Base `messages` with the ended thought reminder appended to the last
    /// message.
    fn reminder_messages(base: &[Value], thought: &str) -> Vec<Value> {
        let mut messages = base.to_vec();
        if let Some(last) = messages.last_mut() {
            let asked = last["content"].as_str().unwrap_or("");
            last["content"] = Value::String(format!("{asked}\n\n{}", ended_thought(thought)));
        }
        messages
    }

    /// Asks for a reply without a thought after the previous thought was
    /// ended. A provider that refuses to disable reasoning is asked for
    /// the least reasoning instead, then and from then on: OpenRouter
    /// answers "Reasoning is mandatory for this endpoint and cannot be
    /// disabled" for Inkling 2 Small, whoever runs it. A thought the reply
    /// has all the same is held to `most` bytes, as [`Client::ask_within`]
    /// holds it.
    fn ask_unthinking(
        &mut self,
        base_messages: &[Value],
        tools: &[Value],
        max_tokens: usize,
        thought: &str,
        most: Option<usize>,
        on_chunk: &mut impl FnMut(Chunk) -> ControlFlow<()>,
    ) -> std::result::Result<(Outcome, bool), Failure> {
        let messages = Self::reminder_messages(base_messages, thought);
        if !self.requires_reasoning {
            let body = self.build_request(
                messages.clone(),
                tools,
                max_tokens,
                RequestMeta {
                    sampling: &self.sampling,
                    effort: None,
                    continuing: false,
                },
            );
            match self.ask_within(&body, self.thinking(false), most, on_chunk) {
                Err(failure) if failure.kind == FailureKind::Refused => {
                    self.requires_reasoning = true;
                }
                asked => return asked,
            }
        }
        let body = self.build_request(
            messages,
            tools,
            max_tokens,
            RequestMeta {
                sampling: &self.sampling,
                effort: Some(Effort::Low),
                continuing: false,
            },
        );
        self.ask_within(&body, self.thinking(true), most, on_chunk)
    }

    /// Where the thought of a reply comes, `asked` for one or not.
    fn thinking(&self, asked: bool) -> Thinking {
        match (self.inline_thinking, asked && self.model.opens_thought()) {
            (false, _) => Thinking::Apart,
            (true, true) => Thinking::Opened,
            (true, false) => Thinking::Tagged,
        }
    }

    /// Asks for a reply as [`Client::ask`] does, and drops it where its
    /// thought runs to `most` bytes, if they are limited: what there was
    /// of the reply, and whether it was dropped there. A reply whose
    /// stream fails in a way that may pass is asked for again, after a
    /// wait, unless text of it has been passed on, which cannot be taken
    /// back: a thought so far is thought over again.
    fn ask_within(
        &mut self,
        body: &Value,
        thinking: Thinking,
        most: Option<usize>,
        on_chunk: &mut impl FnMut(Chunk) -> ControlFlow<()>,
    ) -> std::result::Result<(Outcome, bool), Failure> {
        let mut retries = RETRIES.iter();
        let mut retried = Vec::new();
        loop {
            let mut bytes = 0;
            let mut over = false;
            let mut shown = false;
            let asked = self.ask(body, thinking, |chunk| {
                let thinking = matches!(chunk, Chunk::Thought(_));
                if let Chunk::Thought(piece) = &chunk {
                    bytes += piece.len();
                }
                shown |= matches!(chunk, Chunk::Text(_));
                on_chunk(chunk)?;
                if thinking && most.is_some_and(|most| bytes >= most) {
                    over = true;
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            });
            match asked {
                Ok(mut outcome) => {
                    outcome.retried = retried;
                    return Ok((outcome, over));
                }
                Err(failure) if failure.kind == FailureKind::Transient && !shown => {
                    match retries.next() {
                        Some(wait) => {
                            retried.push(failure.message);
                            thread::sleep(*wait);
                        }
                        None => return Err(failure),
                    }
                }
                Err(failure) => return Err(failure),
            }
        }
    }

    /// Posts a request for a reply, reads the reply as it streams to
    /// `on_chunk`, and counts what the provider says it took: a reply
    /// ended early is not counted, since the provider does not get to say.
    fn ask(
        &mut self,
        body: &Value,
        thinking: Thinking,
        on_chunk: impl FnMut(Chunk) -> ControlFlow<()>,
    ) -> std::result::Result<Outcome, Failure> {
        let started = Instant::now();
        // A request that does not get through has been made again by
        // the time it fails.
        let response = self.post(&body.to_string())?;
        let waited = started.elapsed().as_secs_f64();
        let name = self.dialect.kind().name();
        let outcome = stream::read(BufReader::new(response), name, thinking, on_chunk)?;
        self.inline_thinking &= !outcome.apart;
        if let Some(usage) = outcome.usage {
            let generating = started.elapsed().as_secs_f64() - waited;
            let share = usage.reasoning as f64 / usage.completion.max(1) as f64;
            let stats = &mut self.stats;
            stats.cached.tokens += usage.cached;
            stats.prompt.tokens += usage.prompt - usage.cached.min(usage.prompt);
            stats.prompt.seconds += waited;
            stats.thought.tokens += usage.reasoning;
            stats.thought.seconds += generating * share;
            stats.answer.tokens += usage.completion - usage.reasoning.min(usage.completion);
            stats.answer.seconds += generating * (1.0 - share);
            stats.cost += usage.cost;
        }
        Ok(outcome)
    }

    /// Posts a request, again after a wait if it is refused for now or
    /// does not get through, and returns the body of the answer, which is
    /// the reply as it streams. A request the provider will not take as it
    /// is, whenever it is made, is one it refused for what it asks.
    fn post(&self, body: &str) -> std::result::Result<impl Read + use<>, Failure> {
        let name = self.dialect.kind().name();
        let mut retries = RETRIES.iter();
        loop {
            let mut request = self.agent.post(&self.url);
            if let Some(key) = self.api_key.as_deref().filter(|key| !key.is_empty()) {
                request = request.header("Authorization", &format!("Bearer {key}"));
            }
            let sent = request
                .header("Content-Type", "application/json")
                .header("X-Title", "dwim")
                .send(body);
            let failure = match sent {
                Ok(response) if response.status().is_success() => {
                    return Ok(response.into_body().into_reader());
                }
                Ok(response) => {
                    let status = response.status();
                    let text = response.into_body().read_to_string().unwrap_or_default();
                    let message = match serde_json::from_str::<Value>(&text) {
                        Ok(answer) if answer.get("error").is_some() => {
                            stream::error_message(name, &answer["error"])
                        }
                        _ => format!("{name}: {status}"),
                    };
                    if status.as_u16() == 401 {
                        return Err(Failure::fatal(format!(
                            "{message} · the key to {name} was refused: {}",
                            self.dialect.auth_refused_hint()
                        )));
                    }
                    if !(status.as_u16() == 429 || status.is_server_error()) {
                        return Err(Failure::refused(message));
                    }
                    message
                }
                Err(e) => format!("{name}: {e}"),
            };
            match retries.next() {
                Some(wait) => thread::sleep(*wait),
                None => return Err(Failure::fatal(failure)),
            }
        }
    }

    /// Where `chat` is once `reply` follows it: counted by the provider
    /// if the reply's stream said what it `used`, and estimated otherwise,
    /// as when the reply was ended early.
    fn after(&mut self, chat: &Chat, reply: Turn, used: Option<Usage>) -> State {
        let kept = matches!(&reply, Turn::Reply { thought, .. } if !thought.is_empty());
        let tokens = match used {
            // A thought the reply keeps goes back with the turn's
            // requests; one it does not is no part of what goes on.
            Some(usage) if kept => usage.prompt + usage.completion,
            Some(usage) => usage.prompt + usage.completion - usage.reasoning.min(usage.completion),
            None => self.count(chat) + estimate(&reply),
        };
        let mut counted = chat.clone();
        counted.turns.push(reply);
        self.counted = Some((counted, tokens));
        State {
            tokens,
            stats: self.stats,
        }
    }
}

impl Provider for Client {
    fn kind(&self) -> Kind {
        self.dialect.kind()
    }

    fn target(&self) -> String {
        format!("{} · {}", self.dialect.kind().name(), self.model_id)
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn sampling(&self) -> Sampling {
        self.sampling
    }

    fn measure(&mut self, turn: &Turn) -> Result<usize> {
        Ok(estimate(turn))
    }

    fn answer_tokens(&mut self, message: &str, limit: usize) -> Result<usize> {
        Ok(estimate(&Turn::User(message.to_string())) + limit + FRAMING)
    }

    /// Nothing is read ahead of a request: where the conversation is said
    /// to be is what the provider last counted, and an estimate of the
    /// rest.
    fn read(&mut self, chat: &Chat, _: &mut dyn FnMut(usize, usize)) -> Result<State> {
        Ok(State {
            tokens: self.count(chat),
            stats: self.stats,
        })
    }

    fn reply(
        &mut self,
        chat: &Chat,
        generation: &Generation,
        on_chunk: &mut dyn FnMut(Chunk) -> ControlFlow<()>,
    ) -> Result<Completion> {
        let room = self
            .capacity
            .saturating_sub(self.count(chat) + generation.reserve);
        if room == 0 {
            // The reply is stopped short before it starts, as one that
            // ran out of room is, for the conversation to be compacted.
            return Ok(Completion {
                reply: Reply {
                    cut: true,
                    ..Reply::default()
                },
                text: String::new(),
                thought: String::new(),
                state: State {
                    tokens: self.count(chat),
                    stats: self.stats,
                },
            });
        }
        let outcome = self.complete(
            encode(chat),
            room,
            self.effort,
            generation.thought_limit.zip(generation.closing.as_deref()),
            on_chunk,
        )?;
        let reply = Turn::Reply {
            text: outcome.text.clone(),
            calls: outcome.calls.clone(),
            thought: outcome.thought.clone(),
        };
        let state = self.after(chat, reply, outcome.usage);
        let capped = outcome.cut && room > MAX_REPLY;
        Ok(Completion {
            reply: Reply {
                calls: outcome.calls,
                cut: outcome.cut && !capped,
                thought_ended: outcome.thought_ended,
                provider: outcome.provider,
                retried: outcome.retried,
                capped,
                unfinished: outcome.unfinished.filter(|_| capped),
            },
            text: outcome.text,
            thought: outcome.thought,
            state,
        })
    }

    fn answer(
        &mut self,
        chat: &Chat,
        heads: &[(&str, usize)],
        limit: usize,
        _: &Generation,
        on_text: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<(Answer, State)> {
        // A plain answer calls no tools, so none are declared.
        let (mut messages, _) = encode(chat);
        // The headings cannot be written into the answer for the model, so
        // it is asked to write them, and how much goes under each is its
        // own to judge.
        if !heads.is_empty()
            && let Some(last) = messages.last_mut()
        {
            let heads: Vec<&str> = heads.iter().map(|(head, _)| head.trim()).collect();
            let asked = format!(
                "{}\n\nWrite each of these headings yourself, at the start of a line, in this order, each followed by its section: {}",
                last["content"].as_str().unwrap_or(""),
                heads.join(" ")
            );
            last["content"] = Value::String(asked);
        }
        // A plain answer's thought has no closing to be ended with, so
        // it is asked to be brief, whatever the session reasons at, and
        // not to take the answer's tokens.
        let outcome = self.complete(
            (messages, Vec::new()),
            limit + ANSWER_THOUGHT,
            Effort::Low,
            None,
            |chunk| match chunk {
                Chunk::Text(text) => on_text(text),
                _ => ControlFlow::Continue(()),
            },
        )?;
        // A plain answer stands without its thought.
        let reply = Turn::Reply {
            text: outcome.text.clone(),
            calls: Vec::new(),
            thought: String::new(),
        };
        let state = self.after(chat, reply, outcome.usage);
        let answer = Answer {
            text: outcome.text,
            cut: outcome.cut,
        };
        Ok((answer, state))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, Read, Write},
        net::TcpListener,
    };

    use super::*;
    use crate::{
        providers::{Conversation, endpoint::Endpoint, openrouter::OpenRouter},
        tools::ToolCall,
    };

    /// A reply as a provider streams it: an event for each delta, and
    /// then what it used.
    fn events(deltas: &[Value]) -> String {
        let mut body = String::new();
        for delta in deltas {
            let event = json!({ "choices": [{ "delta": delta }] });
            body.push_str(&format!("data: {event}\n\n"));
        }
        let usage =
            json!({ "choices": [], "usage": { "prompt_tokens": 10, "completion_tokens": 2 } });
        body.push_str(&format!("data: {usage}\n\ndata: [DONE]\n\n"));
        body
    }

    /// The answer of a provider that refuses a request for what it asks.
    fn refusal(message: &str) -> String {
        let body = json!({ "error": { "message": message, "code": 400 } }).to_string();
        format!(
            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    /// A client pointed at a local test server answering with `replies` in turn.
    fn client(replies: Vec<String>) -> (Client, thread::JoinHandle<Vec<Value>>) {
        client_at(Model::Qwen4Max, replies)
    }

    fn client_at(model: Model, replies: Vec<String>) -> (Client, thread::JoinHandle<Vec<Value>>) {
        client_with(OpenRouter, model, replies)
    }

    fn client_with(
        dialect: impl Dialect + 'static,
        model: Model,
        replies: Vec<String>,
    ) -> (Client, thread::JoinHandle<Vec<Value>>) {
        let (url, serving) = server(replies);
        let model_id = dialect
            .kind()
            .model_id(model)
            .unwrap_or_else(|| model.name());
        let client = Client::new(
            dialect,
            Config::new(
                url,
                Some("key".to_string()),
                model_id,
                Params {
                    model,
                    effort: Effort::Xhigh,
                    context: None,
                    temperature: None,
                },
            ),
        );
        (client, serving)
    }

    /// Endpoint dialect without `/slots` settling for local mock servers.
    fn endpoint_dialect(parses_tools: bool) -> Endpoint {
        Endpoint {
            parses_tools,
            settle_slots: false,
        }
    }

    /// A thought that runs past a limit of two tokens, and an answer that
    /// never comes of it.
    fn thinking_long() -> String {
        let thinking: Vec<Value> = (0..50)
            .map(|_| json!({ "reasoning": "Let me reconsider. " }))
            .chain([json!({ "content": "Never said." })])
            .collect();
        events(&thinking)
    }

    /// Asks `provider` for a reply to "Fix it." with a thought of two
    /// tokens at most.
    fn reply_thinking_briefly(provider: &mut Client) -> Completion {
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        let generation = Generation {
            reserve: 0,
            thought_limit: Some(2),
            closing: Some("I will decide now.".to_string()),
        };
        provider
            .reply(&chat, &generation, &mut |_| ControlFlow::Continue(()))
            .unwrap()
    }

    fn server(replies: Vec<String>) -> (String, thread::JoinHandle<Vec<Value>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let serving = thread::spawn(move || {
            let mut asked = Vec::new();
            for reply in replies {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream);
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let line = line.trim().to_ascii_lowercase();
                    if let Some(value) = line.strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                    if line.is_empty() {
                        break;
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                asked.push(serde_json::from_slice(&body).unwrap());
                // A reply that is a whole answer, as a refusal is, goes
                // as it is.
                let answer = if reply.starts_with("HTTP/") {
                    reply
                } else {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{reply}"
                    )
                };
                // A client that has heard enough is gone before the end.
                let _ = reader.get_mut().write_all(answer.as_bytes());
            }
            asked
        });
        (url, serving)
    }

    #[test]
    fn a_reply_is_asked_at_the_effort_of_the_session_and_a_plain_answer_at_low() {
        let (mut provider, serving) = client(vec![
            events(&[json!({ "content": "Done." })]),
            events(&[json!({ "content": "A note." })]),
        ]);
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        let generation = Generation {
            reserve: 0,
            thought_limit: Some(2048),
            closing: Some("I will decide now.".to_string()),
        };
        provider
            .reply(&chat, &generation, &mut |_| ControlFlow::Continue(()))
            .unwrap();
        provider
            .answer(&chat, &[], 100, &generation, &mut |_| {
                ControlFlow::Continue(())
            })
            .unwrap();
        let asked = serving.join().unwrap();

        assert_eq!(asked[0]["reasoning"], json!({ "effort": "xhigh" }));
        assert_eq!(asked[1]["reasoning"], json!({ "effort": "low" }));
    }

    #[test]
    fn a_model_is_asked_at_an_effort_its_template_has() {
        // Qwen4's template has no medium, and a provider lists none for it.
        let (url, serving) = server(vec![events(&[json!({ "content": "Done." })])]);
        let mut provider = Client::new(
            OpenRouter,
            Config::new(
                url,
                Some("key".to_string()),
                Kind::OpenRouter.model_id(Model::Qwen35b).unwrap(),
                Params {
                    model: Model::Qwen35b,
                    effort: Effort::Medium,
                    context: None,
                    temperature: None,
                },
            ),
        );
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        provider
            .reply(&chat, &Generation::default(), &mut |_| {
                ControlFlow::Continue(())
            })
            .unwrap();

        let asked = serving.join().unwrap();
        assert_eq!(asked[0]["reasoning"], json!({ "effort": "high" }));
    }

    #[test]
    fn a_reply_whose_stream_fails_is_asked_for_again() {
        let failed = |delta: Value| {
            let event = json!({ "choices": [{ "delta": delta }] });
            let error = json!({ "error": { "code": 502, "message": "Provider returned error" } });
            format!("data: {event}\n\ndata: {error}\n\n")
        };
        let good =
            json!({ "provider": "Somewhere", "choices": [{ "delta": { "content": "Done." } }] });
        let (mut provider, serving) = client(vec![
            failed(json!({ "reasoning": "Let me see." })),
            format!("data: {good}\n\ndata: [DONE]\n\n"),
            failed(json!({ "content": "It is" })),
        ]);
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        let generation = Generation {
            reserve: 0,
            thought_limit: None,
            closing: None,
        };
        let completion = provider
            .reply(&chat, &generation, &mut |_| ControlFlow::Continue(()))
            .unwrap();
        assert_eq!(completion.text, "Done.");
        assert_eq!(completion.reply.provider.as_deref(), Some("Somewhere"));
        assert_eq!(completion.reply.retried.len(), 1, "{:?}", completion.reply);
        let error = provider
            .reply(&chat, &generation, &mut |_| ControlFlow::Continue(()))
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("Provider returned error"),
            "{error}"
        );
        assert_eq!(serving.join().unwrap().len(), 3);
    }

    #[test]
    fn a_thought_the_prompt_opened_at_the_users_server_is_held_to_its_limit_and_not_shown() {
        // As vLLM without a reasoning parser sends Qwen's thought.
        let thinking: Vec<Value> = (0..50)
            .map(|_| json!({ "content": "Let me reconsider. " }))
            .collect();
        let (mut provider, serving) = client_at(
            Model::Qwen35b,
            vec![events(&thinking), events(&[json!({ "content": "Done." })])],
        );
        provider.inline_thinking = true;
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        let generation = Generation {
            reserve: 0,
            thought_limit: Some(2),
            closing: Some("I will decide now.".to_string()),
        };
        let mut shown = String::new();
        let completion = provider
            .reply(&chat, &generation, &mut |chunk| {
                if let Chunk::Text(piece) = chunk {
                    shown.push_str(piece);
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        serving.join().unwrap();

        assert_eq!(shown, "Done.");
        assert!(completion.reply.thought_ended);
        assert!(completion.thought.starts_with("Let me reconsider."));
    }

    #[test]
    fn a_server_seen_to_send_the_thought_apart_has_the_text_of_its_replies_shown_as_text() {
        let (mut provider, serving) = client_at(
            Model::Qwen35b,
            vec![
                events(&[
                    json!({ "reasoning_content": "Hm." }),
                    json!({ "content": "One." }),
                ]),
                events(&[json!({ "content": "Two." })]),
            ],
        );
        provider.inline_thinking = true;
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        for answer in ["One.", "Two."] {
            let mut thought = String::new();
            let completion = provider
                .reply(&chat, &Generation::default(), &mut |chunk| {
                    if let Chunk::Thought(piece) = chunk {
                        thought.push_str(piece);
                    }
                    ControlFlow::Continue(())
                })
                .unwrap();
            assert_eq!(completion.text, answer);
            assert!(answer == "One." || thought.is_empty(), "{thought:?}");
        }
        serving.join().unwrap();
    }

    #[test]
    fn a_thought_that_runs_to_its_limit_is_ended_and_the_reply_asked_again() {
        let thinking: Vec<Value> = (0..50)
            .map(|_| json!({ "reasoning": "Let me reconsider. " }))
            .chain([json!({ "content": "Never said." })])
            .collect();
        let (mut provider, serving) = client(vec![
            events(&thinking),
            events(&[json!({ "content": "Done." })]),
        ]);
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        let generation = Generation {
            reserve: 0,
            thought_limit: Some(2),
            closing: Some("I will decide now.".to_string()),
        };
        let mut thoughts = String::new();
        let completion = provider
            .reply(&chat, &generation, &mut |chunk| {
                if let Chunk::Thought(piece) = chunk {
                    thoughts.push_str(piece);
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        let asked = serving.join().unwrap();

        assert_eq!(completion.text, "Done.");
        assert!(completion.reply.thought_ended);
        assert_eq!(
            completion.thought,
            "Let me reconsider.\n\nI will decide now."
        );
        assert_eq!(thoughts, "Let me reconsider. \n\nI will decide now.\n");
        assert_eq!(asked.len(), 2);
        let last = asked[1]["messages"].as_array().unwrap().last().unwrap();
        let content = last["content"].as_str().unwrap();
        assert_eq!(last["role"], "user");
        assert!(content.starts_with("Fix it."), "{content}");
        assert!(
            content.contains("Let me reconsider.\n\nI will decide now."),
            "{content}"
        );
    }

    #[test]
    fn a_thought_that_runs_to_its_limit_is_continued_from_where_it_was_at_a_server_that_continues()
    {
        let (mut provider, serving) = client_with(
            endpoint_dialect(false),
            Model::Qwen35b,
            vec![thinking_long(), events(&[json!({ "content": "Done." })])],
        );
        provider.capacity = 4_000;
        let completion = reply_thinking_briefly(&mut provider);
        let asked = serving.join().unwrap();

        assert_eq!(completion.text, "Done.");
        assert!(completion.reply.thought_ended);
        assert_eq!(asked.len(), 2);
        let first = asked[0]["messages"].as_array().unwrap();
        let second = asked[1]["messages"].as_array().unwrap();
        assert_eq!(second[..first.len()], first[..]);
        assert_eq!(second.len(), first.len() + 1);
        let last = second.last().unwrap();
        assert_eq!(last["role"], "assistant");
        let thought = "Let me reconsider.\n\nI will decide now.";
        let sent = format!("{thought}\n</think>\n\n");
        assert_eq!(last["reasoning_content"], sent.as_str());
        assert_eq!(asked[1]["continue_final_message"], true);
        assert_eq!(asked[1]["add_generation_prompt"], false);
        assert_eq!(
            asked[1]["chat_template_kwargs"],
            asked[0]["chat_template_kwargs"]
        );
        assert!(
            asked[1]["max_tokens"].as_u64() < asked[0]["max_tokens"].as_u64(),
            "{asked:?}"
        );
    }

    #[test]
    fn a_server_that_refuses_to_continue_a_reply_is_asked_the_other_way_from_then_on() {
        let (mut provider, serving) = client_with(
            endpoint_dialect(false),
            Model::Qwen35b,
            vec![
                thinking_long(),
                refusal("continue_final_message is not supported"),
                events(&[json!({ "content": "Done." })]),
                thinking_long(),
                events(&[json!({ "content": "Done again." })]),
            ],
        );
        let completion = reply_thinking_briefly(&mut provider);
        assert_eq!(completion.text, "Done.");
        let again = reply_thinking_briefly(&mut provider);
        assert_eq!(again.text, "Done again.");
        let asked = serving.join().unwrap();

        assert_eq!(asked.len(), 5);
        for at in [2, 4] {
            let last = asked[at]["messages"].as_array().unwrap().last().unwrap();
            assert_eq!(last["role"], "user", "{at}");
            assert!(
                last["content"]
                    .as_str()
                    .unwrap()
                    .contains("Let me reconsider."),
                "{at}"
            );
            assert_eq!(asked[at].get("continue_final_message"), None, "{at}");
            assert_eq!(asked[at].get("add_generation_prompt"), None, "{at}");
        }
    }

    #[test]
    fn a_thought_of_the_reply_asked_again_is_held_to_the_limit_too() {
        let thinking: Vec<Value> = (0..50)
            .map(|_| json!({ "reasoning": "Once more. " }))
            .chain([json!({ "content": "Done." })])
            .collect();
        let (mut provider, serving) = client(vec![events(&thinking); 4]);
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        let generation = Generation {
            reserve: 0,
            thought_limit: Some(2),
            closing: Some("I will decide now.".to_string()),
        };
        let completion = provider
            .reply(&chat, &generation, &mut |_| ControlFlow::Continue(()))
            .unwrap();
        let asked = serving.join().unwrap();

        assert_eq!(completion.text, "Done.");
        assert!(completion.reply.thought_ended);
        assert_eq!(asked.len(), 4);
        assert_eq!(completion.thought.matches("I will decide now.").count(), 3);
        assert!(
            completion
                .thought
                .starts_with("Once more.\n\nI will decide now.\n\nOnce more.\n\nI will"),
            "{}",
            completion.thought
        );
        assert_eq!(asked[0]["reasoning"], json!({ "effort": "xhigh" }));
        for request in &asked[1..] {
            assert_eq!(request["reasoning"], json!({ "effort": "none" }));
        }
        let last = asked[3]["messages"].as_array().unwrap().last().unwrap();
        let content = last["content"].as_str().unwrap();
        assert_eq!(content.matches("Fix it.").count(), 1, "{content}");
        assert_eq!(content.matches("I will decide now.").count(), 3);
    }

    fn capped_at_the_limit() -> String {
        let call = json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "function": {
            "name": "write",
            "arguments": "{\"path\": \"big.txt\", \"content\": \"aaaa"
        } }] } }] });
        let end = json!({ "choices": [{ "delta": {}, "finish_reason": "length" }] });
        format!("data: {call}\n\ndata: {end}\n\ndata: [DONE]\n\n")
    }

    #[test]
    fn a_reply_cut_at_the_most_one_reply_may_have_is_not_taken_for_a_full_context() {
        let (mut provider, serving) = client(vec![capped_at_the_limit()]);
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Write it.".to_string())],
        };
        let generation = Generation {
            reserve: 0,
            thought_limit: None,
            closing: None,
        };
        let completion = provider
            .reply(&chat, &generation, &mut |_| ControlFlow::Continue(()))
            .unwrap();
        serving.join().unwrap();

        assert!(completion.reply.capped);
        assert!(!completion.reply.cut);
        assert_eq!(completion.reply.unfinished.as_deref(), Some("write"));
    }

    #[test]
    fn a_reply_cut_for_room_in_a_small_context_is_cut() {
        let (mut provider, serving) = client(vec![capped_at_the_limit()]);
        provider.capacity = 4096;
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Write it.".to_string())],
        };
        let generation = Generation {
            reserve: 0,
            thought_limit: None,
            closing: None,
        };
        let completion = provider
            .reply(&chat, &generation, &mut |_| ControlFlow::Continue(()))
            .unwrap();
        serving.join().unwrap();

        assert!(completion.reply.cut);
        assert!(!completion.reply.capped);
    }

    #[test]
    fn the_model_is_told_its_call_was_too_long_and_the_conversation_is_kept() {
        let (provider, serving) = client(vec![
            capped_at_the_limit(),
            events(&[json!({ "content": "I will write it in parts." })]),
        ]);
        let dir = std::env::temp_dir();
        let mut harness =
            crate::harness::Harness::new(Conversation::new(provider), &dir, |_| Ok(())).unwrap();
        let mut events = Vec::new();
        harness
            .send("Write big.txt.", |event| {
                events.push(format!("{event:?}"));
                ControlFlow::Continue(())
            })
            .unwrap();
        let asked = serving.join().unwrap();

        assert_eq!(asked.len(), 2);
        let last = asked[1]["messages"].as_array().unwrap().last().unwrap();
        let told = last["content"].as_str().unwrap();
        assert!(told.contains("a call to write"), "{told}");
        assert!(
            !events
                .iter()
                .any(|event| event.contains("Compact") || event == "Cut"),
            "{events:?}"
        );
    }

    #[test]
    fn a_provider_that_refuses_a_reply_without_a_thought_is_asked_for_the_least_thought() {
        let thinking: Vec<Value> = (0..50)
            .map(|_| json!({ "reasoning": "Let me reconsider. " }))
            .collect();
        let (mut provider, serving) = client_at(
            Model::InklingSmall,
            vec![
                events(&thinking),
                refusal("Reasoning is mandatory for this endpoint and cannot be disabled."),
                events(&[json!({ "content": "Done." })]),
                events(&thinking),
                events(&[json!({ "content": "Done again." })]),
            ],
        );
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        let generation = Generation {
            reserve: 0,
            thought_limit: Some(2),
            closing: Some("I will decide now.".to_string()),
        };
        for answer in ["Done.", "Done again."] {
            let completion = provider
                .reply(&chat, &generation, &mut |_| ControlFlow::Continue(()))
                .unwrap();
            assert_eq!(completion.text, answer);
            assert!(completion.reply.thought_ended);
            assert_eq!(
                completion.thought,
                "Let me reconsider.\n\nI will decide now."
            );
        }
        let asked = serving.join().unwrap();

        let efforts: Vec<&str> = asked
            .iter()
            .map(|request| request["reasoning"]["effort"].as_str().unwrap())
            .collect();
        assert_eq!(efforts, ["xhigh", "none", "low", "xhigh", "low"]);
        assert_eq!(asked[1]["messages"], asked[2]["messages"]);
    }

    #[test]
    fn a_request_refused_for_what_it_asks_fails_the_reply() {
        let (mut provider, serving) = client(vec![refusal("No such model.")]);
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![Turn::User("Fix it.".to_string())],
        };
        let failure = provider
            .reply(&chat, &Generation::default(), &mut |_| {
                ControlFlow::Continue(())
            })
            .unwrap_err();
        assert_eq!(failure.to_string(), "OpenRouter: No such model.");
        assert_eq!(serving.join().unwrap().len(), 1);
    }

    /// A system prompt that declares a tool as the harness does.
    const SYSTEM: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"bash\", \"description\": \"Run.\", \"parameters\": {\"type\": \"object\", \"properties\": {}, \"required\": []}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format:\n\n<tool_call>\n</tool_call>\n\n<IMPORTANT>\nReminder\n</IMPORTANT>\n\nBe brief.";

    #[test]
    fn the_users_server_can_choose_a_tool_for_a_reply() {
        let (url, serving) = server(vec![events(&[json!({
            "tool_calls": [{ "index": 0, "function": { "name": "bash", "arguments": "{}" } }]
        })])]);
        let model = Model::Qwen35b;
        let mut provider = Client::new(
            endpoint_dialect(true),
            Config::new(
                url,
                None,
                model.name(),
                Params {
                    model,
                    effort: Effort::Low,
                    context: None,
                    temperature: None,
                },
            ),
        );
        let chat = Chat {
            system: SYSTEM.to_string(),
            turns: vec![Turn::User("Call bash.".to_string())],
        };
        let completion = provider
            .reply(&chat, &Generation::default(), &mut |_| {
                ControlFlow::Continue(())
            })
            .unwrap();
        let asked = serving.join().unwrap();
        assert_eq!(asked[0]["tools"][0]["function"]["name"], "bash");
        let choice = &asked[0]["tool_choice"];
        assert!(choice.is_null() || choice == "auto", "{choice}");
        let [call] = completion.reply.calls.as_slice() else {
            panic!("expected one tool call: {completion:?}");
        };
        assert_eq!(ToolCall::parse(call).unwrap().name, "bash");
    }
}
