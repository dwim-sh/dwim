//! The model as the dwim server has it, reached over HTTP: a
//! [`Provider`], asked with the whole conversation each time, in the
//! OpenAI chat completions API the server speaks to everyone, with what a
//! session of dwim's own asks and is told beside, as
//! [`crate::server::protocol`] has it.
//!
//! The system prompt goes as the harness wrote it, with the tools declared
//! in it: the server's model reads it as it is, so nothing is taken out of
//! it to be declared apart, as it is for a host. What the server can do
//! and a host cannot is asked of it: a thought is held to its limit where
//! it is made, a plain answer is written under its heads, and tokens are
//! counted, not estimated.

use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::{Shutdown, TcpStream},
    ops::ControlFlow,
    time::Duration,
};

use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use ureq::Agent;

use crate::{
    model::{Answer, Chat, Chunk, Generation, Result, Sampling, Size, State, Turn},
    providers::{
        Completion, Kind, Provider,
        openai::{
            messages::messages,
            stream::{self, Thinking},
        },
    },
    server::{
        self,
        protocol::{
            Asked, Count, Interrupt, Measure, Open, Opened, Retired, Said, Status, Welcome,
        },
    },
};

/// Longest the server has to take a connection, and to answer what it
/// answers without the model: who it is, and a count of tokens.
const REACHING: Duration = Duration::from_secs(5);
const ASKING: Duration = Duration::from_secs(30);

/// What the server is called where a failure of its stream is told.
const NAME: &str = "dwim server";

/// Where a dwim server is, and how it is asked.
#[derive(Clone)]
pub struct Address {
    /// The server's host and port.
    at: String,
    agent: Agent,
}

impl Address {
    /// The server at `at`, a host and a port.
    pub fn new(at: &str) -> Self {
        // The server is asked itself, whatever proxy the environment
        // names for the rest of the network.
        let agent = Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(REACHING))
            .proxy(None)
            .build()
            .new_agent();
        Self {
            at: at.to_string(),
            agent,
        }
    }

    /// The server this machine's sessions are on, as
    /// [`server::address`] has it.
    pub fn local() -> Self {
        Self::new(&server::address())
    }

    /// The host and the port.
    pub fn at(&self) -> &str {
        &self.at
    }

    /// Whether the server is on this machine, where a session may start
    /// it.
    pub fn is_here(&self) -> bool {
        let host = self
            .at
            .rsplit_once(':')
            .map_or(self.at.as_str(), |(host, _)| host);
        matches!(host, "127.0.0.1" | "localhost" | "[::1]" | "0.0.0.0")
    }

    /// Whether anything takes a connection at the address, a dwim server
    /// or not.
    pub fn answers(&self) -> bool {
        TcpStream::connect(self.reached()).is_ok()
    }

    /// Asks the server who it is.
    pub fn hello(&self) -> Result<Welcome> {
        let response = self
            .agent
            .get(self.url("/dwim"))
            .config()
            .timeout_global(Some(REACHING))
            .build()
            .call()?;
        answer(response)
    }

    /// Asks the server to go, and returns how many sessions it exits
    /// after.
    pub fn retire(&self) -> Result<usize> {
        let retired: Retired = self.ask("/dwim/retire", &json!({}))?;
        Ok(retired.sessions)
    }

    /// Opens a session: a conversation with the model, sampled at
    /// `temperature` or as the model's file recommends, drafting
    /// `speculate` tokens after each token picked. Waits for the model to
    /// load if it is loading, reporting how that goes to `on_status`. The
    /// session lasts as long as the connection it is opened on, which the
    /// client holds.
    pub fn open(
        self,
        temperature: Option<f32>,
        speculate: usize,
        mut on_status: impl FnMut(Status),
    ) -> Result<Client> {
        let open = serde_json::to_vec(&Open {
            temperature,
            speculate,
        })?;
        let mut held = TcpStream::connect(self.reached())
            .map_err(|e| format!("the dwim server at {} does not answer: {e}", self.at))?;
        let _ = held.set_nodelay(true);
        write!(
            held,
            "POST /dwim/session HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            self.at,
            open.len()
        )?;
        held.write_all(&open)?;
        let mut reader = BufReader::new(held.try_clone()?);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let streamed = line.split_whitespace().nth(1) == Some("200");
        let mut length = 0;
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':')
                && name.eq_ignore_ascii_case("content-length")
            {
                length = value.trim().parse().unwrap_or(0);
            }
        }
        if !streamed {
            let mut body = vec![0; length];
            reader.read_exact(&mut body)?;
            return Err(refusal(&String::from_utf8_lossy(&body)).into());
        }
        let opened = loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                return Err("the dwim server hung up".into());
            }
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let event: Value = serde_json::from_str(data.trim())?;
            if let Some(error) = event.get("error") {
                return Err(error["message"]
                    .as_str()
                    .unwrap_or("the dwim server refused the session")
                    .into());
            }
            match serde_json::from_value(event["dwim"].clone()) {
                Ok(Said::Status(status)) => on_status(status),
                Ok(Said::Opened(opened)) => break opened,
                _ => {}
            }
        };
        let Opened {
            session,
            device,
            size,
            capacity,
            sampling,
        } = opened;
        Ok(Client {
            address: self,
            held,
            session,
            device,
            size,
            capacity,
            sampling,
            on_status: Box::new(|_| {}),
        })
    }

    /// Asks `path` of the server with `body`, for what it answers at once.
    fn ask<T: DeserializeOwned>(&self, path: &str, body: &impl Serialize) -> Result<T> {
        let response = self
            .agent
            .post(self.url(path))
            .header("Content-Type", "application/json")
            .config()
            .timeout_global(Some(ASKING))
            .build()
            .send(serde_json::to_string(body)?)?;
        answer(response)
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.reached())
    }

    /// The address as a connection is made to it: this machine, where the
    /// address is the one a server listens at on every interface.
    fn reached(&self) -> String {
        match self.at.strip_prefix("0.0.0.0:") {
            Some(port) => format!("127.0.0.1:{port}"),
            None => self.at.clone(),
        }
    }
}

/// What the server answered, read as the type asked for, or what it said
/// was wrong.
fn answer<T: DeserializeOwned>(response: ureq::http::Response<ureq::Body>) -> Result<T> {
    let answered = response.status().is_success();
    let text = response.into_body().read_to_string()?;
    if !answered {
        return Err(refusal(&text).into());
    }
    Ok(serde_json::from_str(&text)
        .map_err(|e| format!("unexpected answer from the dwim server: {e}"))?)
}

/// What a refusal says is wrong, as the server words it.
fn refusal(text: &str) -> String {
    serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|body| Some(body["error"]["message"].as_str()?.to_string()))
        .unwrap_or_else(|| "what answers is not a dwim server".to_string())
}

/// A session on the dwim server. The server keeps what the session has
/// read of a conversation, so a request that goes on from the last costs
/// only what it adds, and keeps the session for as long as the connection
/// it was opened on is held.
pub struct Client {
    address: Address,
    held: TcpStream,
    session: usize,
    device: String,
    size: Size,
    capacity: usize,
    sampling: Sampling,
    /// Told when the server has this session wait for another's request.
    on_status: Box<dyn FnMut(Status) + Send>,
}

impl Client {
    /// Ends the session: the server is told it is over, and whatever is
    /// asked of it after fails.
    pub fn close(&mut self) {
        let _ = self.held.shutdown(Shutdown::Both);
    }

    /// The name of the device the model runs on.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// The model's size on its device.
    pub fn size(&self) -> Size {
        self.size
    }

    /// Has `on_status` told what the server is doing while a request of
    /// this session's waits: that the model is busy with another's.
    pub fn on_status(&mut self, on_status: impl FnMut(Status) + Send + 'static) {
        self.on_status = Box::new(on_status);
    }

    /// What the session asks of a reply made as `generation` has it.
    fn asked(&self, generation: &Generation) -> Asked {
        Asked {
            session: Some(self.session),
            reserve: generation.reserve,
            thought_limit: generation.thought_limit,
            closing: generation.closing.clone(),
            heads: None,
        }
    }

    /// Asks for a reply with `body`, a chat completions request, showing
    /// `on_chunk` the reply as it streams and `on_progress` how the
    /// reading of a prompt goes, and returns what the server says the
    /// reply came to. When `on_chunk` breaks, the server is asked to end
    /// the reply early, and what else comes of it is dropped: the server
    /// says what it came to regardless, which is what it keeps of it.
    fn complete(
        &mut self,
        body: &Value,
        on_chunk: &mut dyn FnMut(Chunk) -> ControlFlow<()>,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Said> {
        let Self {
            address,
            session,
            on_status,
            ..
        } = self;
        let response = address
            .agent
            .post(address.url("/v1/chat/completions"))
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .map_err(|e| format!("the dwim server at {} does not answer: {e}", address.at))?;
        if !response.status().is_success() {
            return Err(refusal(&response.into_body().read_to_string()?).into());
        }
        let mut came = None;
        let mut on_said = |said: Said| match said {
            Said::Status(Status::Busy) => on_status(Status::Busy),
            Said::Status(Status::Prompting { read, total }) => on_progress(read, total),
            Said::Status(_) | Said::Opened(_) => {}
            said => came = Some(said),
        };
        let mut events = Events {
            inner: BufReader::new(response.into_body().into_reader()),
            line: Vec::new(),
            at: 0,
            on_said: &mut on_said,
        };
        let outcome = stream::read(&mut events, NAME, Thinking::Apart, on_chunk).map_err(|e| {
            let said = e.message.strip_prefix(NAME).unwrap_or(&e.message);
            said.trim_start_matches(": ").to_string()
        })?;
        if outcome.interrupted {
            address.ask::<Value>("/dwim/interrupt", &Interrupt { session: *session })?;
        }
        io::copy(&mut events, &mut io::sink())?;
        came.ok_or_else(|| "the dwim server hung up".into())
    }
}

impl Provider for Client {
    fn kind(&self) -> Kind {
        Kind::Local
    }

    fn target(&self) -> String {
        self.device.clone()
    }

    fn close(&mut self) {
        Client::close(self);
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn sampling(&self) -> Sampling {
        self.sampling
    }

    fn measure(&mut self, turn: &Turn) -> Result<usize> {
        let count: Count = self
            .address
            .ask("/dwim/measure", &Measure::Turn(turn.clone()))?;
        Ok(count.tokens)
    }

    fn answer_tokens(&mut self, message: &str, limit: usize) -> Result<usize> {
        let measure = Measure::Answer {
            message: message.to_string(),
            limit,
        };
        let count: Count = self.address.ask("/dwim/measure", &measure)?;
        Ok(count.tokens)
    }

    fn read(&mut self, chat: &Chat, on_progress: &mut dyn FnMut(usize, usize)) -> Result<State> {
        let body = json!({
            "messages": messages(&chat.system, &chat.turns),
            "stream": true,
            // No reply: the conversation is read, and that is all.
            "max_tokens": 0,
            "dwim": self.asked(&Generation::default()),
        });
        match self.complete(&body, &mut |_| ControlFlow::Continue(()), on_progress)? {
            Said::Read(state) => Ok(state),
            other => Err(unexpected(&other)),
        }
    }

    fn reply(
        &mut self,
        chat: &Chat,
        generation: &Generation,
        on_chunk: &mut dyn FnMut(Chunk) -> ControlFlow<()>,
    ) -> Result<Completion> {
        let body = json!({
            "messages": messages(&chat.system, &chat.turns),
            "stream": true,
            "dwim": self.asked(generation),
        });
        match self.complete(&body, on_chunk, &mut |_, _| {})? {
            Said::Reply { reply, text, state } => Ok(Completion {
                reply,
                text,
                // The server's model has read the thought already, and
                // reads the reply without it from then on.
                thought: String::new(),
                state,
            }),
            other => Err(unexpected(&other)),
        }
    }

    fn answer(
        &mut self,
        chat: &Chat,
        heads: &[(&str, usize)],
        limit: usize,
        generation: &Generation,
        on_text: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<(Answer, State)> {
        let heads = heads
            .iter()
            .map(|(head, share)| (head.to_string(), *share))
            .collect();
        let body = json!({
            "messages": messages(&chat.system, &chat.turns),
            "stream": true,
            "max_tokens": limit,
            "dwim": Asked { heads: Some(heads), ..self.asked(generation) },
        });
        let mut on_chunk = |chunk: Chunk| match chunk {
            Chunk::Text(text) => on_text(text),
            _ => ControlFlow::Continue(()),
        };
        match self.complete(&body, &mut on_chunk, &mut |_, _| {})? {
            Said::Answered { answer, state } => Ok((answer, state)),
            other => Err(unexpected(&other)),
        }
    }
}

fn unexpected(said: &Said) -> Box<dyn std::error::Error> {
    format!("unexpected answer from the dwim server: {said:?}").into()
}

/// The events of a reply's stream, without the ones that are a session's
/// alone: those are taken out as they come and given to `on_said`, and the
/// rest is read as any chat completions stream is.
struct Events<'a, R> {
    inner: R,
    /// The line being read out, and how far into it the reading is.
    line: Vec<u8>,
    at: usize,
    on_said: &'a mut dyn FnMut(Said),
}

impl<R: BufRead> Events<'_, R> {
    /// What the server says to a session in `line`, if the line is such an
    /// event.
    fn said(line: &[u8]) -> Option<Said> {
        let data = line.strip_prefix(b"data:")?;
        let event: Value = serde_json::from_slice(data).ok()?;
        serde_json::from_value(event.get("dwim")?.clone()).ok()
    }
}

impl<R: BufRead> BufRead for Events<'_, R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        while self.at >= self.line.len() {
            self.line.clear();
            self.at = 0;
            if self.inner.read_until(b'\n', &mut self.line)? == 0 {
                break;
            }
            if let Some(said) = Self::said(&self.line) {
                (self.on_said)(said);
                self.line.clear();
            }
        }
        Ok(&self.line[self.at..])
    }

    fn consume(&mut self, amount: usize) {
        self.at = (self.at + amount).min(self.line.len());
    }
}

impl<R: BufRead> Read for Events<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let ready = self.fill_buf()?;
        let amount = ready.len().min(buffer.len());
        buffer[..amount].copy_from_slice(&ready[..amount]);
        self.consume(amount);
        Ok(amount)
    }
}
