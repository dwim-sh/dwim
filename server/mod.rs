//! The server that has the model, and the sessions on it.
//!
//! The model takes most of the memory a machine has, so one process loads
//! it, and every `dwim` session is a client of that process over a Unix
//! socket: `dwim` starts the server itself when none is running, and the
//! server exits once it has gone a while without a session. The harness,
//! the tools, and the terminal stay in the client; the server has the
//! model, the sampling, and each session's conversation with it, as a
//! [`Local`], and speaks the [`protocol`].
//!
//! A request carries the whole conversation, and the server answers it
//! from what it is asked alone, as a chat API does. What a session has
//! read of a conversation stays in its sequence, so a request that goes on
//! from it costs only what it adds: the server reads the turns that are
//! new, and reads the conversation over, from the state saved after its
//! system prompt, only when it is not the one the session has read.
//!
//! The model's weights are shared, and each session has a sequence of its
//! own on the device: its key/value caches, its linear layers' recurrent
//! states, and what the drafter carries over. The server allocates as many
//! sequences as it has room for sessions when it starts, and a session
//! takes one when it opens and gives it back when it closes; a session
//! that finds none free is refused. Changing from one session's sequence to
//! another's copies nothing.
//!
//! Requests are served one at a time, in the order they arrive, each whole,
//! so sessions take turns with the model at reply granularity. The ones
//! that need no model, such as measuring a turn, are answered at once, by
//! the thread that reads the connection.

pub mod protocol;

use std::{
    cell::RefCell,
    collections::HashMap,
    env,
    error::Error,
    fs,
    io::{self, BufRead, BufReader, Lines, Write},
    ops::ControlFlow,
    path::{Path, PathBuf},
    process,
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, UNIX_EPOCH},
};

use crate::{
    inference::{LanguageModel, Local, Sampler},
    model::{Chat, Chunk, Format, Generation, Session, Size, State, Turn},
    server::protocol::{Opened, Piece, Request, Response, Status, Welcome},
    sys::{
        self,
        net::{Listener, Stream},
    },
};

/// How long the server goes without a session before it exits, by
/// default: long enough that a session started soon after the last ended
/// finds the model loaded.
pub const IDLE: Duration = Duration::from_secs(10 * 60);

/// Where the server listens: in the user's runtime directory, or the
/// temporary directory where there is none, named for the user.
pub fn socket_path() -> PathBuf {
    let dir = sys::dirs::runtime().unwrap_or_else(env::temp_dir);
    dir.join(format!("dwim-{}.sock", sys::user::id()))
}

/// Which build of dwim this program is: what [`build_of`] says of its
/// executable.
pub fn build() -> String {
    match env::current_exe() {
        Ok(program) => build_of(&program),
        Err(_) => env!("CARGO_PKG_VERSION").to_string(),
    }
}

/// Which build of dwim `program` is, as far as one built with this
/// library can tell: the library's version, and the size and the
/// modification time of the executable, so that a client and a server of
/// the same version but different builds tell each other apart.
pub fn build_of(program: &Path) -> String {
    let version = env!("CARGO_PKG_VERSION");
    match fs::metadata(program) {
        Ok(metadata) => {
            let modified = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |elapsed| elapsed.as_secs());
            format!("{version}-{}-{modified}", metadata.len())
        }
        Err(_) => version.to_string(),
    }
}

/// What the server says of itself before the model is loaded: the model,
/// the device it runs on, as the command line names them, the context it
/// was asked for, if it was, and how many sessions it has room for.
pub struct Hello {
    pub model: String,
    pub device: String,
    pub context: Option<usize>,
    pub room: usize,
}

/// A connection, as the threads share it: where its responses are written,
/// and whether the reply being generated for it is to end early.
#[derive(Clone)]
struct Peer {
    writer: Arc<Mutex<Stream>>,
    interrupted: Arc<AtomicBool>,
}

impl Peer {
    /// Writes a response, a line of JSON.
    fn write(&self, response: &Response) -> io::Result<()> {
        let mut line = serde_json::to_vec(response)?;
        line.push(b'\n');
        self.writer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_all(&line)
    }
}

/// A connection, as the thread that reads it has it: its number, the
/// requests yet to be read from it, and where they are answered.
struct Reader {
    id: usize,
    lines: Lines<BufReader<Stream>>,
    peer: Peer,
    inner: Arc<Inner>,
    inbox: Sender<(usize, Message)>,
}

/// What a connection's reader sends the model's thread.
enum Message {
    /// The client asked for a session. The connection comes with it: the
    /// model's thread answers, and has it read on from there.
    Open {
        connection: Reader,
        temperature: Option<f32>,
        speculate: usize,
    },
    /// A request of the connection's session.
    Request(Request),
    /// The connection is gone.
    Closed,
}

/// What every thread of the server shares.
struct Inner {
    /// The socket the server listens on, if it has one.
    path: Option<PathBuf>,
    hello: Hello,
    build: String,
    peers: Mutex<HashMap<usize, Peer>>,
    /// How many connections there have been, which numbers the next.
    connections: AtomicUsize,
    /// How many sessions are open.
    sessions: AtomicUsize,
    /// Whose request the model is on, if any.
    serving: Mutex<Option<usize>>,
    /// Whether the server was asked to go.
    retiring: AtomicBool,
}

/// A session as the server has it: the conversation on the model, and what
/// of a conversation the model has read into it, if anything, which the
/// next request is read on from.
struct Served {
    session: Local<Shared>,
    read: Option<Chat>,
}

/// The server: taking connections, with the model loading or loaded.
pub struct Server {
    inner: Arc<Inner>,
    inbox: Receiver<(usize, Message)>,
    idle: Duration,
    /// Whether the server says what it does on standard error, which is
    /// its log when it is a process of its own.
    log: bool,
    /// Whether the state after a system prompt is saved, and taken up
    /// from by the next conversation that opens with the prompt.
    states: bool,
}

impl Server {
    /// Listens on the socket at `path`, saying `hello` to whoever connects,
    /// and takes connections from then on: the model is loaded after, with
    /// [`Server::status`] telling the connections how it goes, and
    /// [`Server::run`] serving them once it is. Fails if another server
    /// has the socket; a socket left by a server that is gone is replaced.
    pub fn bind(path: &Path, hello: Hello) -> io::Result<Self> {
        let listener = match Listener::bind(path) {
            Ok(listener) => listener,
            Err(e) if e.kind() == io::ErrorKind::AddrInUse => {
                if Stream::connect(path).is_ok() {
                    return Err(io::Error::new(
                        io::ErrorKind::AddrInUse,
                        format!("another dwim server is listening on {}", path.display()),
                    ));
                }
                fs::remove_file(path)?;
                Listener::bind(path)?
            }
            Err(e) => return Err(e),
        };
        let (server, connector) = Self::with(Some(path.to_path_buf()), hello, IDLE, true);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let _ = connector.attach(stream);
            }
        });
        Ok(server)
    }

    /// A server with no socket, for the program it is in alone, and what
    /// makes connections to it. It says nothing on standard error, which
    /// is the program's, and goes on, however long it has no session,
    /// until every connector and connection is gone, unless an idle time
    /// is set.
    pub fn unbound(hello: Hello) -> (Self, Connector) {
        Self::with(None, hello, Duration::MAX, false)
    }

    /// A server listening at `path`, if it listens, that exits after
    /// `idle` without a session and reports on standard error if `log` is
    /// set, and what gives it its connections.
    fn with(path: Option<PathBuf>, hello: Hello, idle: Duration, log: bool) -> (Self, Connector) {
        let inner = Arc::new(Inner {
            path,
            hello,
            build: build(),
            peers: Mutex::new(HashMap::new()),
            connections: AtomicUsize::new(0),
            sessions: AtomicUsize::new(0),
            serving: Mutex::new(None),
            retiring: AtomicBool::new(false),
        });
        let (outbox, inbox) = mpsc::channel();
        let connector = Connector {
            inner: inner.clone(),
            inbox: outbox,
        };
        let server = Self {
            inner,
            inbox,
            idle,
            log,
            states: true,
        };
        (server, connector)
    }

    /// Sets how long the server goes without a session before it exits,
    /// [`IDLE`] unless set.
    pub fn set_idle(&mut self, idle: Duration) {
        self.idle = idle;
    }

    /// Has the server read every system prompt, keeping no state of one
    /// from one conversation to the next.
    #[cfg(test)]
    pub fn keep_no_states(&mut self) {
        self.states = false;
    }

    /// Tells every connection how loading the model is going.
    pub fn status(&self, status: &Status) {
        self.broadcast(&Response::Status(status.clone()));
    }

    /// Tells every connection that the model could not be loaded: the
    /// server is about to exit.
    pub fn fail(&self, message: &str) {
        self.broadcast(&Response::Error {
            message: message.to_string(),
        });
    }

    fn broadcast(&self, response: &Response) {
        let peers: Vec<Peer> = self.inner.peers().values().cloned().collect();
        for peer in peers {
            let _ = peer.write(response);
        }
    }

    /// Serves the connections with `model`, loaded on `device` at `size`,
    /// giving it a sequence for each of the sessions the size has room
    /// for, in `format`, each session sampling with what `sampler` makes of the
    /// temperature it asks for, until the server has gone the idle time
    /// without a session, or was asked to go and its sessions have ended.
    pub fn run(
        self,
        mut model: Box<dyn LanguageModel>,
        format: Arc<dyn Format>,
        device: String,
        size: Size,
        sampler: impl Fn(Option<f32>) -> Sampler,
    ) -> Result<(), Box<dyn Error>> {
        let inner = &self.inner;
        let log = self.log;
        let say = |text: String| {
            if log {
                eprintln!("{text}");
            }
        };
        let mut free = vec![0];
        for _ in 1..size.sessions {
            free.push(model.add_sequence()?);
        }
        free.reverse();
        let pool = Rc::new(RefCell::new(Pool { model, free }));
        let mut sessions: HashMap<usize, Served> = HashMap::new();
        loop {
            if inner.retiring.load(Ordering::Relaxed) && sessions.is_empty() {
                say("retired: exiting".to_string());
                break;
            }
            let (id, message) = match self.inbox.recv_timeout(self.idle) {
                Ok(message) => message,
                Err(RecvTimeoutError::Timeout) if sessions.is_empty() => {
                    say(format!("idle for {} s: exiting", self.idle.as_secs()));
                    break;
                }
                Err(RecvTimeoutError::Timeout) => continue,
                // No one is left who could connect, and no connection.
                Err(RecvTimeoutError::Disconnected) => break,
            };
            let request = match message {
                Message::Request(request) => request,
                Message::Open {
                    connection,
                    temperature,
                    speculate,
                } => {
                    *inner.serving.lock().unwrap_or_else(|e| e.into_inner()) = Some(id);
                    let session = Shared::take(&pool).and_then(|shared| {
                        Local::new(shared, format.clone(), sampler(temperature))
                    });
                    *inner.serving.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    let mut session = match session {
                        Ok(session) => session,
                        Err(e) => {
                            // The connection is as it was: without a
                            // session, and free to ask for one again.
                            let _ = connection.peer.write(&Response::Error {
                                message: e.to_string(),
                            });
                            connection.read();
                            continue;
                        }
                    };
                    session.set_drafts(speculate);
                    let opened = Response::Opened(Opened {
                        device: device.clone(),
                        size,
                        capacity: session.capacity(),
                        sampling: session.sampling(),
                    });
                    // Nothing read the connection while it waited, so a
                    // client that left meanwhile is found out here, and
                    // its sequence goes back for the next to take.
                    if connection.peer.write(&opened).is_err() {
                        connection.close();
                        continue;
                    }
                    say(format!(
                        "session {id} opened on sequence {}",
                        shared_id(&session)
                    ));
                    sessions.insert(
                        id,
                        Served {
                            session,
                            read: None,
                        },
                    );
                    inner.sessions.store(sessions.len(), Ordering::Relaxed);
                    connection.read_session(format.clone());
                    continue;
                }
                Message::Closed => {
                    if sessions.remove(&id).is_some() {
                        say(format!("session {id} closed"));
                    }
                    inner.sessions.store(sessions.len(), Ordering::Relaxed);
                    continue;
                }
            };
            let Some(peer) = inner.peers().get(&id).cloned() else {
                continue;
            };
            *inner.serving.lock().unwrap_or_else(|e| e.into_inner()) = Some(id);
            let response = match sessions.get_mut(&id) {
                Some(served) => {
                    let states = self.states.then_some(inner.hello.model.as_str());
                    let response = serve(served, request, &peer, states);
                    // A reply that failed part way may leave a batch
                    // being verified: it is committed before another
                    // session has the model. What the model has read
                    // is then not known to be a conversation's, so the
                    // next request is read from its start.
                    served.session.settle();
                    if response.is_err() {
                        served.read = None;
                    }
                    response
                }
                None => Err("no session is open on this connection".into()),
            };
            *inner.serving.lock().unwrap_or_else(|e| e.into_inner()) = None;
            let response = response.unwrap_or_else(|e: Box<dyn Error>| Response::Error {
                message: e.to_string(),
            });
            // A client that is gone is found out by its reader, which
            // says so.
            let _ = peer.write(&response);
        }
        Ok(())
    }
}

impl Drop for Server {
    /// Gives up the socket, if there is one, unless it was given up
    /// already.
    fn drop(&mut self) {
        if let Some(path) = &self.inner.path
            && !self.inner.retiring.load(Ordering::Relaxed)
        {
            let _ = fs::remove_file(path);
        }
    }
}

/// What gives a server its connections: the thread that listens on its
/// socket, or, for a server without one, the program it is in.
#[derive(Clone)]
pub struct Connector {
    inner: Arc<Inner>,
    inbox: Sender<(usize, Message)>,
}

impl Connector {
    /// Connects to the server from the program it is in: returns this end
    /// of a connection the server reads the other end of, as it reads one
    /// made to its socket.
    pub fn connect(&self) -> io::Result<Stream> {
        let (ours, theirs) = Stream::pair()?;
        self.attach(theirs)?;
        Ok(ours)
    }

    /// How many connections the server has.
    pub fn connections(&self) -> usize {
        self.inner.peers().len()
    }

    /// Has the server take `stream` as a connection, and read it on a
    /// thread of its own.
    fn attach(&self, stream: Stream) -> io::Result<()> {
        let reading = stream.try_clone()?;
        let id = self.inner.connections.fetch_add(1, Ordering::Relaxed);
        let peer = Peer {
            writer: Arc::new(Mutex::new(stream)),
            interrupted: Arc::new(AtomicBool::new(false)),
        };
        self.inner.peers().insert(id, peer.clone());
        let connection = Reader {
            id,
            lines: BufReader::new(reading).lines(),
            peer,
            inner: self.inner.clone(),
            inbox: self.inbox.clone(),
        };
        connection.read();
        Ok(())
    }
}

impl Reader {
    /// Reads the connection, which has no session, on a thread of its own:
    /// says who the server is, and has it go, when asked to. When the
    /// client asks for a session the reading ends, and the connection goes
    /// to the model's thread, which opens the session.
    fn read(mut self) {
        thread::spawn(move || {
            while let Some(request) = self.next() {
                let response = match request {
                    Request::Hello { .. } => self.inner.welcome(),
                    Request::Retire => self.inner.retire(),
                    Request::Open {
                        temperature,
                        speculate,
                    } => {
                        self.wait();
                        let (id, inbox) = (self.id, self.inbox.clone());
                        // A server that is exiting opens no session, and
                        // the connection ends with it.
                        let _ = inbox.send((
                            id,
                            Message::Open {
                                connection: self,
                                temperature,
                                speculate,
                            },
                        ));
                        return;
                    }
                    Request::Interrupt => continue,
                    Request::Read { .. }
                    | Request::Measure { .. }
                    | Request::AnswerTokens { .. }
                    | Request::Reply { .. }
                    | Request::Answer { .. } => Response::Error {
                        message: "no session is open on this connection".to_string(),
                    },
                };
                if self.peer.write(&response).is_err() {
                    break;
                }
            }
            self.close();
        });
    }

    /// Reads the connection, which has a session, on a thread of its own,
    /// until it closes: answers the requests that need no model, measuring
    /// in `format`, and passes the rest to the model's thread.
    fn read_session(mut self, format: Arc<dyn Format>) {
        thread::spawn(move || {
            while let Some(request) = self.next() {
                let response = match request {
                    Request::Hello { .. } => self.inner.welcome(),
                    Request::Retire => self.inner.retire(),
                    Request::Open { .. } => Response::Error {
                        message: "a session is already open on this connection".to_string(),
                    },
                    Request::Measure { turn } => count(format.measure(&turn)),
                    Request::AnswerTokens { message, limit } => {
                        count(format.answer_tokens(&message, limit))
                    }
                    Request::Interrupt => {
                        self.peer.interrupted.store(true, Ordering::Relaxed);
                        continue;
                    }
                    request @ (Request::Read { .. }
                    | Request::Reply { .. }
                    | Request::Answer { .. }) => {
                        if !matches!(request, Request::Read { .. }) {
                            self.peer.interrupted.store(false, Ordering::Relaxed);
                        }
                        self.wait();
                        if self
                            .inbox
                            .send((self.id, Message::Request(request)))
                            .is_err()
                        {
                            break;
                        }
                        continue;
                    }
                };
                if self.peer.write(&response).is_err() {
                    break;
                }
            }
            self.close();
        });
    }

    /// The next request the client makes, or nothing once it is gone. A
    /// line that is not a request is answered with an error.
    fn next(&mut self) -> Option<Request> {
        loop {
            let line = self.lines.next()?.ok()?;
            match serde_json::from_str(&line) {
                Ok(request) => return Some(request),
                Err(e) => {
                    let _ = self.peer.write(&Response::Error {
                        message: format!("malformed request: {e}"),
                    });
                }
            }
        }
    }

    /// Tells the client that what it asked waits for another session's
    /// request, if the model is on one.
    fn wait(&self) {
        if self.inner.busy_for(self.id) {
            let _ = self.peer.write(&Response::Status(Status::Busy));
        }
    }

    /// Forgets the connection, which is gone, and tells the model's
    /// thread, which ends its session if it has one.
    fn close(self) {
        self.inner.peers().remove(&self.id);
        let _ = self.inbox.send((self.id, Message::Closed));
    }
}

impl Inner {
    /// Who the server is.
    fn welcome(&self) -> Response {
        Response::Welcome(Welcome {
            build: self.build.clone(),
            pid: process::id(),
            model: self.hello.model.clone(),
            device: self.hello.device.clone(),
            context: self.hello.context,
            room: self.hello.room,
            sessions: self.sessions.load(Ordering::Relaxed),
        })
    }

    /// Has the server go: gives up its socket, and says how many sessions
    /// it exits after.
    fn retire(&self) -> Response {
        // Only the retire that sets `retiring` unlinks the socket: by a
        // later one, a new server may have bound the path.
        if !self.retiring.swap(true, Ordering::Relaxed)
            && let Some(path) = &self.path
        {
            let _ = fs::remove_file(path);
        }
        Response::Retired {
            sessions: self.sessions.load(Ordering::Relaxed),
        }
    }

    fn peers(&self) -> std::sync::MutexGuard<'_, HashMap<usize, Peer>> {
        self.peers.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the model is on another connection's request.
    fn busy_for(&self, id: usize) -> bool {
        self.serving
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some_and(|serving| serving != id)
    }
}

fn count(result: crate::inference::Result<usize>) -> Response {
    match result {
        Ok(count) => Response::Count(count),
        Err(e) => Response::Error {
            message: e.to_string(),
        },
    }
}

/// Where `session` is, for a response.
fn state<M: LanguageModel>(session: &Local<M>) -> State {
    State {
        tokens: session.tokens(),
        stats: session.stats(),
    }
}

/// Serves a session's request on the model, streaming what there is to
/// `peer` along the way. The state after a system prompt is saved and
/// taken up from under the model's name, which `states` is, if it is to
/// be.
fn serve(
    served: &mut Served,
    request: Request,
    peer: &Peer,
    states: Option<&str>,
) -> Result<Response, Box<dyn Error>> {
    let progress = |read: usize, total: usize| {
        let _ = peer.write(&Response::Status(Status::Prompting { read, total }));
    };
    // A chunk goes to the client; the reply ends early when the client
    // asked it to, or is gone.
    let stream = |piece: Piece| -> ControlFlow<()> {
        if peer.write(&Response::Chunk(piece)).is_err() || peer.interrupted.load(Ordering::Relaxed)
        {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    Ok(match request {
        Request::Read { chat } => {
            served.catch_up(&chat.system, &chat.turns, states, progress)?;
            Response::Read(state(&served.session))
        }
        Request::Reply { chat, generation } => {
            let (last, before) = asked(&chat)?;
            served.catch_up(&chat.system, before, states, progress)?;
            generation.apply(&mut served.session);
            // The reply's text as it is streamed, which is the turn the
            // reply adds, and what the client is told it is.
            let mut text = String::new();
            let on_chunk = |chunk: Chunk| {
                if let Chunk::Text(piece) = chunk {
                    text.push_str(piece);
                }
                stream(Piece::of(chunk))
            };
            let reply = match last {
                Turn::User(message) => served.session.send(message, on_chunk)?,
                Turn::Results(outputs) => served.session.respond(outputs, on_chunk)?,
                Turn::Reply { .. } => unreachable!("asked ends with what is replied to"),
            };
            served.add(last.clone());
            served.add(Turn::Reply {
                text: text.clone(),
                calls: reply.calls.clone(),
                thought: String::new(),
            });
            Response::Reply {
                reply,
                text,
                state: state(&served.session),
            }
        }
        Request::Answer {
            chat,
            heads,
            limit,
            generation,
        } => {
            let (last, before) = asked(&chat)?;
            let Turn::User(message) = last else {
                return Err("a plain answer is to a message from the user".into());
            };
            served.catch_up(&chat.system, before, states, progress)?;
            generation.apply(&mut served.session);
            let heads: Vec<(&str, usize)> = heads
                .iter()
                .map(|(head, share)| (head.as_str(), *share))
                .collect();
            let answer = served.session.answer(message, &heads, limit, |text| {
                stream(Piece::Text(text.to_string()))
            })?;
            served.add(last.clone());
            served.add(Turn::Reply {
                text: answer.text.clone(),
                calls: Vec::new(),
                thought: String::new(),
            });
            Response::Answered {
                answer,
                state: state(&served.session),
            }
        }
        Request::Hello { .. }
        | Request::Retire
        | Request::Open { .. }
        | Request::Measure { .. }
        | Request::AnswerTokens { .. }
        | Request::Interrupt => return Err("the request is not a session's".into()),
    })
}

/// What `chat` asks a reply to, a message from the user or the results of
/// tool calls, and the turns before it.
fn asked(chat: &Chat) -> Result<(&Turn, &[Turn]), Box<dyn Error>> {
    match chat.turns.split_last() {
        Some((last, before)) if !matches!(last, Turn::Reply { .. }) => Ok((last, before)),
        _ => Err("the conversation does not end with something to reply to".into()),
    }
}

impl Served {
    /// Has the model read the conversation that opens with `system` and
    /// goes on with `turns`: the turns it has yet to read, if the
    /// conversation goes on from the one it has read, and otherwise all of
    /// it, from the start, telling `on_progress` how the reading of the
    /// system prompt goes.
    fn catch_up(
        &mut self,
        system: &str,
        turns: &[Turn],
        states: Option<&str>,
        on_progress: impl FnMut(usize, usize),
    ) -> Result<(), Box<dyn Error>> {
        let goes_on = self
            .read
            .as_ref()
            .is_some_and(|read| read.system == system && turns.starts_with(&read.turns));
        if !goes_on {
            self.read = None;
            self.session.clear()?;
            match states {
                Some(model) => {
                    self.session.start(model, system, on_progress)?;
                }
                None => self.session.system(system, on_progress)?,
            }
            self.read = Some(Chat {
                system: system.to_string(),
                turns: Vec::new(),
            });
        }
        let read = self.read.as_mut().expect("the conversation is open");
        let new = &turns[read.turns.len()..];
        if !new.is_empty() {
            // A reading that fails part way leaves the model with turns
            // that are not known here.
            let read = self.read.take().expect("the conversation is open");
            self.session.replay(new)?;
            let mut read = read;
            read.turns.extend_from_slice(new);
            self.read = Some(read);
        }
        Ok(())
    }

    /// Adds a turn the model has read, or said, to what it has read.
    fn add(&mut self, turn: Turn) {
        if let Some(read) = &mut self.read {
            read.turns.push(turn);
        }
    }
}

impl Generation {
    /// Sets `session` as the client has it for the reply to come.
    fn apply<M: LanguageModel>(&self, session: &mut Local<M>) {
        session.reserve(self.reserve);
        if let Some(closing) = &self.closing {
            session.limit_thoughts(self.thought_limit, closing);
        }
    }
}

/// The model, shared by the sessions, and the numbers of its sequences
/// that no session has.
struct Pool {
    model: Box<dyn LanguageModel>,
    free: Vec<usize>,
}

/// A session's handle on the shared model: a language model that is the
/// model running the session's own sequence, which it selects as it is
/// used, and gives back when it is dropped.
struct Shared {
    id: usize,
    pool: Rc<RefCell<Pool>>,
}

impl Shared {
    /// Takes a sequence no session has, as before any token, or fails if
    /// every one is taken.
    fn take(pool: &Rc<RefCell<Pool>>) -> Result<Self, Box<dyn Error>> {
        let mut p = pool.borrow_mut();
        let Some(id) = p.free.pop() else {
            return Err(
                "the dwim server has no room for another session: quit one, or start the server with more --sessions"
                    .into(),
            );
        };
        p.model.select_sequence(id)?;
        p.model.reset();
        drop(p);
        Ok(Self {
            id,
            pool: pool.clone(),
        })
    }

    /// The model, running this session's sequence.
    fn model(&self) -> std::cell::RefMut<'_, Box<dyn LanguageModel>> {
        let mut pool = self.pool.borrow_mut();
        pool.model
            .select_sequence(self.id)
            .expect("no batch is verified across requests");
        std::cell::RefMut::map(pool, |pool| &mut pool.model)
    }
}

/// The number of the sequence a session runs on.
fn shared_id(session: &Local<Shared>) -> usize {
    session.model().id
}

impl Drop for Shared {
    fn drop(&mut self) {
        self.pool.borrow_mut().free.push(self.id);
    }
}

impl LanguageModel for Shared {
    fn save(&self, len: usize) -> Option<Vec<u8>> {
        self.model().save(len)
    }

    fn restore(&mut self, state: &[u8]) -> crate::inference::Result<usize> {
        self.model().restore(state)
    }

    fn forward(&mut self, tokens: &[u32], pos: usize) -> Vec<f32> {
        self.model().forward(tokens, pos)
    }

    fn draft(&mut self, token: u32, pos: usize, k: usize) -> Vec<u32> {
        self.model().draft(token, pos, k)
    }

    fn verify(&mut self, tokens: &[u32], pos: usize) -> Vec<f32> {
        self.model().verify(tokens, pos)
    }

    fn rewind(&mut self, keep: usize) {
        self.model().rewind(keep)
    }

    fn mark(&mut self) -> bool {
        self.model().mark()
    }

    fn rewind_to_mark(&mut self) -> crate::inference::Result<()> {
        self.model().rewind_to_mark()
    }

    fn reset(&mut self) {
        self.model().reset()
    }

    fn max_len(&self) -> usize {
        self.pool.borrow().model.max_len()
    }

    fn batch(&self) -> usize {
        self.pool.borrow().model.batch()
    }

    /// A session runs the one sequence it took.
    fn add_sequence(&mut self) -> crate::inference::Result<usize> {
        Err("a session runs one sequence".into())
    }

    fn select_sequence(&mut self, id: usize) -> crate::inference::Result<()> {
        if id == 0 {
            Ok(())
        } else {
            Err("a session runs one sequence".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use crate::{
        inference::testing::Scripted,
        model::{Session, Tokenizer, Turn, qwen::ChatMl},
        providers::{Conversation, Provider, dwim::Connection},
    };

    use super::*;

    /// A server on a socket of its own, serving a scripted model that says
    /// `scripts` in turn, on a thread that ends when the server exits. If
    /// `hold` is given, the model holds once it has said that many tokens,
    /// until the server has been asked to interrupt a reply.
    fn server(scripts: &[&str], hold: Option<usize>) -> (PathBuf, thread::JoinHandle<()>) {
        static SERVERS: AtomicUsize = AtomicUsize::new(0);
        let n = SERVERS.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("dwim-test-{}-{n}.sock", process::id()));
        let scripts: Vec<String> = scripts.iter().map(|s| s.to_string()).collect();
        let hello = Hello {
            model: "tiny".to_string(),
            device: "cpu".to_string(),
            context: None,
            room: 2,
        };
        let mut server = Server::bind(&path, hello).unwrap();
        server.keep_no_states();
        let inner = server.inner.clone();
        let handle = thread::spawn(move || {
            let tokenizer = Tokenizer::tiny();
            let scripts: Vec<&str> = scripts.iter().map(String::as_str).collect();
            let mut model =
                Scripted::new(&tokenizer, &scripts, 1 << 12).answers(&tokenizer, "noted");
            if let Some(after) = hold {
                // It goes on after a while regardless, for the reply to
                // run to its end and the test to fail on it, rather than
                // hang, if the interrupt never comes.
                model = model.holds(after, move || {
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while Instant::now() < deadline
                        && !inner
                            .peers()
                            .values()
                            .any(|peer| peer.interrupted.load(Ordering::Relaxed))
                    {
                        thread::sleep(Duration::from_millis(1));
                    }
                });
            }
            let format = Arc::new(ChatMl::new(tokenizer).unwrap());
            let size = Size {
                sessions: 2,
                context: 1 << 12,
                model: 0,
                conversation: 0,
            };
            server
                .run(
                    Box::new(model),
                    format,
                    "cpu".to_string(),
                    size,
                    |temperature| Sampler::new(temperature.unwrap_or(0.0), 1, 1.0, 0.0, 1),
                )
                .unwrap();
        });
        (path, handle)
    }

    fn open(path: &Path) -> Conversation {
        let connection = Connection::connect(path).unwrap();
        Conversation::new(connection.open(None, 0, |_| {}).unwrap())
    }

    /// The text of a reply to `message`.
    fn ask(session: &mut Conversation, message: &str) -> (String, crate::model::Reply) {
        let mut text = String::new();
        let reply = session
            .send(message, |chunk| {
                if let Chunk::Text(piece) = chunk {
                    text.push_str(piece);
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        (text, reply)
    }

    #[test]
    fn sessions_take_turns_with_their_own_state() {
        let (path, handle) = server(
            &[
                "</think>\n\nOne.",
                "</think>\n\nTwo.",
                "</think>\n\nThree.",
                "</think>\n\nFour.",
            ],
            None,
        );
        let mut a = open(&path);
        let mut b = open(&path);
        a.start("Be brief.", |_, _| {}).unwrap();
        b.start("Be brief.", |_, _| {}).unwrap();
        assert_eq!(a.tokens(), b.tokens());
        let start = a.tokens();

        let (one, _) = ask(&mut a, "first");
        assert_eq!(one.trim(), "One.");
        let after_one = a.tokens();
        assert!(after_one > start);
        let (two, _) = ask(&mut b, "second");
        assert_eq!(two.trim(), "Two.");
        // The sessions' states are their own: b has one exchange, a has
        // one, and a's goes on from where it was.
        assert_eq!(
            b.tokens(),
            a.tokens() - a.measure(&Turn::User("first".into())).unwrap()
                + b.measure(&Turn::User("second".into())).unwrap()
        );
        let (three, _) = ask(&mut a, "third");
        assert_eq!(three.trim(), "Three.");
        assert!(a.tokens() > after_one);
        let (four, reply) = ask(&mut b, "fourth");
        assert_eq!(four.trim(), "Four.");
        assert!(reply.calls.is_empty());

        // Measuring needs no model, and agrees with a session's measure.
        let turn = Turn::Reply {
            text: "Ok.".to_string(),
            calls: vec!["<function=bash>\n</function>".to_string()],
            thought: String::new(),
        };
        let format = Arc::new(ChatMl::new(Tokenizer::tiny()).unwrap());
        assert_eq!(a.measure(&turn).unwrap(), format.measure(&turn).unwrap());
        assert_eq!(
            a.answer_tokens("note", 100).unwrap(),
            format.answer_tokens("note", 100).unwrap()
        );

        // A plain answer, under heads: the model says its piece under the
        // first and has nothing left for the second.
        let answer = a
            .answer("note", &[("A:", 1), ("B:", 1)], 20, |_| {
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(answer.text, "A:notedB:");

        // Starting over, and reading turns back.
        let tokens = a.tokens();
        a.clear().unwrap();
        assert_eq!(a.tokens(), 0);
        a.start("Be brief.", |_, _| {}).unwrap();
        a.replay(&[Turn::User("hi".to_string())]).unwrap();
        assert!(a.tokens() > start && a.tokens() < tokens);

        // A third session finds no room, until one of the two closes, and
        // then it starts afresh on the sequence given back.
        let refused = Connection::connect(&path)
            .unwrap()
            .open(None, 0, |_| {})
            .err()
            .unwrap();
        assert!(refused.to_string().contains("no room"), "{refused}");
        drop(b);
        // The server hears of the close on a thread of its own, so the
        // open may come first, and is tried again.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut c = loop {
            match Connection::connect(&path).unwrap().open(None, 0, |_| {}) {
                Ok(session) => break Conversation::new(session),
                Err(_) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
                Err(e) => panic!("{e}"),
            }
        };
        c.start("Be brief.", |_, _| {}).unwrap();
        assert_eq!(c.tokens(), start);
        let b = c;

        // The server goes once asked to, and its sessions are gone.
        let mut connection = Connection::connect(&path).unwrap();
        let welcome = connection.hello().unwrap();
        assert_eq!(welcome.sessions, 2);
        assert_eq!(welcome.build, build());
        assert_eq!(connection.retire().unwrap(), 2);
        assert!(!path.exists());
        drop(connection);
        drop(a);
        drop(b);
        handle.join().unwrap();
    }

    #[test]
    fn a_conversation_sent_whole_again_is_read_once() {
        let (path, handle) = server(&["</think>\n\nOne.", "</think>\n\nTwo."], None);
        let mut session = open(&path);
        session.start("Be brief.", |_, _| {}).unwrap();
        let start = session.stats().prompt.tokens;
        ask(&mut session, "first");
        let first = session.stats().prompt.tokens - start;
        // The second request carries the first exchange again, and the
        // server reads only what it adds: as much as the first did, the
        // messages and the replies being as long.
        let (two, _) = ask(&mut session, "again");
        assert_eq!(two.trim(), "Two.");
        assert_eq!(session.stats().prompt.tokens - start, 2 * first);

        let mut connection = Connection::connect(&path).unwrap();
        connection.retire().unwrap();
        drop(connection);
        drop(session);
        handle.join().unwrap();
    }

    #[test]
    fn a_reply_is_interrupted_and_the_session_goes_on() {
        let thought: String = (1..).map(|i: u32| i.to_string()).take(200).collect();
        // The model holds partway into the thought until the server has
        // heard the interrupt, so that the interrupt lands inside the reply
        // however the threads are scheduled.
        let (path, handle) = server(
            &[
                &format!(
                    "{thought}</think>\n\nSaid.<tool_call>\n<function=bash>\n<parameter=command>\necho\n</parameter>\n</function>\n</tool_call>"
                ),
                "</think>\n\nNext.",
            ],
            Some(20),
        );
        let mut session = open(&path);
        session.start("Be brief.", |_, _| {}).unwrap();
        let mut thoughts = 0;
        let reply = session
            .send("go", |chunk| {
                if let Chunk::Thought(_) = chunk {
                    thoughts += 1;
                }
                if thoughts >= 3 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        // The reply ended at the first token after the model went on: the
        // rest of the thought, and the call it was about to make, were
        // never said.
        assert!(thoughts < 100, "{thoughts}");
        assert!(reply.calls.is_empty());
        let (next, _) = ask(&mut session, "on");
        assert_eq!(next.trim(), "Next.");

        // A retired server exits once its session closes. Only the first
        // retire unlinks the socket: a second, after another server has bound
        // the path, leaves that one's socket be.
        let mut connection = Connection::connect(&path).unwrap();
        connection.retire().unwrap();
        assert!(!path.exists());
        fs::write(&path, "").unwrap();
        connection.retire().unwrap();
        assert!(path.exists());
        fs::remove_file(&path).unwrap();
        drop(connection);
        drop(session);
        handle.join().unwrap();
    }

    #[test]
    fn a_welcome_from_an_older_build_is_read() {
        let older = r#"{"Welcome":{"build":"0.0.10-1-2","pid":7,"model":"qwen3.8-27b","device":"gpu","context":null,"sessions":1}}"#;
        let Response::Welcome(welcome) = serde_json::from_str(older).unwrap() else {
            panic!("not a welcome");
        };
        assert_eq!((welcome.pid, welcome.room, welcome.sessions), (7, 0, 1));
    }

    #[test]
    fn an_idle_server_exits() {
        let path = env::temp_dir().join(format!("dwim-test-idle-{}.sock", process::id()));
        let hello = Hello {
            model: "tiny".to_string(),
            device: "cpu".to_string(),
            context: Some(7),
            room: 1,
        };
        let mut server = Server::bind(&path, hello).unwrap();
        server.set_idle(Duration::from_millis(200));
        // A client that connects while the model loads is told of it, and
        // of who the server is at once.
        let mut connection = Connection::connect(&path).unwrap();
        let welcome = connection.hello().unwrap();
        assert_eq!(welcome.context, Some(7));
        assert_eq!(welcome.pid, process::id());
        server.status(&Status::Weights { done: 1, total: 2 });
        let started = Instant::now();
        let handle = thread::spawn(move || {
            let tokenizer = Tokenizer::tiny();
            let model = Scripted::new(&tokenizer, &[], 1 << 12);
            server
                .run(
                    Box::new(model),
                    Arc::new(ChatMl::new(tokenizer).unwrap()),
                    "cpu".to_string(),
                    Size {
                        sessions: 1,
                        context: 1 << 12,
                        model: 0,
                        conversation: 0,
                    },
                    |_| Sampler::new(0.0, 1, 1.0, 0.0, 1),
                )
                .unwrap();
        });
        let mut seen = Vec::new();
        let session = connection
            .open(None, 0, |status| seen.push(status))
            .unwrap();
        assert_eq!(seen, [Status::Weights { done: 1, total: 2 }]);
        assert_eq!(session.capacity(), 1 << 12);
        drop(session);
        handle.join().unwrap();
        assert!(started.elapsed() >= Duration::from_millis(200));
        assert!(!path.exists());
    }

    #[test]
    fn a_client_gone_before_its_session_opens_takes_no_room() {
        let path = env::temp_dir().join(format!("dwim-test-gone-{}.sock", process::id()));
        let hello = Hello {
            model: "tiny".to_string(),
            device: "cpu".to_string(),
            context: None,
            room: 1,
        };
        let mut server = Server::bind(&path, hello).unwrap();
        server.set_idle(Duration::from_millis(200));
        // A client asks for a session while the model loads, and is gone
        // before it has loaded.
        let mut gone = Stream::connect(&path).unwrap();
        let mut open = serde_json::to_vec(&Request::Open {
            temperature: None,
            speculate: 0,
        })
        .unwrap();
        open.push(b'\n');
        gone.write_all(&open).unwrap();
        drop(gone);
        // The server takes requests in the order its threads pass them on:
        // the one that is gone is ahead once the server has heard of it.
        thread::sleep(Duration::from_millis(50));
        let handle = thread::spawn(move || {
            let tokenizer = Tokenizer::tiny();
            let model = Scripted::new(&tokenizer, &[], 1 << 12);
            server
                .run(
                    Box::new(model),
                    Arc::new(ChatMl::new(tokenizer).unwrap()),
                    "cpu".to_string(),
                    Size {
                        sessions: 1,
                        context: 1 << 12,
                        model: 0,
                        conversation: 0,
                    },
                    |_| Sampler::new(0.0, 1, 1.0, 0.0, 1),
                )
                .unwrap();
        });
        // The one sequence there is goes to the client that is there.
        let session = Connection::connect(&path)
            .unwrap()
            .open(None, 0, |_| {})
            .unwrap();
        drop(session);
        handle.join().unwrap();
    }

    #[test]
    fn a_server_without_a_socket_serves_its_program_until_no_one_is_left() {
        let hello = Hello {
            model: "tiny".to_string(),
            device: "cpu".to_string(),
            context: None,
            room: 1,
        };
        let (mut server, connector) = Server::unbound(hello);
        server.keep_no_states();
        // A connection made before the model is loaded is told how the
        // loading goes, as one made to a socket is.
        let connection = Connection::over(connector.connect().unwrap()).unwrap();
        server.status(&Status::Weights { done: 1, total: 2 });
        let handle = thread::spawn(move || {
            let tokenizer = Tokenizer::tiny();
            let model = Scripted::new(&tokenizer, &["</think>\n\nHello there."], 1 << 12);
            server
                .run(
                    Box::new(model),
                    Arc::new(ChatMl::new(tokenizer).unwrap()),
                    "cpu".to_string(),
                    Size {
                        sessions: 1,
                        context: 1 << 12,
                        model: 0,
                        conversation: 0,
                    },
                    |_| Sampler::new(0.0, 1, 1.0, 0.0, 1),
                )
                .unwrap();
        });
        let mut seen = Vec::new();
        let mut session = Conversation::new(
            connection
                .open(None, 0, |status| seen.push(status))
                .unwrap(),
        );
        assert_eq!(seen, [Status::Weights { done: 1, total: 2 }]);
        session.start("Be brief.", |_, _| {}).unwrap();
        let (text, _) = ask(&mut session, "Hi.");
        assert_eq!(text.trim(), "Hello there.");
        // The server goes on while there is a way to connect to it, with
        // no session, and while it has one, with no way to connect.
        drop(session);
        let connection = Connection::over(connector.connect().unwrap()).unwrap();
        drop(connector);
        thread::sleep(Duration::from_millis(50));
        assert!(!handle.is_finished());
        drop(connection);
        handle.join().unwrap();
    }
}
