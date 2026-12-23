//! The server that has the model, and the conversations on it.
//!
//! The model takes most of the memory a machine has, so one process loads
//! it, and speaks the OpenAI chat completions API over HTTP to whoever
//! asks: a `dwim` session, which starts the server itself when none is
//! running, or any other program that speaks the API. The harness, the
//! tools, and the terminal stay in the client; the server has the model,
//! the sampling, and each conversation with it, as a [`Local`].
//!
//! A request carries the whole conversation, and the server answers it
//! from what it is asked alone. What the model has read of a conversation
//! stays in its sequence, so a request that goes on from it costs only
//! what it adds: the server reads the turns that are new, and reads the
//! conversation over, from the state saved after its system prompt, only
//! when it is not the one the sequence has read.
//!
//! The model's weights are shared, and each conversation has a sequence of
//! its own on the device: its key/value caches, its linear layers'
//! recurrent states, and what the drafter carries over. The server
//! allocates as many sequences as it has room for when it starts. A `dwim`
//! session takes one when it opens and keeps it until it closes, which is
//! when its client hangs up the connection the session was opened on; a
//! session that finds none free is refused. A request that is of no
//! session is a guest's: it is answered on the sequence that has read the
//! most of its conversation, or on one that is free, or else on the one a
//! guest used the longest ago. Sessions come first: one that opens with no
//! sequence free takes a guest's. Changing from one sequence to another
//! copies nothing.
//!
//! Requests are served one at a time, in the order they arrive, each whole,
//! so conversations take turns with the model at reply granularity. The
//! ones that need no model, such as measuring a turn, are answered at
//! once, by the thread that reads the connection.
//!
//! What a session asks and is told beside the API is in [`protocol`].

pub mod http;
pub mod openai;
pub mod protocol;

use std::{
    cell::RefCell,
    collections::HashMap,
    env,
    error::Error,
    fs,
    io::{self, BufReader, Read},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    ops::ControlFlow,
    process,
    rc::Rc,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, Instant, UNIX_EPOCH},
};

use serde_json::{Map, Value, json};

use crate::{
    inference::{LanguageModel, Local, Sampler},
    model::{Chat, Chunk, Format, Generation, Model, Session, Size, State, Stats, Turn},
    server::{
        http::{Answer, Refused, Request},
        openai::{Named, Usage},
        protocol::{Count, Interrupt, Measure, Open, Opened, Retired, Said, Status, Welcome},
    },
};

/// How long the server goes without a session or a request before it
/// exits, by default: long enough that a session started soon after the
/// last ended finds the model loaded.
pub const IDLE: Duration = Duration::from_secs(10 * 60);

/// The port the server listens on unless told another.
pub const PORT: u16 = 3946;

/// Longest a client has to send its request once it has connected, and to
/// take what is written to it: one that does neither is gone, and the
/// model is not kept waiting on it.
const ASKING: Duration = Duration::from_secs(30);
const WRITING: Duration = Duration::from_secs(30);

/// Where the server is, as `host:port`: where `dwim --serve` listens, and
/// where a session looks for it. On this machine alone, at [`PORT`], unless
/// `DWIM_SERVER` says otherwise.
pub fn address() -> String {
    env::var("DWIM_SERVER")
        .ok()
        .filter(|address| !address.trim().is_empty())
        .unwrap_or_else(|| format!("127.0.0.1:{PORT}"))
}

/// Which build of dwim this is: its version, and the size and the
/// modification time of its executable, so that a client and a server of
/// the same version but different builds tell each other apart.
pub fn build() -> String {
    let version = env!("CARGO_PKG_VERSION");
    match env::current_exe().and_then(fs::metadata) {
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

/// A connection, as the threads share it: where its request is answered,
/// and whether the reply being generated for it is to end early.
#[derive(Clone)]
struct Peer {
    answer: Arc<Mutex<Answer>>,
    interrupted: Arc<AtomicBool>,
}

impl Peer {
    fn new(stream: TcpStream) -> Self {
        Self {
            answer: Arc::new(Mutex::new(Answer::new(stream))),
            interrupted: Arc::new(AtomicBool::new(false)),
        }
    }

    fn answer(&self) -> MutexGuard<'_, Answer> {
        self.answer.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Tells a session what the API has no place for, as an event.
    fn said(&self, said: &Said) -> io::Result<()> {
        self.answer().event(&json!({ "dwim": said }))
    }

    /// Answers that the request failed, and ends the answer.
    fn fail(&self, status: u16, message: &str) {
        let _ = self.answer().error(status, message);
    }
}

/// What a connection's thread sends the model's thread.
enum Message {
    /// A client asked for a session, on the connection numbered `id`,
    /// which is the session's number from then on.
    Open { id: usize, peer: Peer, open: Open },
    /// The connection a session was opened on is gone, and the session
    /// with it.
    Closed(usize),
    /// A request for a reply, as its body.
    Reply { id: usize, peer: Peer, body: Value },
    /// The server was asked to go, and is to look whether it may.
    Wake,
}

/// What the model is once it is loaded, as the connections' threads need
/// it: its chat format, and the tokens a conversation has room for.
struct Loaded {
    format: Arc<dyn Format>,
    capacity: usize,
}

/// What every thread of the server shares.
struct Inner {
    /// Where the server's own threads reach it.
    address: SocketAddr,
    hello: Hello,
    build: String,
    loaded: OnceLock<Loaded>,
    /// The connections the sessions were opened on, by their numbers.
    peers: Mutex<HashMap<usize, Peer>>,
    /// How many sessions are open, and how many requests that were no
    /// session's have been answered.
    sessions: AtomicUsize,
    guests: AtomicUsize,
    /// The connection whose request the model is on, if any.
    serving: Mutex<Option<usize>>,
    /// Whether the server was asked to go.
    retiring: AtomicBool,
}

/// A conversation as the server has it: the model's sequence for it, and
/// what of a conversation the model has read into it, if anything, which
/// the next request is read on from.
struct Served {
    session: Local<Shared>,
    read: Option<Chat>,
}

/// A conversation that is no session's, and when it was last asked.
struct Guest {
    served: Served,
    used: Instant,
}

/// Why a request was not answered: the status that says so, and what was
/// wrong.
struct Failed(u16, String);

impl Failed {
    /// The request is at fault: it is refused whenever it is made.
    fn wrong(e: impl ToString) -> Self {
        Self(400, e.to_string())
    }

    /// The server has no sequence for the request now.
    fn full(e: impl ToString) -> Self {
        Self(503, e.to_string())
    }
}

/// The server: listening, with the model loading or loaded.
pub struct Server {
    inner: Arc<Inner>,
    inbox: Receiver<Message>,
    idle: Duration,
    /// Whether the state after a system prompt is saved, and taken up
    /// from by the next conversation that opens with the prompt.
    states: bool,
}

impl Server {
    /// Listens at `address`, saying `hello` to whoever asks, and takes
    /// connections from then on: the model is loaded after, with
    /// [`Server::status`] telling the sessions that wait how it goes, and
    /// [`Server::run`] serving them once it is. Fails if the address is
    /// taken, as by another server.
    pub fn bind(address: &str, hello: Hello) -> io::Result<Self> {
        let listener = TcpListener::bind(address).map_err(|e| match e.kind() {
            io::ErrorKind::AddrInUse => io::Error::new(
                io::ErrorKind::AddrInUse,
                format!("{address} is taken: another dwim server may be listening there"),
            ),
            _ => io::Error::new(e.kind(), format!("cannot listen at {address}: {e}")),
        })?;
        let mut address = listener.local_addr()?;
        if address.ip().is_unspecified() {
            address.set_ip(Ipv4Addr::LOCALHOST.into());
        }
        let inner = Arc::new(Inner {
            address,
            hello,
            build: build(),
            loaded: OnceLock::new(),
            peers: Mutex::new(HashMap::new()),
            sessions: AtomicUsize::new(0),
            guests: AtomicUsize::new(0),
            serving: Mutex::new(None),
            retiring: AtomicBool::new(false),
        });
        let (inbox_tx, inbox) = mpsc::channel();
        thread::spawn({
            let inner = inner.clone();
            move || accept(&listener, &inner, &inbox_tx)
        });
        Ok(Self {
            inner,
            inbox,
            idle: IDLE,
            states: true,
        })
    }

    /// Where the server listens, as its own machine reaches it.
    pub fn address(&self) -> SocketAddr {
        self.inner.address
    }

    /// Sets how long the server goes without a session or a request before
    /// it exits, [`IDLE`] unless set.
    pub fn set_idle(&mut self, idle: Duration) {
        self.idle = idle;
    }

    /// Has the server read every system prompt, keeping no state of one
    /// from one conversation to the next.
    #[cfg(test)]
    fn keep_no_states(&mut self) {
        self.states = false;
    }

    /// Tells every session that waits how loading the model is going.
    pub fn status(&self, status: &Status) {
        for peer in self.peers() {
            let _ = peer.said(&Said::Status(status.clone()));
        }
    }

    /// Tells every session that waits that the model could not be loaded:
    /// the server is about to exit.
    pub fn fail(&self, message: &str) {
        for peer in self.peers() {
            peer.fail(503, message);
        }
    }

    fn peers(&self) -> Vec<Peer> {
        self.inner.peers().values().cloned().collect()
    }

    /// Serves the connections with `model`, loaded on `device` at `size`,
    /// giving it a sequence for each of the conversations the size has
    /// room for, in `format`, each sampling with what `sampler` makes of
    /// the temperature it asks for, until the server has gone the idle
    /// time without a session or a request, or was asked to go and its
    /// sessions have ended.
    pub fn run(
        self,
        mut model: Box<dyn LanguageModel>,
        format: Arc<dyn Format>,
        device: String,
        size: Size,
        sampler: impl Fn(Option<f32>) -> Sampler,
    ) -> Result<(), Box<dyn Error>> {
        let inner = &self.inner;
        let _ = inner.loaded.set(Loaded {
            format: format.clone(),
            capacity: model.max_len(),
        });
        let mut free = vec![0];
        for _ in 1..size.sessions {
            free.push(model.add_sequence()?);
        }
        free.reverse();
        let pool = Rc::new(RefCell::new(Pool { model, free }));
        let mut sessions: HashMap<usize, Served> = HashMap::new();
        let mut guests: Vec<Guest> = Vec::new();
        let known = inner.hello.model.parse::<Model>().ok();
        let states = self.states.then_some(inner.hello.model.as_str());
        loop {
            if inner.retiring.load(Ordering::Relaxed) && sessions.is_empty() {
                eprintln!("retired: exiting");
                break;
            }
            let message = match self.inbox.recv_timeout(self.idle) {
                Ok(message) => message,
                Err(RecvTimeoutError::Timeout) if sessions.is_empty() => {
                    eprintln!("idle for {} s: exiting", self.idle.as_secs());
                    break;
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            };
            match message {
                Message::Wake => {}
                Message::Closed(id) => {
                    if sessions.remove(&id).is_some() {
                        eprintln!("session {id} closed");
                    }
                    inner.sessions.store(sessions.len(), Ordering::Relaxed);
                }
                Message::Open { id, peer, open } => {
                    // A client that left while it waited takes no
                    // sequence: its connection's thread has said so.
                    if !inner.peers().contains_key(&id) {
                        continue;
                    }
                    inner.set_serving(Some(id));
                    let session = take(&pool, &mut guests).and_then(|shared| {
                        Local::new(shared, format.clone(), sampler(open.temperature))
                            .map_err(Failed::wrong)
                    });
                    inner.set_serving(None);
                    let mut session = match session {
                        Ok(session) => session,
                        Err(Failed(status, message)) => {
                            peer.fail(status, &message);
                            continue;
                        }
                    };
                    session.set_drafts(open.speculate);
                    let opened = Said::Opened(Opened {
                        session: id,
                        device: device.clone(),
                        size,
                        capacity: session.capacity(),
                        sampling: session.sampling(),
                    });
                    // A client that left while it waited is found out
                    // here, or by its connection's thread, which says so
                    // after: its sequence goes back for the next to take.
                    if peer.said(&opened).is_err() {
                        continue;
                    }
                    eprintln!("session {id} opened on sequence {}", shared_id(&session));
                    sessions.insert(
                        id,
                        Served {
                            session,
                            read: None,
                        },
                    );
                    inner.sessions.store(sessions.len(), Ordering::Relaxed);
                }
                Message::Reply { id, peer, body } => {
                    let request = match openai::Request::read(&body, &*format, known) {
                        Ok(request) => request,
                        Err(message) => {
                            peer.fail(400, &message);
                            continue;
                        }
                    };
                    let session = request.dwim.as_ref().and_then(|asked| asked.session);
                    // The reply ends early when its client is gone, or
                    // when its session asked for that.
                    let flags = [
                        Some(peer.interrupted.clone()),
                        session.and_then(|session| {
                            let peers = inner.peers();
                            Some(peers.get(&session)?.interrupted.clone())
                        }),
                    ];
                    let stop = || {
                        flags
                            .iter()
                            .flatten()
                            .any(|flag| flag.load(Ordering::Relaxed))
                    };
                    inner.set_serving(Some(id));
                    let served = match session {
                        Some(session) => sessions.get_mut(&session).ok_or_else(|| {
                            Failed::wrong("the request names a session that is not open")
                        }),
                        None => {
                            inner.guests.fetch_add(1, Ordering::Relaxed);
                            guest(&pool, &mut guests, &request, &format, &sampler)
                        }
                    };
                    let answered = served.and_then(|served| {
                        let named = Named::new(id, &inner.hello.model);
                        let answered =
                            serve(served, &request, &peer, &stop, states, &named, &*format);
                        // A reply that failed part way may leave a batch
                        // being verified: it is committed before another
                        // conversation has the model. What the model has
                        // read is then not known to be a conversation's,
                        // so the next request is read from its start.
                        served.session.settle();
                        if answered.is_err() {
                            served.read = None;
                        }
                        answered
                    });
                    inner.set_serving(None);
                    if let Err(Failed(status, message)) = answered {
                        peer.fail(status, &message);
                    }
                    peer.answer().end();
                }
            }
        }
        // Nothing is listened for from here on.
        inner.retire();
        Ok(())
    }
}

/// Takes connections as they come, and reads each on a thread of its own,
/// until the server is asked to go: it stops listening then, so that
/// another can.
fn accept(listener: &TcpListener, inner: &Arc<Inner>, inbox: &Sender<Message>) {
    for (id, stream) in listener.incoming().enumerate() {
        if inner.retiring.load(Ordering::Relaxed) {
            break;
        }
        let Ok(stream) = stream else {
            continue;
        };
        let (inner, inbox) = (inner.clone(), inbox.clone());
        thread::spawn(move || connection(id, stream, &inner, &inbox));
    }
}

/// What is left to do with a connection once its request is taken up.
enum Held {
    /// Nothing: the request is answered.
    Answered,
    /// A session was asked for on it, and lasts as long as it does.
    Session,
    /// The model's thread answers it, and ends the reply early if the
    /// client hangs up first.
    Reply,
}

/// Reads the request a connection makes and answers it, or passes it to
/// the model's thread, and then waits for the client to hang up.
fn connection(id: usize, stream: TcpStream, inner: &Arc<Inner>, inbox: &Sender<Message>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(WRITING));
    let _ = stream.set_read_timeout(Some(ASKING));
    let (Ok(reading), Ok(mut writing)) = (stream.try_clone(), stream.try_clone()) else {
        return;
    };
    let mut reader = BufReader::new(reading);
    let peer = Peer::new(stream);
    let held = match Request::read(&mut reader, &mut writing) {
        Ok(Some(request)) => route(id, &request, &peer, inner, inbox),
        Ok(None) => return,
        Err(refused) => Err(refused),
    };
    let held = match held {
        Ok(held) => held,
        Err(Refused(status, message)) => {
            peer.fail(status, &message);
            return;
        }
    };
    if matches!(held, Held::Answered) {
        return;
    }
    // A client says nothing more on the connection: what is read of it
    // from here is that it hung up, or that the answer has ended.
    let _ = reader.get_ref().set_read_timeout(None);
    let mut rest = [0; 256];
    while matches!(reader.read(&mut rest), Ok(read) if read > 0) {}
    match held {
        Held::Session => {
            inner.peers().remove(&id);
            let _ = inbox.send(Message::Closed(id));
        }
        _ => peer.interrupted.store(true, Ordering::Relaxed),
    }
}

/// Answers `request`, made on the connection numbered `id`, if it needs no
/// model, and passes it to the model's thread if it does.
fn route(
    id: usize,
    request: &Request,
    peer: &Peer,
    inner: &Arc<Inner>,
    inbox: &Sender<Message>,
) -> Result<Held, Refused> {
    if request.from_page {
        return Err(Refused(
            403,
            "the dwim server does not answer pages in a browser".to_string(),
        ));
    }
    let gone = || Refused(503, "the dwim server is exiting".to_string());
    let answer = |body: Value| {
        let _ = peer.answer().json(200, &body);
        Ok(Held::Answered)
    };
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/dwim") => answer(json!(inner.welcome())),
        ("GET", "/health") => match inner.loaded.get() {
            Some(_) => answer(json!({ "status": "ok" })),
            None => Err(Refused(503, "the model is loading".to_string())),
        },
        ("GET", "/v1/models" | "/models") => {
            let capacity = inner.loaded.get().map(|loaded| loaded.capacity);
            answer(openai::models(&inner.hello.model, capacity))
        }
        ("POST", "/dwim/retire") => {
            let retired = inner.retire();
            let _ = inbox.send(Message::Wake);
            answer(json!(retired))
        }
        ("POST", "/dwim/measure") => {
            let format = &inner
                .loaded
                .get()
                .ok_or_else(|| Refused(503, "the model is loading".to_string()))?
                .format;
            let tokens = match request.json::<Measure>()? {
                Measure::Turn(turn) => format.measure(&turn),
                Measure::Answer { message, limit } => format.answer_tokens(&message, limit),
            }
            .map_err(|e| Refused(400, e.to_string()))?;
            answer(json!(Count { tokens }))
        }
        ("POST", "/dwim/interrupt") => {
            let Interrupt { session } = request.json()?;
            if let Some(peer) = inner.peers().get(&session) {
                peer.interrupted.store(true, Ordering::Relaxed);
            }
            answer(json!({}))
        }
        ("POST", "/dwim/session") => {
            let open: Open = request.json()?;
            inner.peers().insert(id, peer.clone());
            if inner.busy() {
                let _ = peer.said(&Said::Status(Status::Busy));
            }
            // A server that is exiting opens no session, and the
            // connection ends with it.
            inbox
                .send(Message::Open {
                    id,
                    peer: peer.clone(),
                    open,
                })
                .map_err(|_| gone())?;
            Ok(Held::Session)
        }
        ("POST", "/v1/chat/completions" | "/chat/completions") => {
            let body: Value = request.json()?;
            let asked = &body["dwim"];
            if let Some(session) = asked["session"].as_u64()
                && body["max_tokens"] != 0
                && let Some(peer) = inner.peers().get(&(session as usize))
            {
                // The reply that was to end early was the one before.
                peer.interrupted.store(false, Ordering::Relaxed);
            }
            if !asked.is_null() && inner.busy() {
                let _ = peer.said(&Said::Status(Status::Busy));
            }
            inbox
                .send(Message::Reply {
                    id,
                    peer: peer.clone(),
                    body,
                })
                .map_err(|_| gone())?;
            Ok(Held::Reply)
        }
        (
            _,
            "/dwim"
            | "/health"
            | "/v1/models"
            | "/models"
            | "/dwim/retire"
            | "/dwim/measure"
            | "/dwim/interrupt"
            | "/dwim/session"
            | "/v1/chat/completions"
            | "/chat/completions",
        ) => Err(Refused(
            405,
            format!("{} is not asked with {}", request.path, request.method),
        )),
        (_, path) => Err(Refused(404, format!("the dwim server has no {path}"))),
    }
}

impl Inner {
    /// Who the server is.
    fn welcome(&self) -> Welcome {
        Welcome {
            build: self.build.clone(),
            pid: process::id(),
            model: self.hello.model.clone(),
            device: self.hello.device.clone(),
            context: self.hello.context,
            room: self.hello.room,
            sessions: self.sessions.load(Ordering::Relaxed),
            guests: self.guests.load(Ordering::Relaxed),
        }
    }

    /// Has the server go: it stops listening, and says how many sessions
    /// it exits after.
    fn retire(&self) -> Retired {
        // The thread that takes connections finds out with the next one
        // it takes, which this makes.
        if !self.retiring.swap(true, Ordering::Relaxed) {
            let _ = TcpStream::connect_timeout(&self.address, ASKING);
        }
        Retired {
            sessions: self.sessions.load(Ordering::Relaxed),
        }
    }

    fn peers(&self) -> MutexGuard<'_, HashMap<usize, Peer>> {
        self.peers.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Notes whose request the model is on, if anyone's.
    fn set_serving(&self, connection: Option<usize>) {
        *self.serving.lock().unwrap_or_else(|e| e.into_inner()) = connection;
    }

    /// Whether the model is on a request.
    fn busy(&self) -> bool {
        self.serving
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
}

/// Where `session` is, for a response.
fn state<M: LanguageModel>(session: &Local<M>) -> State {
    State {
        tokens: session.tokens(),
        stats: session.stats(),
    }
}

/// A sequence no conversation has, taking the one of the guest that asked
/// the longest ago where none is free.
fn take(pool: &Rc<RefCell<Pool>>, guests: &mut Vec<Guest>) -> Result<Shared, Failed> {
    Shared::take(pool).or_else(|e| {
        let oldest = guests
            .iter()
            .enumerate()
            .min_by_key(|(_, guest)| guest.used)
            .map(|(at, _)| at)
            .ok_or_else(|| Failed::full(&e))?;
        // The guest gives its sequence back as it goes.
        guests.remove(oldest);
        Shared::take(pool).map_err(Failed::full)
    })
}

/// The conversation `request`, which is of no session, is answered on:
/// the guest that has read the most of it, or a new one.
fn guest<'a>(
    pool: &Rc<RefCell<Pool>>,
    guests: &'a mut Vec<Guest>,
    request: &openai::Request,
    format: &Arc<dyn Format>,
    sampler: &impl Fn(Option<f32>) -> Sampler,
) -> Result<&'a mut Served, Failed> {
    let chat = &request.chat;
    let read = |guest: &Guest| {
        guest
            .served
            .read
            .as_ref()
            .map_or(0, |read| read.turns.len())
    };
    let known = guests
        .iter()
        .enumerate()
        .filter(|(_, guest)| guest.served.goes_on(&chat.system, &chat.turns))
        .max_by_key(|(_, guest)| read(guest))
        .map(|(at, _)| at);
    let at = match known {
        Some(at) => at,
        None => {
            let shared = take(pool, guests)?;
            let session =
                Local::new(shared, format.clone(), sampler(None)).map_err(Failed::wrong)?;
            guests.push(Guest {
                served: Served {
                    session,
                    read: None,
                },
                used: Instant::now(),
            });
            guests.len() - 1
        }
    };
    let guest = &mut guests[at];
    guest.used = Instant::now();
    guest
        .served
        .session
        .set_sampler(sampler(request.temperature));
    // What the guest before asked of its thoughts is not asked of this
    // one's.
    guest.served.session.free_thoughts();
    Ok(&mut guest.served)
}

/// Answers `request` on the conversation `served`, to `peer`, as `named`:
/// reads what the model has not read of the conversation, and replies to
/// it, streaming the reply if the request asks for a stream, and ending
/// it early when `stop` says to. The state after a system prompt is saved
/// and taken up from under the model's name, which `states` is, if it is
/// to be.
fn serve(
    served: &mut Served,
    request: &openai::Request,
    peer: &Peer,
    stop: &dyn Fn() -> bool,
    states: Option<&str>,
    named: &Named,
    format: &dyn Format,
) -> Result<(), Failed> {
    let chat = &request.chat;
    let asked = request.dwim.clone().unwrap_or_default();
    // A session is told how the reading goes; anyone else waits.
    let extended = request.dwim.is_some();
    let progress = |read: usize, total: usize| {
        if extended {
            let _ = peer.said(&Said::Status(Status::Prompting { read, total }));
        }
    };
    let before = served.session.stats();
    let mut out = Out {
        peer,
        named,
        stream: request.stream,
        stop,
        limit: None,
        tokens: 0,
        capped: false,
        started: false,
        thought: String::new(),
        text: String::new(),
        unsent: (String::new(), String::new()),
    };
    if request.limit == Some(0) {
        let cached = served.catch_up(&chat.system, &chat.turns, states, progress)?;
        let state = state(&served.session);
        let usage = Usage {
            prompt: state.tokens,
            cached: cached.min(state.tokens),
            ..Usage::default()
        };
        let said = extended.then_some(Said::Read(state));
        return out.finish("length", &[], usage, request.usage, said);
    }
    let (last, earlier) = match chat.turns.split_last() {
        Some((last, earlier)) if !matches!(last, Turn::Reply { .. }) => (last, earlier),
        _ => {
            return Err(Failed::wrong(
                "the conversation does not end with something to reply to",
            ));
        }
    };
    let cached = served.catch_up(&chat.system, earlier, states, progress)?;
    Generation {
        reserve: asked.reserve,
        thought_limit: asked.thought_limit,
        closing: asked.closing.clone(),
    }
    .apply(&mut served.session);

    if let Some(heads) = &asked.heads {
        let Turn::User(message) = last else {
            return Err(Failed::wrong(
                "a plain answer is to a message from the user",
            ));
        };
        let limit = request.limit.ok_or_else(|| {
            Failed::wrong("a plain answer says how long it may be, as max_tokens")
        })?;
        let heads: Vec<(&str, usize)> = heads
            .iter()
            .map(|(head, share)| (head.as_str(), *share))
            .collect();
        let answer = served
            .session
            .answer(message, &heads, limit, |text| out.say(text))
            .map_err(Failed::wrong)?;
        served.add(last.clone());
        served.add(Turn::Reply {
            text: answer.text.clone(),
            calls: Vec::new(),
            thought: String::new(),
        });
        let usage = used(served, before, cached, false);
        let finish = if answer.cut { "length" } else { "stop" };
        let state = state(&served.session);
        let said = extended.then_some(Said::Answered { answer, state });
        return out.finish(finish, &[], usage, request.usage, said);
    }

    out.limit = request.limit;
    let reply = match last {
        Turn::User(message) => served.session.send(message, |chunk| out.push(chunk)),
        Turn::Results(outputs) => served.session.respond(outputs, |chunk| out.push(chunk)),
        Turn::Reply { .. } => unreachable!("a reply is replied to by no one"),
    }
    .map_err(Failed::wrong)?;
    // The reply's calls as the API carries them, and as the turn the
    // reply adds has them, which is how a client sends them back.
    let read: Vec<Option<(Value, String)>> = reply
        .calls
        .iter()
        .map(|written| openai::call(written, &request.tools, format))
        .collect();
    let mut kept = Turn::Reply {
        text: out.text.clone(),
        calls: reply
            .calls
            .iter()
            .zip(&read)
            .map(|(written, read)| match read {
                Some((_, kept)) => kept.clone(),
                None => openai::unread(written, format),
            })
            .collect(),
        thought: String::new(),
    };
    let mut carried: Vec<Value> = Vec::new();
    if read.iter().all(Option::is_some) {
        carried = read.into_iter().flatten().map(|(call, _)| call).collect();
    } else if !extended {
        // A call that cannot be read cannot be carried as one. The calls
        // go as the text the model wrote, for whoever reads the reply to
        // make of them what they can. A session is told them as written
        // regardless.
        let mut text = out.text.clone();
        for written in &reply.calls {
            let block = format!("<tool_call>{written}</tool_call>");
            out.unsent.1.push_str(&block);
            out.text.push_str(&block);
            text.push_str(&block);
        }
        kept = Turn::Reply {
            text,
            calls: Vec::new(),
            thought: String::new(),
        };
    }
    let text = match &kept {
        Turn::Reply { text, .. } if extended => text.clone(),
        _ => String::new(),
    };
    served.add(last.clone());
    served.add(kept);
    let usage = used(served, before, cached, reply.cut);
    let finish = match () {
        () if reply.cut || out.capped => "length",
        () if !carried.is_empty() => "tool_calls",
        () => "stop",
    };
    let state = state(&served.session);
    let said = extended.then_some(Said::Reply { reply, text, state });
    out.finish(finish, &carried, usage, request.usage, said)
}

/// What a reply used, on the conversation `served`, whose time had gone
/// where `before` says when the request came, and of which the model had
/// read `cached` tokens: the reply's thought has been dropped from the
/// conversation since, unless it was `cut` for room.
fn used(served: &Served, before: Stats, cached: usize, cut: bool) -> Usage {
    let after = served.session.stats();
    let reasoning = after.thought.tokens.saturating_sub(before.thought.tokens);
    let completion = reasoning + after.answer.tokens.saturating_sub(before.answer.tokens);
    let left = if cut {
        completion
    } else {
        completion - reasoning
    };
    let prompt = served.session.tokens().saturating_sub(left);
    Usage {
        prompt,
        cached: cached.min(prompt),
        completion,
        reasoning,
    }
}

/// A reply on its way out: as the chunks of a stream, or kept until it is
/// whole.
struct Out<'a> {
    peer: &'a Peer,
    named: &'a Named,
    stream: bool,
    /// Whether the reply is to end early.
    stop: &'a dyn Fn() -> bool,
    /// Most tokens the reply may run to, if they are limited, how many it
    /// has run to, and whether it was ended at the limit.
    limit: Option<usize>,
    tokens: usize,
    capped: bool,
    /// Whether the stream has begun.
    started: bool,
    /// The reply's thought and its text so far.
    thought: String,
    text: String,
    /// What of the two no chunk has carried yet.
    unsent: (String, String),
}

impl Out<'_> {
    /// Takes a piece of a reply as the model makes it. A chunk goes out
    /// with every token, with what the token added, so that whoever reads
    /// the stream sees the reply being made while what it adds is hidden,
    /// as a call's body is.
    fn push(&mut self, chunk: Chunk) -> ControlFlow<()> {
        match chunk {
            Chunk::Thought(piece) => {
                self.thought.push_str(piece);
                self.unsent.0.push_str(piece);
            }
            Chunk::Text(piece) => {
                self.text.push_str(piece);
                self.unsent.1.push_str(piece);
            }
            Chunk::Token => {
                self.tokens += 1;
                if self.send(Map::new(), None).is_err() || (self.stop)() {
                    return ControlFlow::Break(());
                }
                if self.limit.is_some_and(|limit| self.tokens >= limit) {
                    self.capped = true;
                    return ControlFlow::Break(());
                }
            }
        }
        ControlFlow::Continue(())
    }

    /// Takes a piece of a plain answer, which goes out as it comes.
    fn say(&mut self, text: &str) -> ControlFlow<()> {
        self.text.push_str(text);
        self.unsent.1.push_str(text);
        if self.send(Map::new(), None).is_err() || (self.stop)() {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    /// Sends a chunk with what no chunk has carried yet and `more`, which
    /// ends the reply if it says why it ends. A reply that is not
    /// streamed sends nothing until it is whole.
    fn send(&mut self, mut delta: Map<String, Value>, finish: Option<&str>) -> io::Result<()> {
        if !self.stream {
            self.unsent = Default::default();
            return Ok(());
        }
        if !self.started {
            self.started = true;
            delta.insert("role".to_string(), json!("assistant"));
        }
        let (thought, text) = std::mem::take(&mut self.unsent);
        if !thought.is_empty() {
            delta.insert("reasoning_content".to_string(), json!(thought));
        }
        if !text.is_empty() {
            delta.insert("content".to_string(), json!(text));
        }
        self.peer
            .answer()
            .event(&self.named.chunk(Value::Object(delta), finish))
    }

    /// Ends the reply: for the reason `finish`, with its `calls`, what it
    /// `usage` was if the request asked to be told, and what a session is
    /// `said` beside.
    fn finish(
        mut self,
        finish: &str,
        calls: &[Value],
        usage: Usage,
        tell_usage: bool,
        said: Option<Said>,
    ) -> Result<(), Failed> {
        // A client that is gone is not told, and that is no failure.
        let _ = self.end(finish, calls, usage, tell_usage, said);
        Ok(())
    }

    fn end(
        &mut self,
        finish: &str,
        calls: &[Value],
        usage: Usage,
        tell_usage: bool,
        said: Option<Said>,
    ) -> io::Result<()> {
        if !self.stream {
            let mut message = json!({ "role": "assistant", "content": self.text });
            if !self.thought.is_empty() {
                message["reasoning_content"] = json!(self.thought);
            }
            if !calls.is_empty() {
                message["tool_calls"] = self.named.calls(calls);
            }
            let mut body = self.named.whole(message, finish, &usage);
            if let Some(said) = said {
                body["dwim"] = json!(said);
            }
            return self.peer.answer().json(200, &body);
        }
        let mut delta = Map::new();
        if !calls.is_empty() {
            delta.insert("tool_calls".to_string(), self.named.calls(calls));
        }
        self.send(delta, Some(finish))?;
        if tell_usage {
            self.peer.answer().event(&self.named.used(&usage))?;
        }
        if let Some(said) = said {
            self.peer.said(&said)?;
        }
        self.peer.answer().done()
    }
}

impl Served {
    /// Whether the conversation that opens with `system` and goes on with
    /// `turns` goes on from the one the model has read. A reply is the
    /// same reply whatever space is around its text, which a client may
    /// not keep.
    fn goes_on(&self, system: &str, turns: &[Turn]) -> bool {
        let same = |read: &Turn, turn: &Turn| match (read, turn) {
            (
                Turn::Reply {
                    text: read,
                    calls: made,
                    ..
                },
                Turn::Reply { text, calls, .. },
            ) => read.trim() == text.trim() && made == calls,
            _ => read == turn,
        };
        self.read.as_ref().is_some_and(|read| {
            read.system == system
                && read.turns.len() <= turns.len()
                && read
                    .turns
                    .iter()
                    .zip(turns)
                    .all(|(read, turn)| same(read, turn))
        })
    }

    /// Has the model read the conversation that opens with `system` and
    /// goes on with `turns`: the turns it has yet to read, if the
    /// conversation goes on from the one it has read, and otherwise all of
    /// it, from the start, telling `on_progress` how the reading of the
    /// system prompt goes. Returns how many tokens of the conversation the
    /// model did not have to read.
    fn catch_up(
        &mut self,
        system: &str,
        turns: &[Turn],
        states: Option<&str>,
        on_progress: impl FnMut(usize, usize),
    ) -> Result<usize, Failed> {
        let mut known = self.session.tokens();
        if !self.goes_on(system, turns) {
            self.read = None;
            self.session.clear().map_err(Failed::wrong)?;
            let restored = match states {
                Some(model) => self.session.start(model, system, on_progress),
                None => self.session.system(system, on_progress).map(|()| false),
            }
            .map_err(Failed::wrong)?;
            known = if restored { self.session.tokens() } else { 0 };
            self.read = Some(Chat {
                system: system.to_string(),
                turns: Vec::new(),
            });
        }
        // A reading that fails part way leaves the model with turns that
        // are not known here.
        let mut read = self.read.take().expect("the conversation is open");
        let new = &turns[read.turns.len()..];
        if !new.is_empty() {
            self.session.replay(new).map_err(Failed::wrong)?;
            read.turns.extend_from_slice(new);
        }
        self.read = Some(read);
        Ok(known)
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

/// The model, shared by the conversations, and the numbers of its
/// sequences that none has.
struct Pool {
    model: Box<dyn LanguageModel>,
    free: Vec<usize>,
}

/// A conversation's handle on the shared model: a language model that is
/// the model running the conversation's own sequence, which it selects as
/// it is used, and gives back when it is dropped.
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
    use std::io::Write;

    use crate::{
        inference::testing::Scripted,
        model::{Reply, Tokenizer, qwen::ChatMl},
        providers::{Conversation, Provider, dwim::Address},
    };

    use super::*;

    /// A server at an address of its own, serving a scripted model that
    /// says `scripts` in turn, on a thread that ends when the server
    /// exits. If `hold` is given, the model holds once it has said that
    /// many tokens, until the server has been asked to end a reply early.
    fn server(scripts: &[&str], hold: Option<usize>) -> (Address, thread::JoinHandle<()>) {
        let scripts: Vec<String> = scripts.iter().map(|s| s.to_string()).collect();
        let mut server = Server::bind("127.0.0.1:0", hello(2, None)).unwrap();
        server.keep_no_states();
        let address = Address::new(&server.address().to_string());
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
            run(server, model, 2);
        });
        (address, handle)
    }

    fn hello(room: usize, context: Option<usize>) -> Hello {
        Hello {
            model: "tiny".to_string(),
            device: "cpu".to_string(),
            context,
            room,
        }
    }

    /// Serves `model` until the server exits, with room for `sessions`.
    fn run(server: Server, model: Scripted, sessions: usize) {
        let size = Size {
            sessions,
            context: 1 << 12,
            model: 0,
            conversation: 0,
        };
        server
            .run(
                Box::new(model),
                Arc::new(ChatMl::new(Tokenizer::tiny()).unwrap()),
                "cpu".to_string(),
                size,
                |temperature| Sampler::new(temperature.unwrap_or(0.0), 1, 1.0, 0.0, 1),
            )
            .unwrap();
    }

    fn open(address: &Address) -> Conversation {
        Conversation::new(address.clone().open(None, 0, |_| {}).unwrap())
    }

    /// The text of a reply to `message`.
    fn ask(session: &mut Conversation, message: &str) -> (String, Reply) {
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

    /// What the server answers a chat completions request with `body`, as
    /// a program that is no session of dwim's makes one: the status, and
    /// what came.
    fn post(address: &Address, body: &Value) -> (u16, String) {
        let response = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .build()
            .new_agent()
            .post(format!("http://{}/v1/chat/completions", address.at()))
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .unwrap();
        let status = response.status().as_u16();
        (status, response.into_body().read_to_string().unwrap())
    }

    /// Has the server go, and waits for it to.
    fn retire(address: &Address, handle: thread::JoinHandle<()>) {
        address.retire().unwrap();
        handle.join().unwrap();
        assert!(stops_listening(address));
    }

    /// Whether nothing listens at `address` any more, which is so a
    /// moment after the server is done: another thread has the listener.
    fn stops_listening(address: &Address) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while address.answers() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        !address.answers()
    }

    #[test]
    fn sessions_take_turns_with_their_own_state() {
        let (address, handle) = server(
            &[
                "</think>\n\nOne.",
                "</think>\n\nTwo.",
                "</think>\n\nThree.",
                "</think>\n\nFour.",
            ],
            None,
        );
        let mut a = open(&address);
        let mut b = open(&address);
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
        let refused = address.clone().open(None, 0, |_| {}).err().unwrap();
        assert!(refused.to_string().contains("no room"), "{refused}");
        drop(b);
        // The server hears of the close on a thread of its own, so the
        // open may come first, and is tried again.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut c = loop {
            match address.clone().open(None, 0, |_| {}) {
                Ok(session) => break Conversation::new(session),
                Err(_) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
                Err(e) => panic!("{e}"),
            }
        };
        c.start("Be brief.", |_, _| {}).unwrap();
        assert_eq!(c.tokens(), start);
        let b = c;

        // The server goes once asked to and its sessions are gone, and
        // listens for no more of them meanwhile.
        let welcome = address.hello().unwrap();
        assert_eq!((welcome.sessions, welcome.guests), (2, 0));
        assert_eq!(welcome.build, build());
        assert_eq!(address.retire().unwrap(), 2);
        drop(a);
        drop(b);
        handle.join().unwrap();
        assert!(stops_listening(&address));
    }

    #[test]
    fn a_conversation_sent_whole_again_is_read_once() {
        let (address, handle) = server(&["</think>\n\nOne.", "</think>\n\nTwo."], None);
        let mut session = open(&address);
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

        drop(session);
        retire(&address, handle);
    }

    #[test]
    fn a_reply_is_interrupted_and_the_session_goes_on() {
        let thought: String = (1..).map(|i: u32| i.to_string()).take(200).collect();
        // The model holds partway into the thought until the server has
        // heard the interrupt, so that the interrupt lands inside the reply
        // however the threads are scheduled.
        let (address, handle) = server(
            &[
                &format!(
                    "{thought}</think>\n\nSaid.<tool_call>\n<function=bash>\n<parameter=command>\necho\n</parameter>\n</function>\n</tool_call>"
                ),
                "</think>\n\nNext.",
            ],
            Some(20),
        );
        let mut session = open(&address);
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
        // The session and the server have the same reply, cut short, so
        // the next request goes on from it.
        let (next, _) = ask(&mut session, "on");
        assert_eq!(next.trim(), "Next.");

        drop(session);
        retire(&address, handle);
    }

    #[test]
    fn a_program_that_is_no_session_is_answered_as_the_api_has_it() {
        let (address, handle) = server(
            &[
                "Listing.</think>\n\nLooking.<tool_call>\n<function=count>\n<parameter=upto>\n3\n</parameter>\n</function>\n</tool_call>",
                "</think>\n\nThree of them.",
                "</think>\n\nElsewhere.",
            ],
            None,
        );
        let tools = json!([{ "type": "function", "function": {
            "name": "count",
            "description": "Counts.",
            "parameters": {
                "type": "object",
                "properties": { "upto": { "type": "integer" } },
                "required": ["upto"],
            },
        } }]);
        let mut messages = vec![
            json!({ "role": "system", "content": "Be brief." }),
            json!({ "role": "user", "content": "How many?" }),
        ];
        let (status, body) = post(&address, &json!({ "messages": messages, "tools": tools }));
        assert_eq!(status, 200, "{body}");
        let first: Value = serde_json::from_str(&body).unwrap();
        let choice = &first["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        let message = &choice["message"];
        assert_eq!(message["content"].as_str().unwrap().trim(), "Looking.");
        assert_eq!(
            message["reasoning_content"].as_str().unwrap().trim(),
            "Listing."
        );
        let call = &message["tool_calls"][0];
        assert_eq!(call["function"]["name"], "count");
        // The model wrote the number as text, and the tool takes a number.
        let arguments: Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments, json!({ "upto": 3 }));
        // Nothing of dwim's own is said to a program that did not ask.
        assert!(first.get("dwim").is_none());

        // The program sends the reply back as it got it, with the call's
        // result, and the server goes on from what the model has read.
        messages.push(message.clone());
        messages.push(json!({
            "role": "tool",
            "tool_call_id": call["id"],
            "content": "1 2 3",
        }));
        let body = json!({
            "messages": messages,
            "tools": tools,
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        let (status, stream) = post(&address, &body);
        assert_eq!(status, 200, "{stream}");
        let events: Vec<Value> = stream
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        assert!(stream.trim_end().ends_with("data: [DONE]"), "{stream}");
        assert!(events.iter().all(|event| event.get("dwim").is_none()));
        let said: String = events
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(said.trim(), "Three of them.");
        let finishes: Vec<&str> = events
            .iter()
            .filter_map(|event| event["choices"][0]["finish_reason"].as_str())
            .collect();
        assert_eq!(finishes, ["stop"]);
        let usage = &events.last().unwrap()["usage"];
        let prompt = usage["prompt_tokens"].as_u64().unwrap();
        let cached = usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        let before = first["usage"]["prompt_tokens"].as_u64().unwrap();
        assert!(cached > before && cached < prompt, "{usage}");

        // Another conversation is another's: nothing of it was read.
        let other = json!({ "messages": [{ "role": "user", "content": "Where?" }] });
        let (status, body) = post(&address, &other);
        assert_eq!(status, 200, "{body}");
        let third: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            third["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .trim(),
            "Elsewhere."
        );
        assert_eq!(third["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

        // What is asked wrongly is refused as the API refuses it.
        let (status, body) = post(&address, &json!({ "messages": [] }));
        assert_eq!(status, 400, "{body}");
        let refused: Value = serde_json::from_str(&body).unwrap();
        assert!(refused["error"]["message"].is_string(), "{body}");

        let welcome = address.hello().unwrap();
        assert_eq!((welcome.sessions, welcome.guests), (0, 4));
        retire(&address, handle);
    }

    #[test]
    fn a_session_takes_the_sequence_of_a_program_that_is_none() {
        let (address, handle) = server(
            &[
                "</think>\n\nOne.",
                "</think>\n\nTwo.",
                "</think>\n\nThree.",
                "</think>\n\nFour.",
            ],
            None,
        );
        // Two programs have the server's two sequences.
        let ask_as = |who: &str| {
            let body =
                json!({ "messages": [{ "role": "user", "content": who }], "max_tokens": 64 });
            let (status, body) = post(&address, &body);
            assert_eq!(status, 200, "{body}");
        };
        ask_as("first");
        ask_as("second");
        // A session opens regardless, and a third program is answered
        // too, on the sequence the one that asked the longest ago had.
        let mut session = open(&address);
        session.start("Be brief.", |_, _| {}).unwrap();
        let (three, _) = ask(&mut session, "third");
        assert_eq!(three.trim(), "Three.");
        ask_as("fourth");

        drop(session);
        retire(&address, handle);
    }

    #[test]
    fn a_page_in_a_browser_is_not_answered() {
        let (address, handle) = server(&[], None);
        let response = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .build()
            .new_agent()
            .post(format!("http://{}/dwim/retire", address.at()))
            .header("Origin", "http://example.com")
            .send("{}")
            .unwrap();
        assert_eq!(response.status().as_u16(), 403);
        assert!(address.hello().is_ok());
        retire(&address, handle);
    }

    #[test]
    fn an_idle_server_exits() {
        let mut server = Server::bind("127.0.0.1:0", hello(1, Some(7))).unwrap();
        server.set_idle(Duration::from_millis(200));
        let address = Address::new(&server.address().to_string());
        // Who the server is, it says at once, while the model loads.
        let welcome = address.hello().unwrap();
        assert_eq!(welcome.context, Some(7));
        assert_eq!(welcome.pid, process::id());
        // A session that opens meanwhile is told how the loading goes.
        let opening = thread::spawn({
            let address = address.clone();
            move || {
                let mut seen = Vec::new();
                let session = address.open(None, 0, |status| seen.push(status)).unwrap();
                (seen, session.capacity())
            }
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while server.inner.peers().is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        server.status(&Status::Weights { done: 1, total: 2 });
        let started = Instant::now();
        let handle = thread::spawn(move || {
            run(server, Scripted::new(&Tokenizer::tiny(), &[], 1 << 12), 1);
        });
        // The session ends as the thread that opened it does.
        let (seen, capacity) = opening.join().unwrap();
        assert_eq!(seen, [Status::Weights { done: 1, total: 2 }]);
        assert_eq!(capacity, 1 << 12);
        handle.join().unwrap();
        assert!(started.elapsed() >= Duration::from_millis(200));
        assert!(stops_listening(&address));
    }

    #[test]
    fn a_client_gone_before_its_session_opens_takes_no_room() {
        let mut server = Server::bind("127.0.0.1:0", hello(1, None)).unwrap();
        server.set_idle(Duration::from_millis(200));
        let address = Address::new(&server.address().to_string());
        // A client asks for a session while the model loads, and is gone
        // before it has loaded.
        let mut gone = TcpStream::connect(server.address()).unwrap();
        let open = json!(Open {
            temperature: None,
            speculate: 0,
        })
        .to_string();
        write!(
            gone,
            "POST /dwim/session HTTP/1.1\r\nHost: dwim\r\nContent-Length: {}\r\n\r\n{open}",
            open.len()
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while server.inner.peers().is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        drop(gone);
        let handle = thread::spawn(move || {
            run(server, Scripted::new(&Tokenizer::tiny(), &[], 1 << 12), 1);
        });
        // The one sequence there is goes to the client that is there.
        let session = address.clone().open(None, 0, |_| {}).unwrap();
        drop(session);
        handle.join().unwrap();
    }
}
