//! The agent of a work, in a process of its own: the whole of it is kept
//! from writing outside the copy, its own tools as much as the commands it
//! runs. It reads what it is told from its input, and says what it does on
//! its output, a line of JSON each.

use std::{
    env,
    error::Error,
    io::{self, BufRead, Write},
    ops::ControlFlow,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use dwim::{
    agent::{Settings, Status},
    harness::{self, Transcript},
    tools::Toolset,
    ui::{config::Config, session},
};
use serde_json::Value;

use crate::{
    sys,
    work::{Event, Kind, Order},
};

/// What the agent is told of where it works.
const WHERE: &str = "You work in a copy of the user's project. The user sees every change \
you make there, and chooses to keep or discard it all once you are done: there is no need to \
commit. Files outside the copy cannot be written, but for temporary ones. `swift build` and \
`swift test` need --disable-sandbox here.";

/// Longest a turn that is told to stop takes to: the model may be asked
/// something and not answer. The process ends then, and with it the turn.
const STOPPING: Duration = Duration::from_secs(4);

/// How often what a command prints is told.
const PRINTING: Duration = Duration::from_millis(250);

/// Runs the agent in the current directory until its input ends.
pub fn run() -> Result<(), Box<dyn Error>> {
    let (orders, asked) = mpsc::channel();
    // Counts the turns: a turn is stopped, not the one after it.
    let turn = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    thread::spawn({
        let (turn, stop) = (turn.clone(), stop.clone());
        move || {
            for line in io::stdin().lock().lines().map_while(Result::ok) {
                match serde_json::from_str(&line) {
                    Ok(Order::Say { text }) => drop(orders.send(text)),
                    Ok(Order::Stop) => {
                        stop.store(true, Ordering::Relaxed);
                        end_unless_over(&turn);
                    }
                    Err(e) => eprintln!("not understood: {e}"),
                }
            }
            // Whoever started this is gone.
            end();
        }
    });

    let mut agent = open(&env::current_dir()?)?;
    let model = agent.harness().session().provider().target();
    tell(&Event::Ready { model });
    let dir = env::current_dir()?;
    for text in asked {
        let mut teller = Teller::new(&dir);
        let result = agent.send(&text, |event| {
            teller.tell(event);
            if stop.load(Ordering::Relaxed) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        turn.fetch_add(1, Ordering::Relaxed);
        let stopped = stop.swap(false, Ordering::Relaxed);
        tell(&match result {
            Err(e) if !stopped => Event::Failed {
                reason: e.to_string(),
            },
            _ => Event::Over { stopped },
        });
    }
    Ok(())
}

/// Opens the agent as the user has dwim set up.
fn open(dir: &Path) -> Result<dwim::agent::Agent, Box<dyn Error>> {
    let config = Config::load()?;
    let kept = session::kept(&config);
    let mut settings = Settings::new(dir, kept.map(|(_, model)| model).unwrap_or_default());
    settings.provider = kept.map(|(kind, _)| kind);
    settings.model_given = false;
    settings.steering = config.steering();
    settings.tools = Toolset::Python;
    settings.instructions = Some(WHERE.to_string());
    session::follow_server(&mut settings);
    if let Some(served) = settings.served.as_ref().filter(|served| !served.answered) {
        let base = &served.base;
        let near = ["://localhost", "://127.", "://[::1]"];
        let hint = if near.iter().any(|host| base.contains(host)) {
            ""
        } else {
            sys::NETWORK_HINT
        };
        return Err(format!("the model’s server at {base} does not answer{hint}").into());
    }
    let last = Mutex::new(String::new());
    session::load(&settings, Transcript::none(), move |status| {
        let text = loading(&status);
        let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
        if *last != text {
            tell(&Event::Loading { text: text.clone() });
            *last = text;
        }
    })
}

/// What is said of the model while it gets ready.
fn loading(status: &Status) -> String {
    let part = |done: u64, total: u64| 100 * done / total.max(1);
    match status {
        Status::Downloading {
            done,
            total: Some(total),
            ..
        } => format!("Downloading the model, {}%", part(*done, *total)),
        Status::Downloading { .. } => "Downloading the model".to_string(),
        Status::Weights { done, total } => {
            format!("Loading the model, {}%", part(*done as u64, *total as u64))
        }
        Status::Busy => "Waiting for the model".to_string(),
        _ => "Getting ready".to_string(),
    }
}

/// Puts what the harness reports in the words of a work.
struct Teller<'a> {
    dir: &'a Path,
    /// The last line of a command that was told, and when.
    printed: Option<(Instant, String)>,
}

impl<'a> Teller<'a> {
    fn new(dir: &'a Path) -> Self {
        Self { dir, printed: None }
    }

    fn tell(&mut self, event: harness::Event) {
        tell(&match event {
            harness::Event::Thought(text) => Event::Thought { text },
            harness::Event::Text(text) => Event::Said { text },
            // Its notes to itself are not something it does.
            harness::Event::Call { name, .. } if ["plan", "done"].contains(&name.as_str()) => {
                return;
            }
            // What its code does follows, a step at a time.
            harness::Event::Call { name, .. } if name == "python" => Event::Doing {
                kind: Kind::Other,
                what: "Running code".to_string(),
                file: None,
            },
            harness::Event::Call {
                name,
                detail,
                arguments,
            }
            | harness::Event::Step {
                name,
                detail,
                arguments,
            } => Event::Doing {
                kind: kind(&name),
                what: detail,
                file: self.file(&arguments),
            },
            harness::Event::Progress(progress) => {
                let told = self.printed.as_ref().is_some_and(|(when, line)| {
                    when.elapsed() < PRINTING || *line == progress.line
                });
                if told || progress.line.is_empty() {
                    return;
                }
                self.printed = Some((Instant::now(), progress.line.clone()));
                Event::Printing {
                    line: progress.line,
                }
            }
            harness::Event::Output(_) => Event::Did,
            harness::Event::Compacting => Event::Loading {
                text: "Making room in the conversation".to_string(),
            },
            _ => return,
        });
    }

    /// The file or folder a call is about, by its path in the project.
    fn file(&self, arguments: &Value) -> Option<String> {
        let path = self.dir.join(arguments.get("path")?.as_str()?);
        let inside = path.strip_prefix(self.dir).ok()?.to_str()?;
        let inside = inside.trim_start_matches("./").trim_end_matches('/');
        (!inside.is_empty() && inside != ".").then(|| inside.to_string())
    }
}

fn kind(tool: &str) -> Kind {
    match tool {
        "read" => Kind::Read,
        "grep" | "glob" => Kind::Search,
        "bash" | "job" => Kind::Run,
        "edit" | "write" => Kind::Write,
        _ => Kind::Other,
    }
}

fn tell(event: &Event) {
    if let Ok(line) = serde_json::to_string(event) {
        let _ = writeln!(io::stdout().lock(), "{line}");
    }
}

/// Ends this process after a while, unless the turn under way is over by
/// then.
fn end_unless_over(turn: &Arc<AtomicU64>) {
    let (turn, stopping) = (turn.clone(), turn.load(Ordering::Relaxed));
    thread::spawn(move || {
        thread::sleep(STOPPING);
        if turn.load(Ordering::Relaxed) == stopping {
            tell(&Event::Over { stopped: true });
            end();
        }
    });
}

/// Ends this process, and with it the commands that are running.
fn end() {
    // SAFETY: raise only sends this process a signal, whose handler, if a
    // command has run, stops what the command started.
    unsafe { libc::raise(libc::SIGTERM) };
}
