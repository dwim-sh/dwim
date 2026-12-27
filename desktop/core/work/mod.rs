//! A work: something asked of the agent, done in a copy of the project,
//! and then kept or discarded. It knows nothing of parts and maps, nor of
//! who asks.
//!
//! A work is on the disk until it is kept or discarded, so it is still
//! there after the app was quit.

pub mod agent;
mod copy;

use std::{
    env,
    error::Error,
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use dwim::sys::process;
use serde::{Deserialize, Serialize};

pub use crate::work::copy::Kept;
use crate::{
    sys::{self, Writable},
    work::copy::{Copy, GONE},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// What the agent of a work does, as it happens.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    /// The model is getting ready.
    Loading { text: String },
    /// The model is ready, and where it runs.
    Ready { model: String },
    /// A piece of what it thinks.
    Thought { text: String },
    /// A piece of what it says.
    Said { text: String },
    /// It started on something: what, and the file or folder it is in.
    Doing {
        kind: Kind,
        what: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        file: Option<String>,
    },
    /// The last line that the command it runs has printed.
    Printing { line: String },
    /// It is done with what it started on.
    Did,
    /// It is done with what it was asked, or was stopped.
    Over { stopped: bool },
    /// It could not go on.
    Failed { reason: String },
}

/// What sort of thing the agent does.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Read,
    Search,
    Run,
    Write,
    Other,
}

/// What the agent is told.
#[derive(Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Order {
    Say { text: String },
    Stop,
}

/// What is kept of a work beside its copy.
#[derive(Deserialize, Serialize)]
struct Notes {
    project: PathBuf,
    base: String,
    /// What the user asked, in order.
    asked: Vec<String>,
    /// The process that has the work open.
    owner: u32,
}

/// Something asked of the agent, and its copy of the project.
pub struct Work {
    copy: Copy,
    asked: Vec<String>,
    agent: Option<Running>,
}

/// The agent's process.
struct Running {
    child: Child,
    orders: ChildStdin,
}

/// Longest an agent told to end is waited for.
const ENDING: Duration = Duration::from_secs(2);

impl Work {
    /// Copies `project`, the top of a git project, for a work in it.
    /// Works are kept in `works`.
    pub fn new(project: &Path, works: &Path) -> Result<Self> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
        let home = works.join(format!("{now:x}"));
        // Noted first, so that what is left of it is found if this process
        // ends before the copy is made.
        fs::create_dir_all(&home)?;
        note(&home, project, "", &[])?;
        let made = Copy::make(project, &home).and_then(|copy| {
            let work = Self {
                copy,
                asked: Vec::new(),
                agent: None,
            };
            work.note()?;
            Ok(work)
        });
        if made.is_err() {
            let _ = fs::remove_dir_all(&home);
        }
        made
    }

    /// The work in `project` that was neither kept nor discarded, if there
    /// is one in `works` that no other process has open. What was left in
    /// `works` by a process that ended too soon is deleted.
    pub fn unfinished(project: &Path, works: &Path) -> Option<Self> {
        let project = project.canonicalize().ok()?;
        let mut homes: Vec<PathBuf> = fs::read_dir(works)
            .ok()?
            .filter_map(|entry| Some(entry.ok()?.path()))
            .collect();
        homes.sort();
        let mut found = None;
        for home in homes.into_iter().rev() {
            let name = home.file_name().unwrap_or_default().to_string_lossy();
            if name.starts_with(GONE) {
                let _ = copy::delete(&home);
                continue;
            }
            let notes = fs::read_to_string(home.join("work.json")).ok();
            let Some(notes) = notes.and_then(|text| serde_json::from_str::<Notes>(&text).ok())
            else {
                continue;
            };
            let open = notes.owner != std::process::id() && process::alive(notes.owner);
            let copy = Copy::again(&notes.project, &home, &notes.base);
            if open {
                continue;
            } else if notes.asked.is_empty() {
                let _ = copy.remove();
            } else if found.is_none() && notes.project == project && copy.dir().is_dir() {
                found = Some(Self {
                    copy,
                    asked: notes.asked,
                    agent: None,
                });
            }
        }
        let work = found?;
        work.note().ok()?;
        Some(work)
    }

    /// Whether the project still is as it was when it was copied.
    pub fn is_current(&self) -> bool {
        self.copy.is_current().unwrap_or(false)
    }

    /// Where works are kept: in the user's home, by a path without spaces,
    /// which some projects cannot be built under.
    pub fn place() -> Result<PathBuf> {
        let home = env::home_dir().ok_or("there is no home directory")?;
        Ok(home.join(".dwim").join("work"))
    }

    /// Where the copy is.
    pub fn dir(&self) -> PathBuf {
        self.copy.dir()
    }

    /// The git directory that knows the project as it was copied, and what
    /// it calls that.
    pub fn before(&self) -> (PathBuf, &str) {
        (self.copy.ledger(), self.copy.base())
    }

    /// What the user asked, in order.
    pub fn asked(&self) -> &[String] {
        &self.asked
    }

    /// Asks the agent for `text`, starting the agent if it is not running.
    /// `on_event` is told what it does, from another thread; after an
    /// [`Event::Over`] or [`Event::Failed`] it waits to be asked more.
    pub fn say(&mut self, text: &str, on_event: impl FnMut(Event) + Send + 'static) -> Result<()> {
        let mut message = text.to_string();
        if self
            .agent
            .as_mut()
            .is_none_or(|agent| !matches!(agent.child.try_wait(), Ok(None)))
        {
            if !self.asked.is_empty() {
                message = format!(
                    "Work was begun here on what is below, in a conversation that is gone. \
                     `git status` and `git diff` show what the files have now.\n\n{}\n\n\
                     Now the user asks:\n\n{text}",
                    self.asked.join("\n\n")
                );
            }
            self.agent = Some(self.start(on_event)?);
        }
        self.order(&Order::Say { text: message })?;
        self.asked.push(text.to_string());
        self.note()
    }

    /// Stops what the agent is doing. What it did stays.
    pub fn stop(&mut self) -> Result<()> {
        self.order(&Order::Stop)
    }

    /// Takes what was done to the project. The work is still there, for
    /// [`Work::remove`] to do away with.
    pub fn keep(&mut self) -> Result<Kept> {
        self.end();
        self.copy.keep()
    }

    /// Does away with the work and all that was done in it.
    pub fn remove(mut self) -> Result<()> {
        self.end();
        self.copy.remove()
    }

    fn order(&mut self, order: &Order) -> Result<()> {
        let agent = self.agent.as_mut().ok_or("the agent is not running")?;
        writeln!(agent.orders, "{}", serde_json::to_string(order)?)?;
        Ok(())
    }

    fn start(&self, mut on_event: impl FnMut(Event) + Send + 'static) -> Result<Running> {
        let writable = Writable {
            allowed: vec![self.copy.dir(), self.copy.tmp()],
            denied: vec![
                self.copy.project().to_path_buf(),
                self.copy.home().to_path_buf(),
            ],
        };
        let mut command = sys::confined(&env::current_exe()?, &writable)?;
        command
            .arg("agent")
            .current_dir(self.copy.dir())
            .env("PWD", self.copy.dir())
            .env("TMPDIR", self.copy.tmp())
            // Python would leave its compiled files among the changes.
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn()?;
        let orders = child.stdin.take().ok_or("the agent takes no orders")?;
        let output = child.stdout.take().ok_or("the agent says nothing")?;
        let errors = child.stderr.take().ok_or("the agent says nothing")?;
        let errors = thread::spawn(move || {
            let lines = BufReader::new(errors).lines().map_while(|line| line.ok());
            lines.filter(|line| !line.trim().is_empty()).last()
        });
        thread::spawn(move || {
            let mut waiting = false;
            for line in BufReader::new(output).lines().map_while(|line| line.ok()) {
                if let Ok(event) = serde_json::from_str(&line) {
                    waiting = matches!(event, Event::Over { .. } | Event::Failed { .. });
                    on_event(event);
                }
            }
            // An agent that ends while it is not waiting has failed.
            if !waiting {
                let said = errors.join().ok().flatten();
                let reason = said.map(|line| line.trim_start_matches("error: ").to_string());
                on_event(Event::Failed {
                    reason: reason.unwrap_or_else(|| "The agent ended".to_string()),
                });
            }
        });
        Ok(Running { child, orders })
    }

    /// Ends the agent, if it is running: it stops its commands first.
    fn end(&mut self) {
        let Some(Running { mut child, orders }) = self.agent.take() else {
            return;
        };
        drop(orders);
        let since = Instant::now();
        while matches!(child.try_wait(), Ok(None)) {
            if since.elapsed() > ENDING {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Keeps what is known of the work.
    fn note(&self) -> Result<()> {
        let copy = &self.copy;
        note(copy.home(), copy.project(), copy.base(), &self.asked)
    }
}

/// Keeps what is known of the work in `home`.
fn note(home: &Path, project: &Path, base: &str, asked: &[String]) -> Result<()> {
    let notes = Notes {
        project: project.to_path_buf(),
        base: base.to_string(),
        asked: asked.to_vec(),
        owner: std::process::id(),
    };
    let path = home.join("work.json");
    let partial = path.with_extension("partial");
    fs::write(&partial, serde_json::to_string(&notes)?)?;
    Ok(fs::rename(partial, path)?)
}

impl Drop for Work {
    fn drop(&mut self) {
        self.end();
    }
}
