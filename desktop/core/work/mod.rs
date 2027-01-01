//! A work: something asked of the agent, done in a copy of the project.
//! What it did lands in the project when it is done, and more can be asked
//! after that. It knows nothing of parts and maps, nor of who asks.
//!
//! A work is on the disk until it is deleted, so it is still there after
//! the app was quit.

pub mod agent;
mod copy;
pub mod result;
pub mod steps;

use std::{
    env,
    error::Error,
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use dwim::sys::process;
use serde::{Deserialize, Serialize};

pub use crate::work::copy::Landed;
use crate::{
    sys::{self, Writable},
    work::{
        copy::{Copy, GONE},
        result::Wanted,
    },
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
    /// The command it ran has ended, and whether as it should. Not told of
    /// one that only looks at something or for it.
    Ran { ok: bool },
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
    /// What the user calls the work, if they gave it a name.
    #[serde(default)]
    name: Option<String>,
    /// What the user asked, in order.
    asked: Vec<String>,
    /// What the agent said last.
    #[serde(default)]
    said: String,
    /// What a program should print, if that is what was asked.
    #[serde(default)]
    wanted: Option<Wanted>,
    /// The command whose result is shown.
    #[serde(default)]
    shows: Option<String>,
    /// Whether the project has all that was done.
    #[serde(default)]
    landed: bool,
    /// The process that has the work open.
    owner: u32,
}

/// Something asked of the agent, and its copy of the project.
pub struct Work {
    copy: Copy,
    name: Option<String>,
    asked: Vec<String>,
    said: String,
    wanted: Option<Wanted>,
    shows: Option<String>,
    landed: bool,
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
    /// What to call the next work: not the same twice, and a later one
    /// comes after an earlier one.
    pub fn next_id() -> String {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        format!("{:x}", now.unwrap_or_default().as_micros())
    }

    /// Copies `project`, the top of a git project or a folder in none, for a work in it, called
    /// `id`. Works are kept in `works`.
    pub fn new(project: &Path, works: &Path, id: &str) -> Result<Self> {
        let home = works.join(id);
        // Noted first, so that what is left of it is found if this process
        // ends before the copy is made.
        fs::create_dir_all(&home)?;
        note(&home, &Notes::new(project, ""))?;
        let made = Copy::make(project, &home).and_then(|copy| {
            let work = Self {
                copy,
                name: None,
                asked: Vec::new(),
                said: String::new(),
                wanted: None,
                shows: None,
                landed: false,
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

    /// The works in `project` that were not deleted, those of `works` that
    /// no other process has open, the oldest first. What was
    /// left in `works` by a process that ended too soon is deleted.
    pub fn unfinished(project: &Path, works: &Path) -> Vec<Self> {
        let (Ok(project), Ok(homes)) = (project.canonicalize(), fs::read_dir(works)) else {
            return Vec::new();
        };
        let mut homes: Vec<PathBuf> = homes.filter_map(|entry| Some(entry.ok()?.path())).collect();
        homes.sort();
        let mut found = Vec::new();
        for home in homes {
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
            } else if notes.project == project && copy.dir().is_dir() {
                let work = Self {
                    copy,
                    name: notes.name,
                    asked: notes.asked,
                    said: notes.said,
                    wanted: notes.wanted,
                    shows: notes.shows,
                    landed: notes.landed,
                    agent: None,
                };
                if work.note().is_ok() {
                    found.push(work);
                }
            }
        }
        found
    }

    /// What the work is called among all there are.
    pub fn id(&self) -> String {
        let name = self.copy.home().file_name().unwrap_or_default();
        name.to_string_lossy().into_owned()
    }

    /// What the work is called on screen: what the user calls it, or what
    /// was asked first.
    pub fn name(&self) -> &str {
        let first = self.asked.first().map_or("", |text| without_place(text));
        self.name.as_deref().unwrap_or(first)
    }

    /// Calls the work `name`, or by what was asked if that is empty.
    pub fn rename(&mut self, name: &str) -> Result<()> {
        let name = name.trim();
        self.name = (!name.is_empty()).then(|| name.to_string());
        self.note()
    }

    /// What a program is to print, if the user changed what it printed.
    pub fn wanted(&self) -> Option<&Wanted> {
        self.wanted.as_ref()
    }

    /// Asks the agent to have a program print what is `wanted`.
    pub fn want(
        &mut self,
        wanted: Wanted,
        on_event: impl FnMut(Event) + Send + 'static,
    ) -> Result<()> {
        self.say(&wanted.request(), on_event)?;
        self.wanted = Some(wanted);
        self.note()
    }

    /// The command whose result is shown, if there is one.
    pub fn shows(&self) -> Option<&str> {
        let wanted = self.wanted.as_ref().map(|wanted| &wanted.command);
        self.shows.as_ref().or(wanted).map(String::as_str)
    }

    /// Has the result of `command` shown from now on.
    pub fn show(&mut self, command: &str) -> Result<()> {
        self.shows = Some(command.to_string());
        self.note()
    }

    /// What runs `line` in the copy as the user's shell would, as confined
    /// as the agent is.
    pub fn shell(&self, line: &str) -> Result<Command> {
        let mut command = self.confined(Path::new("/bin/sh"))?;
        command.args(["-c", line]);
        Ok(command)
    }

    /// What the agent said last.
    pub fn said(&self) -> &str {
        &self.said
    }

    /// Keeps what the agent `said`, to be read again another day.
    pub fn heard(&mut self, said: &str) -> Result<()> {
        self.said = said.to_string();
        self.note()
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
        // Whatever the user did since is what it goes on from.
        let edited = if self.landed {
            self.copy.catch_up()?
        } else {
            Vec::new()
        };
        self.landed = false;
        self.note()?;
        let mut message = text.to_string();
        if self
            .agent
            .as_mut()
            .is_none_or(|agent| !matches!(agent.child.try_wait(), Ok(None)))
        {
            if !self.asked.is_empty() {
                let look = if self.dir().join(".git").exists() {
                    "`git status` and `git diff` show what the files have now."
                } else {
                    "Look at the files for what they have now."
                };
                message = format!(
                    "Work was begun here on what is below, in a conversation that is gone. \
                     {look}\n\n{}\n\n\
                     Now the user asks:\n\n{text}",
                    self.asked.join("\n\n")
                );
            }
            self.agent = Some(self.start(on_event)?);
        } else if !edited.is_empty() {
            message = format!("{}\n\n{text}", changed_since(&edited));
        }
        self.order(&Order::Say { text: message })?;
        self.asked.push(text.to_string());
        self.said.clear();
        // What is asked now may be for something else to be printed.
        self.wanted = None;
        self.note()
    }

    /// Stops what the agent is doing. What it did stays.
    pub fn stop(&mut self) -> Result<()> {
        self.order(&Order::Stop)
    }

    /// Takes what was done to the project, while the agent waits. What is
    /// asked next goes on from there.
    pub fn land(&mut self) -> Result<Landed> {
        let landed = self.copy.land()?;
        self.landed = matches!(landed, Landed::Files(_));
        self.note()?;
        Ok(landed)
    }

    /// Whether the project has all that was done.
    pub fn has_landed(&self) -> bool {
        self.landed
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

    /// What runs `program` in the copy, able to write only there.
    fn confined(&self, program: &Path) -> Result<Command> {
        let writable = Writable {
            allowed: vec![self.copy.dir(), self.copy.tmp()],
            denied: vec![
                self.copy.project().to_path_buf(),
                self.copy.home().to_path_buf(),
            ],
        };
        let mut command = sys::confined(program, &writable)?;
        command
            .current_dir(self.copy.dir())
            .env("PWD", self.copy.dir())
            .env("TMPDIR", self.copy.tmp())
            // Python would leave its compiled files among the changes.
            .env("PYTHONDONTWRITEBYTECODE", "1");
        Ok(command)
    }

    fn start(&self, mut on_event: impl FnMut(Event) + Send + 'static) -> Result<Running> {
        let mut command = self.confined(&env::current_exe()?)?;
        command
            .arg("agent")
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
        let notes = Notes {
            name: self.name.clone(),
            asked: self.asked.clone(),
            said: self.said.clone(),
            wanted: self.wanted.clone(),
            shows: self.shows.clone(),
            landed: self.landed,
            ..Notes::new(self.copy.project(), self.copy.base())
        };
        note(self.copy.home(), &notes)
    }
}

impl Notes {
    /// Of a work of this process in which nothing was asked yet.
    fn new(project: &Path, base: &str) -> Self {
        Self {
            project: project.to_path_buf(),
            base: base.to_string(),
            name: None,
            asked: Vec::new(),
            said: String::new(),
            wanted: None,
            shows: None,
            landed: false,
            owner: std::process::id(),
        }
    }
}

/// What is asked of the agent when the user asks for `text` about `place`,
/// a part, a file or lines of one.
pub fn about(place: &str, text: &str) -> String {
    format!("About `{place}`: {text}")
}

/// What the agent is told of `files` that are not as it left them.
fn changed_since(files: &[String]) -> String {
    const MOST: usize = 20;
    let named = files[..files.len().min(MOST)].join("`, `");
    let more = match files.len().saturating_sub(MOST) {
        0 => String::new(),
        more => format!(" and {more} more"),
    };
    format!("The user has since changed `{named}`{more}. Read them again before you rely on them.")
}

/// What the user wrote of `asked`, without the place that [`about`] added.
pub fn without_place(asked: &str) -> &str {
    asked
        .strip_prefix("About `")
        .and_then(|rest| rest.split_once("`: "))
        .map_or(asked, |(_, text)| text)
}

/// Keeps what is known of the work in `home`.
fn note(home: &Path, notes: &Notes) -> Result<()> {
    let path = home.join("work.json");
    let partial = path.with_extension("partial");
    fs::write(&partial, serde_json::to_string(notes)?)?;
    Ok(fs::rename(partial, path)?)
}

impl Drop for Work {
    fn drop(&mut self) {
        self.end();
    }
}
