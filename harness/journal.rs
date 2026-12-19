//! The journal of a session: its conversation, kept in a file as it goes,
//! for another process to go on with, as `--resume` does.
//!
//! The transcript says what happened in a session. The journal says where
//! its conversation stands, as the harness holds it: the turns since the
//! system prompt, or since the conversation was last compacted, what the
//! user has said, and the plan of the work. It is JSON Lines too, a record
//! appended for each turn the harness records and each change of the plan,
//! and one with the whole conversation where it starts over, so a session
//! that is killed leaves the conversation as of its last whole turn.
//!
//! A session that goes on from another has a journal of its own, which
//! starts with the conversation it took up: the other's is left as it was,
//! and can be gone on from again. Like the transcript, it is written as
//! best it can be: once a write fails, the rest goes unkept rather than
//! stopping the agent.

use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

use serde::{Deserialize, Serialize};

use crate::{harness::transcript, model::Turn, sys, tools::plan::Plan};

/// What a journal's file name ends with.
const EXTENSION: &str = "journal";

/// A conversation as a journal keeps it, and as another session goes on
/// with it.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct Saved {
    /// The user's messages of the session, oldest first, those a
    /// compaction has since cleared from the conversation among them.
    pub said: Vec<String>,
    /// The turns of the conversation, each with whether a user turn is the
    /// harness's own prompt rather than the user's message.
    pub turns: Vec<(Turn, bool)>,
    /// The plan of the work, as it stands.
    pub plan: Plan,
}

/// A record of the journal.
#[derive(Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Record {
    /// The conversation whole: what a session takes up, and what a
    /// compaction leaves.
    Conversation(Saved),
    /// A turn added to the conversation.
    Turn { turn: Turn, prompt: bool },
    /// The plan as it now stands.
    Plan { plan: Plan },
}

/// The journal of a session, written to a file as it goes; or nowhere.
pub struct Journal {
    file: Option<File>,
    path: Option<PathBuf>,
    /// The conversation the session goes on with, until the harness takes
    /// it up.
    resumed: Option<Saved>,
}

impl Journal {
    /// The journal of a session that starts now, going on with `resumed`
    /// if there is one: beside the transcript at `beside`, under its name,
    /// if that is where dwim put it, or else in a new file where a
    /// transcript would go. The session goes on without one, with a
    /// warning, if none can be written.
    pub fn open(beside: Option<&Path>, resumed: Option<Saved>) -> Self {
        let paths = match beside {
            Some(transcript) => vec![transcript.with_extension(EXTENSION)],
            None => transcript::folders()
                .unwrap_or_default()
                .into_iter()
                .map(|folder| folder.join(transcript::name()).with_extension(EXTENSION))
                .collect(),
        };
        let mut journal = Self::none();
        journal.resumed = resumed;
        for path in paths {
            match Self::create(&path) {
                Ok(file) => {
                    journal.file = Some(file);
                    journal.path = Some(path);
                    return journal;
                }
                Err(e) => eprintln!("warning: cannot write {}: {e}", path.display()),
            }
        }
        eprintln!("warning: the session cannot be resumed");
        journal
    }

    /// A journal that goes nowhere.
    pub fn none() -> Self {
        Self {
            file: None,
            path: None,
            resumed: None,
        }
    }

    /// The file the journal is written to, if there is one.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// The conversation the session goes on with, if it does and the
    /// harness has not taken it up yet.
    pub fn take_resumed(&mut self) -> Option<Saved> {
        self.resumed.take()
    }

    /// Keeps the conversation whole, as it stands where it starts over.
    pub fn conversation(&mut self, saved: Saved) {
        self.write(&Record::Conversation(saved));
    }

    /// Keeps a turn added to the conversation.
    pub fn turn(&mut self, turn: &Turn, prompt: bool) {
        self.write(&Record::Turn {
            turn: turn.clone(),
            prompt,
        });
    }

    /// Keeps the plan as it now stands.
    pub fn plan(&mut self, plan: &Plan) {
        self.write(&Record::Plan { plan: plan.clone() });
    }

    /// A file for a journal at `path`, with the directories it goes in
    /// made if they aren't there: readable by the user alone.
    fn create(path: &Path) -> io::Result<File> {
        if let Some(dir) = path.parent() {
            sys::fs::create_private_dir(dir)?;
        }
        sys::fs::create_private(path)
    }

    /// Appends a record, as a line of its own.
    fn write(&mut self, record: &Record) {
        let Some(file) = &mut self.file else {
            return;
        };
        let mut line = serde_json::to_string(record).unwrap_or_default();
        line.push('\n');
        if file.write_all(line.as_bytes()).is_err() {
            self.file = None;
        }
    }
}

impl Drop for Journal {
    /// Removes the journal of a session nothing was said in: there is
    /// nothing in it to go on with.
    fn drop(&mut self) {
        if let Some(path) = &self.path
            && fs::metadata(path).is_ok_and(|file| file.len() == 0)
        {
            let _ = fs::remove_file(path);
        }
    }
}

impl Saved {
    /// The conversation the journal at `path` keeps: its records taken in
    /// order, up to a last line that was cut short as it was written.
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut saved = Self::default();
        for line in BufReader::new(File::open(path)?).lines() {
            let Ok(record) = serde_json::from_str(&line?) else {
                break;
            };
            match record {
                Record::Conversation(whole) => saved = whole,
                Record::Turn { turn, prompt } => {
                    if let (Turn::User(message), false) = (&turn, prompt) {
                        saved.said.push(message.clone());
                    }
                    saved.turns.push((turn, prompt));
                }
                Record::Plan { plan } => saved.plan = plan,
            }
        }
        Ok(saved)
    }

    /// Whether there is nothing to go on with.
    pub fn is_empty(&self) -> bool {
        self.turns.is_empty() && self.said.is_empty()
    }
}

/// The journal of the session `session` names: a file, or the name of a
/// session of the working directory, as dwim says it when the session
/// ends.
pub fn named(session: &str) -> io::Result<PathBuf> {
    let path = Path::new(session);
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    transcript::folders()?
        .into_iter()
        .map(|folder| folder.join(session).with_extension(EXTENSION))
        .find(|path| path.is_file())
        .ok_or_else(|| {
            io::Error::other(format!("no session {session} of this directory to resume"))
        })
}

/// The journal of the session of the working directory that was last at
/// work, if it has had one.
pub fn last() -> io::Result<PathBuf> {
    transcript::folders()?
        .iter()
        .filter_map(|folder| fs::read_dir(folder).ok())
        .flatten()
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let written = modified(&path)?;
            Some((written, path))
        })
        .max()
        .map(|(_, path)| path)
        .ok_or_else(|| io::Error::other("no session of this directory to resume"))
}

/// The name of the session the journal at `path` is of, as `--resume`
/// takes it.
pub fn session(path: &Path) -> String {
    path.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// When the journal at `path` was last written, if it is one with
/// something in it.
fn modified(path: &Path) -> Option<SystemTime> {
    let file = fs::metadata(path).ok()?;
    (path.extension().is_some_and(|ext| ext == EXTENSION) && file.len() > 0)
        .then(|| file.modified().ok())
        .flatten()
}

#[cfg(test)]
mod tests {
    use std::{env, process};

    use super::*;

    fn reply(text: &str, calls: &[&str]) -> Turn {
        Turn::Reply {
            text: text.to_string(),
            calls: calls.iter().map(|call| call.to_string()).collect(),
            thought: String::new(),
        }
    }

    /// A journal in a file of its own, for a test to write and load.
    fn journal(name: &str) -> (Journal, PathBuf) {
        let path = env::temp_dir().join(format!("dwim-journal-{name}-{}.journal", process::id()));
        let journal = Journal {
            file: Some(Journal::create(&path).unwrap()),
            path: Some(path.clone()),
            resumed: None,
        };
        (journal, path)
    }

    #[test]
    fn keeps_the_conversation_of_a_killed_session() {
        let (mut journal, path) = journal("killed");
        journal.turn(&Turn::User("fix the tests".to_string()), false);
        journal.turn(&reply("Looking.", &["bash ls"]), false);
        journal.turn(&Turn::Results(vec!["a.rs".to_string()]), false);
        journal.turn(&Turn::User("go on".to_string()), true);
        // Killed while the next record was being written.
        journal
            .file
            .as_mut()
            .unwrap()
            .write_all(b"{\"type\":\"turn\",\"turn\":{\"Rep")
            .unwrap();
        let saved = Saved::load(&path).unwrap();
        assert_eq!(saved.turns.len(), 4);
        // The harness's own prompts are not what the user said.
        assert_eq!(saved.said, ["fix the tests"]);
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn starts_over_where_the_conversation_did() {
        // A compaction clears the turns before it, but not what the user
        // said in them.
        let (mut journal, path) = journal("compacted");
        journal.turn(&Turn::User("first".to_string()), false);
        journal.turn(&reply("Done.", &[]), false);
        let mut saved = Saved::load(&path).unwrap();
        saved.turns = vec![(Turn::User("a briefing".to_string()), true)];
        journal.conversation(saved);
        journal.turn(&Turn::User("second".to_string()), false);
        let saved = Saved::load(&path).unwrap();
        assert_eq!(saved.said, ["first", "second"]);
        assert_eq!(saved.turns.len(), 2);
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn leaves_no_journal_of_a_session_nothing_was_said_in() {
        let (journal, path) = journal("empty");
        drop(journal);
        assert!(!path.exists());
    }
}
