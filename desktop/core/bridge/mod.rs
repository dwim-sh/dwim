//! The messages between the core and an app, a line of JSON each, and what
//! is done about them. An app ignores a message, or a field, that it does
//! not know, so fields are added and never change what they mean.
//!
//! This is where the map of a project and the work in it meet: when the
//! agent has changed something in its copy, the map of the copy is read
//! again. Neither knows of the other.

mod maps;
mod serve;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub use crate::bridge::serve::serve;
use crate::{
    project::{Change, Code, Map},
    prose::Block,
    themes::Theme,
    work::{Event, result::Row},
};

/// What an app asks of the core. There can be several works in a project
/// at once, each called by the name the core gave it.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Request {
    /// Show the project in `dir`, with what changed since `since`.
    Open { dir: String, since: Option<String> },
    /// Show what `work` made of the project, or the project itself.
    Show { work: Option<String> },
    /// Read the project's files again.
    Reload,
    /// Show what is in the file at `path`, in what is shown.
    Code { path: String },
    /// The user is about to ask for something new: a copy of the project is
    /// made ready, which can take some seconds.
    Prepare,
    /// Ask the agent of `work` for more, or for something new, which is
    /// shown from then on. It is about the part or file `about`, if that is
    /// given.
    Ask {
        work: Option<String>,
        text: String,
        about: Option<String>,
    },
    /// Run the command whose result is shown for `work` once more.
    Again { work: String },
    /// Have the agent change the project until the command whose
    /// result is shown for `work` prints `text`.
    Want { work: String, text: String },
    /// Call the work something else.
    Rename { work: String, name: String },
    /// Stop what the agent is doing.
    Stop { work: String },
    /// Do away with the work. What it did to the project stays.
    Delete { work: String },
}

/// What the core tells an app.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message<'a> {
    /// What a project is made of: the project itself or, for a `work`, the
    /// copy that is done in, with what the agent changed.
    Map {
        #[serde(skip_serializing_if = "Option::is_none")]
        work: Option<&'a str>,
        #[serde(flatten)]
        map: &'a Map,
    },
    /// What a work that is not shown has changed, by the paths of files.
    Changed {
        work: &'a str,
        files: &'a BTreeMap<String, Change>,
    },
    /// What is in a file, with what changed in it.
    Code(&'a Code),
    /// The colour themes to choose from.
    Themes { themes: &'a [Theme] },
    /// There is a work in the project: what it is called, what was asked
    /// last and what the agent said to it, whether the project has what was
    /// done, and whether the agent is at it.
    Work {
        work: &'a str,
        name: &'a str,
        asked: &'a str,
        said: &'a str,
        landed: bool,
        working: bool,
    },
    /// What the agent of a work does.
    Agent { work: &'a str, event: &'a Event },
    /// A step the agent takes, by its place among those since something
    /// was asked: what it is, and how the last command of it ended.
    Step {
        work: &'a str,
        at: usize,
        text: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        ok: Option<bool>,
    },
    /// What the agent said last, to be shown.
    Prose { work: &'a str, blocks: &'a [Block] },
    /// What the command that the agent of a work chose to show prints, next
    /// to what it should.
    Result {
        work: &'a str,
        command: &'a str,
        /// Whether it is being run, and this is what it printed before.
        running: bool,
        /// Whether it ended as it should.
        ok: bool,
        /// Whether the user has said what it should print.
        wanted: bool,
        rows: &'a [Row],
        /// Why it could not be run to its end.
        #[serde(skip_serializing_if = "Option::is_none")]
        problem: Option<&'a str>,
    },
    /// The project has what was done in a work, in this many files.
    Landed { work: &'a str, count: usize },
    /// The project does not have what was done: these files changed there
    /// too, in the same lines.
    Refused { work: &'a str, files: &'a [String] },
    /// The work is gone.
    Closed { work: &'a str },
    /// What was asked could not be done.
    Failed {
        to: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        work: Option<&'a str>,
        reason: String,
    },
}

impl Message<'_> {
    /// The message as it is sent, without the end of the line.
    pub fn line(&self) -> serde_json::Result<String> {
        serde_json::to_string(self)
    }
}
