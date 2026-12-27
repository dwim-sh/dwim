//! The messages between the core and an app, a line of JSON each, and what
//! is done about them. An app ignores a message, or a field, that it does
//! not know, so fields are added and never change what they mean.
//!
//! This is where the map of a project and the work in it meet: when the
//! agent has changed something in its copy, the map of the copy is read
//! again. Neither knows of the other.

mod maps;
mod serve;

use serde::{Deserialize, Serialize};

pub use crate::bridge::serve::serve;
use crate::{
    project::{Code, Map},
    themes::Theme,
    work::Event,
};

/// What an app asks of the core.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Request {
    /// Show the project in `dir`, with what changed since `since`.
    Open { dir: String, since: Option<String> },
    /// Read the project's files again.
    Reload,
    /// Show what is in the file at `path`.
    Code { path: String },
    /// The user is about to ask for something: a copy of the project is
    /// made ready, which can take some seconds.
    Prepare,
    /// Ask the agent for something, or for more. It is about the part or
    /// file `about`, if that is given.
    Ask { text: String, about: Option<String> },
    /// Stop what the agent is doing.
    Stop,
    /// Take what the agent did to the project.
    Keep,
    /// Do away with what the agent did.
    Discard,
}

/// What the core tells an app.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message<'a> {
    /// What a project is made of: the project itself or, while there is
    /// work in it, the copy that is done in, with what the agent changed.
    Map(&'a Map),
    /// What is in a file, with what changed in it.
    Code(&'a Code),
    /// The colour themes to choose from.
    Themes { themes: &'a [Theme] },
    /// There is work in the project, neither kept nor discarded, and what
    /// was asked last. The agent is not at it until something says so.
    Work { asked: &'a str },
    /// What the agent does.
    Agent { event: &'a Event },
    /// The work is over: how many files of the project it changed, if it
    /// was kept.
    Closed { kept: Option<usize> },
    /// The work was not kept, and is still there: these files changed in
    /// the project too.
    Refused { files: &'a [String] },
    /// What was asked could not be done.
    Failed { to: &'static str, reason: String },
}

impl Message<'_> {
    /// The message as it is sent, without the end of the line.
    pub fn line(&self) -> serde_json::Result<String> {
        serde_json::to_string(self)
    }
}
