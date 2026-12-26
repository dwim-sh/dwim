//! The messages between the core and an app: a line of JSON each. An app
//! ignores a message, or a field, that it does not know, so fields are
//! added and never change what they mean.

use serde::Serialize;

use crate::{project::Map, themes::Theme};

/// What the core tells an app.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message {
    /// What a project is made of.
    Map(Map),
    /// The colour themes to choose from.
    Themes { themes: Vec<Theme> },
}

impl Message {
    /// The message as it is sent, without the end of the line.
    pub fn line(&self) -> serde_json::Result<String> {
        serde_json::to_string(self)
    }
}
