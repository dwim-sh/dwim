//! The colour themes the apps come with. A theme is a file here and a line
//! in [`FILES`]. An app adds one of its own: the colours of the system.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

const FILES: [&str; 3] = [
    include_str!("catppuccin-latte.json"),
    include_str!("catppuccin-mocha.json"),
    include_str!("monokai.json"),
];

/// Colours by what they are for, such as `changed`, never by where they
/// are drawn.
#[derive(Deserialize, Serialize)]
pub struct Theme {
    pub name: String,
    pub dark: bool,
    /// Each as `#rrggbb`.
    pub colors: BTreeMap<String, String>,
}

/// The themes the apps come with.
pub fn all() -> serde_json::Result<Vec<Theme>> {
    FILES
        .iter()
        .map(|file| serde_json::from_str(file))
        .collect()
}
