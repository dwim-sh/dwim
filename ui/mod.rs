//! User interfaces and the session they share.

pub mod config;
pub mod report;
pub mod session;
pub mod tui;
pub mod units;
pub mod worker;

use std::path::Path;

use crate::{harness::journal, sys};

/// What a session says as it ends about going on with it: the command
/// that does, after a blank line. A session nothing was said in leaves
/// nothing in the journal at `path` to go on with, and says nothing.
pub fn to_resume(path: &Path) -> Option<String> {
    let said = path.metadata().is_ok_and(|file| file.len() > 0);
    said.then(|| {
        format!(
            "\nTo resume this session, run:\n\ndwim --resume {}",
            journal::session(path)
        )
    })
}

/// A path, with the home directory as `~`.
pub fn tilde(path: &Path) -> String {
    match sys::dirs::home().and_then(|home| path.strip_prefix(home).ok()) {
        Some(rest) if rest.as_os_str().is_empty() => "~".to_string(),
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}
