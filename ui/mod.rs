//! User interfaces and the session they share.

pub mod config;
#[cfg(feature = "gtk")]
pub mod gtk;
pub mod report;
pub mod session;
#[cfg(feature = "cli")]
pub mod tui;
pub mod units;
pub mod worker;

use std::path::Path;

use crate::sys;

/// A path, with the home directory as `~`.
pub fn tilde(path: &Path) -> String {
    match sys::dirs::home().and_then(|home| path.strip_prefix(home).ok()) {
        Some(rest) if rest.as_os_str().is_empty() => "~".to_string(),
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}
