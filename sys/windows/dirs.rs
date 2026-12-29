//! Per-user directories on Windows.

use std::path::PathBuf;

/// Returns the user's home directory.
pub fn home() -> Option<PathBuf> {
    dirs::home_dir()
}

/// Returns the roaming configuration directory.
pub fn config() -> Option<PathBuf> {
    dirs::config_dir()
}

/// Returns the local cache directory.
pub fn cache() -> Option<PathBuf> {
    dirs::cache_dir()
}

/// Returns the local directory for persistent application state.
pub fn state() -> Option<PathBuf> {
    dirs::data_local_dir()
}

/// Windows has no separate per-login runtime directory.
pub fn runtime() -> Option<PathBuf> {
    None
}
