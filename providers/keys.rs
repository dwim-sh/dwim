//! API keys for remote providers: resolved from the provider's environment
//! variable first, or else from a user-private file in the configuration
//! directory kept from signing in.

use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
};

use crate::{model::Result, providers::Kind, sys};

/// The API key for `kind`, if there is one: the environment's, or else the
/// one kept from signing in.
pub fn find(kind: Kind) -> Option<String> {
    from_env(kind).or_else(|| stored(kind))
}

/// The API key for `kind` from the environment, if set and non-empty.
pub fn from_env(kind: Kind) -> Option<String> {
    let var = kind.env_var()?;
    env::var(var).ok().filter(|key| !key.trim().is_empty())
}

/// The API key for `kind` kept on disk from signing in, if there is one.
pub fn stored(kind: Kind) -> Option<String> {
    let key = fs::read_to_string(path(kind)?).ok()?;
    Some(key.trim().to_string()).filter(|key| !key.is_empty())
}

/// Stores `key` for `kind` for future runs, readable by the user alone, and
/// returns the file it was written to. Its directory is user-private as well.
pub fn store(kind: Kind, key: &str) -> Result<PathBuf> {
    let path = path(kind).ok_or("there is no directory to keep the key in")?;
    if let Some(dir) = path.parent() {
        sys::fs::create_private_dir(dir)?;
    }
    let mut file = sys::fs::create_private(&path)?;
    writeln!(file, "{key}")?;
    Ok(path)
}

/// Removes the stored API key for `kind`, returning whether one existed.
pub fn remove(kind: Kind) -> Result<bool> {
    let path = path(kind).ok_or("there is no directory the key is kept in")?;
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Where the key for `kind` is stored: in the user's configuration directory
/// (`~/.config`, or on macOS `~/Library/Application Support`), named for the
/// provider as `--provider` names it.
fn path(kind: Kind) -> Option<PathBuf> {
    Some(
        sys::dirs::config()?
            .join("dwim")
            .join(format!("{kind}.key")),
    )
}
