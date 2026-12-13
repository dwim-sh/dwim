//! Putting text on the clipboard.

use std::{io, process::Command};

use crate::sys::unix::process;

/// Puts `text` on the clipboard with `pbcopy`.
pub fn copy(text: &str) -> io::Result<()> {
    process::feed(Command::new("pbcopy"), text)
}
