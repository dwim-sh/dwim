//! Linux, where the agent is not confined yet, and so is not run.

use std::{io, path::Path, process::Command};

use crate::sys::Writable;

/// Nothing here keeps a program from the network without saying so.
pub const NETWORK_HINT: &str = "";

/// Copies the directory `from` to `to`, sharing what the file system can.
pub fn clone_dir(from: &Path, to: &Path) -> io::Result<()> {
    let status = Command::new("cp")
        .args(["-a", "--reflink=auto", "--"])
        .args([from, to])
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other("the project could not be copied"))
    }
}

/// A command that runs `program` able to write only what `writable` has.
pub fn confined(_program: &Path, _writable: &Writable) -> io::Result<Command> {
    Err(io::Error::other(
        "the agent cannot be kept in its copy on this system yet",
    ))
}
