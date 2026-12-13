//! Putting text on the clipboard.

use std::{env, io, process::Command};

use crate::sys::unix::process;

/// Puts `text` on the clipboard with `wl-copy` under Wayland, or `xclip`
/// or `xsel` under X11, the first of them that is installed.
pub fn copy(text: &str) -> io::Result<()> {
    let mut commands: Vec<&[&str]> = Vec::new();
    if env::var_os("WAYLAND_DISPLAY").is_some() {
        commands.push(&["wl-copy"]);
    }
    if env::var_os("DISPLAY").is_some() {
        commands.push(&["xclip", "-selection", "clipboard"]);
        commands.push(&["xsel", "--clipboard", "--input"]);
    }
    let mut failed = io::Error::new(io::ErrorKind::NotFound, "no clipboard command");
    for words in commands {
        let mut command = Command::new(words[0]);
        command.args(&words[1..]);
        match process::feed(command, text) {
            Ok(()) => return Ok(()),
            Err(e) => failed = e,
        }
    }
    Err(failed)
}
