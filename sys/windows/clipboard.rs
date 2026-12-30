//! Putting text on the Windows clipboard.

use std::{io, process::Command};

use super::process;

/// Puts text on the clipboard as Unicode.
pub fn copy(text: &str) -> io::Result<()> {
    let mut command = Command::new("powershell.exe");
    command.args([
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "[Console]::InputEncoding = [System.Text.UTF8Encoding]::new(); Set-Clipboard -Value ([Console]::In.ReadToEnd())",
    ]);
    process::feed(command, text)
}
