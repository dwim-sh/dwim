//! `dwim-desktop serve` answers an app about a project, a message a line.
//! `dwim-desktop map DIR [SINCE]` prints the map of the project in `DIR`,
//! with what changed in it since the commit `SINCE`, as one message, and
//! `dwim-desktop themes` the colour themes. `dwim-desktop agent` is what
//! `serve` starts for a work.

mod setup;

use std::{
    env,
    error::Error,
    process::{Command, ExitCode, Stdio},
};

use dwim_desktop::{
    bridge::{self, Message},
    project::{self, Source},
    themes,
    work::{self, Work},
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let done = match args[..] {
        ["serve"] => serve(),
        ["setup"] => setup::run(),
        ["agent"] => work::agent::run(),
        ["map", dir] => map(dir, "HEAD"),
        ["map", dir, since] => map(dir, since),
        ["themes"] => themes(),
        _ => Err("usage: dwim-desktop serve | map DIR [SINCE] | themes | setup".into()),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn serve() -> Result<(), Box<dyn Error>> {
    if env::var_os("SHLVL").is_none() {
        use_shell_path();
    }
    bridge::serve(Work::place()?)
}

fn map(dir: &str, since: &str) -> Result<(), Box<dyn Error>> {
    let source = Source {
        dir: dir.into(),
        since: since.to_string(),
        ledger: None,
    };
    print(&Message::Map {
        work: None,
        map: &project::map(&source, None)?,
    })
}

fn themes() -> Result<(), Box<dyn Error>> {
    print(&Message::Themes {
        themes: &themes::all()?,
    })
}

fn print(message: &Message) -> Result<(), Box<dyn Error>> {
    println!("{}", message.line()?);
    Ok(())
}

/// Has the programs started from here, such as git's filters and what the
/// agent builds with, found where the user's shell finds them: an app that
/// was not started from a shell has only the system's.
fn use_shell_path() {
    let shell = env::var_os("SHELL").unwrap_or_else(|| "/bin/sh".into());
    let output = Command::new(shell)
        .args(["-ilc", "printf '\\n%s' \"PATH=$PATH\""])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    let Ok(output) = output else { return };
    let text = String::from_utf8_lossy(&output.stdout);
    if let Some(path) = text.lines().rev().find_map(|l| l.strip_prefix("PATH=")) {
        // SAFETY: nothing else has started a thread yet.
        unsafe { env::set_var("PATH", path) };
    }
}
