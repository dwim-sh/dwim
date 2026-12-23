//! Reaching the server: finding the one that is running, starting one
//! when none is, replacing one that is not as asked for, and stopping it.

use std::{
    env,
    fs::OpenOptions,
    path::PathBuf,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use crate::{
    model::{Device, Result},
    providers::{
        Provider,
        dwim::{Address, Client},
    },
    server::{
        self,
        protocol::{Status, Welcome},
    },
    sys,
};

/// The server a session asks for: the model it has, and how it runs it.
pub struct Options {
    /// The model's name.
    pub model: String,
    pub device: Device,
    /// Tokens of conversation to make room for in each session, or as
    /// many as fit.
    pub context: Option<usize>,
    /// Sessions to make room for at once, or the default.
    pub sessions: Option<usize>,
}

/// Longest a session waits for the server it started to listen, which it
/// does before loading the model.
const STARTING: Duration = Duration::from_secs(10);

/// Longest a session waits for a server it asked to go to exit, before it
/// starts another: two servers loading the model at once take more memory
/// than there is.
const RETIRING: Duration = Duration::from_secs(30);

/// Longest a shell that is exiting waits for its session to be gone from
/// the server, and then for the server it asked to go to exit: it is
/// someone at a terminal who waits.
const LEAVING: Duration = Duration::from_secs(1);

/// Longest a session goes on asking what answers at the server's address
/// who it is, before it takes it for something else: a server that is on
/// its way out takes a connection or two it never answers.
const STRANGE: Duration = Duration::from_secs(2);

/// How often a session looks again while it waits for a server.
const POLL: Duration = Duration::from_millis(50);

/// The server listening, as it says who it is, if one is.
pub fn running() -> Option<Welcome> {
    Address::local().hello().ok()
}

/// Stops the server `session` is on, if it has no other: asks it
/// to go, ends the session, and waits for the server to exit.
pub fn stop(session: &mut dyn Provider) -> Result<()> {
    let address = Address::local();
    let welcome = address.hello().map_err(|_| "no dwim server is running")?;
    if let Some(theirs) = foreign(&address, &welcome) {
        return Err(theirs.into());
    }
    let others = welcome.sessions.saturating_sub(1);
    if others > 0 {
        return Err(format!(
            "the dwim server has {others} other {}: quit {} first",
            plural(others, "session"),
            if others == 1 { "it" } else { "them" }
        )
        .into());
    }
    address.retire()?;
    session.close();
    if address.is_here() {
        wait_for_exit(welcome.pid, RETIRING);
    }
    Ok(())
}

/// What became of the server a shell left.
pub enum Left {
    /// It keeps running: another session is on it, or it has answered
    /// someone who is no session, or none is listening.
    Running,
    /// It was asked to go, and has exited.
    Stopped,
    /// It was asked to go, and exits once it is done with what it is on,
    /// such as loading the model.
    Stopping,
}

/// Stops the server if the session that has just ended was its last, as
/// a shell does on its way out: asks the server to go, and waits a moment
/// for it to exit. `before` is how many sessions the server had while that
/// one was still open, or opening. A server that another session is on is
/// left to it, and so is one the session is not gone from after a moment.
/// So is one that has answered a program that is no session of dwim's,
/// which may ask again, and one on another machine, which is not this
/// one's to stop.
pub fn stop_unused(before: usize) -> Result<Left> {
    let address = Address::local();
    if !address.is_here() || address.hello().is_err() {
        return Ok(Left::Running);
    }
    let deadline = Instant::now() + LEAVING;
    let welcome = loop {
        let welcome = address.hello()?;
        // The server hears of a session's end a moment after its client
        // hangs up.
        if welcome.sessions == 0 || welcome.sessions < before || Instant::now() >= deadline {
            break welcome;
        }
        thread::sleep(POLL);
    };
    if welcome.sessions > 0 || welcome.guests > 0 || foreign(&address, &welcome).is_some() {
        return Ok(Left::Running);
    }
    address.retire()?;
    wait_for_exit(welcome.pid, LEAVING);
    Ok(if sys::process::alive(welcome.pid) {
        Left::Stopping
    } else {
        Left::Stopped
    })
}

/// Whether `welcome` is from a server of this build of dwim.
pub fn same_build(welcome: &Welcome) -> bool {
    welcome.build == server::build()
}

/// Finds the server, starting or replacing it as needed, and opens a
/// session sampled at `temperature` (or the model's default) with
/// `speculate` draft tokens, reporting progress to `on_status`.
pub fn open(
    options: &Options,
    temperature: Option<f32>,
    speculate: usize,
    on_status: &mut impl FnMut(Status),
) -> Result<Client> {
    let address = connect(options, on_status)?;
    on_status(Status::Opening);
    // A session that opens once the model is loaded, or part way
    // through, is told of the device and the size afterwards instead.
    let (mut device_told, mut size_told) = (false, false);
    let client = address.open(temperature, speculate, |status| {
        match status {
            Status::Device(_) => device_told = true,
            Status::Sized(_) => size_told = true,
            _ => {}
        }
        on_status(status)
    })?;
    if !device_told {
        on_status(Status::Device(client.device().to_string()));
    }
    if !size_told {
        on_status(Status::Sized(client.size()));
    }
    Ok(client)
}

/// Finds the server, starting one when none is listening, which a
/// session does only on its own machine. A server from another build, or
/// with the model on another device or with another context than asked
/// for, is asked to go and replaced if it has no sessions; with sessions,
/// it is an error, since two servers would not fit in memory.
pub fn connect(options: &Options, on_status: &mut impl FnMut(Status)) -> Result<Address> {
    let address = Address::local();
    let mut started: Option<Instant> = None;
    let mut strange: Option<Instant> = None;
    loop {
        let welcome = address.hello();
        if let Ok(welcome) = &welcome
            && let Some(theirs) = foreign(&address, welcome)
        {
            return Err(theirs.into());
        }
        match welcome {
            Ok(welcome) => match difference(&welcome, options) {
                None => return Ok(address),
                Some(difference) if welcome.sessions > 0 => {
                    return Err(format!(
                        "the dwim server {difference}, and has {} other {}: quit {} first, or run with the same options",
                        welcome.sessions,
                        plural(welcome.sessions, "session"),
                        if welcome.sessions == 1 { "it" } else { "them" }
                    )
                    .into());
                }
                Some(difference) if !address.is_here() => {
                    return Err(format!("the dwim server at {} {difference}", address.at()).into());
                }
                Some(_) => {
                    on_status(Status::Restarting);
                    address.retire()?;
                    wait_for_exit(welcome.pid, RETIRING);
                    started = None;
                    strange = None;
                }
            },
            Err(_) if address.answers() => {
                if strange.get_or_insert_with(Instant::now).elapsed() > STRANGE {
                    return Err(format!(
                        "what answers at {} is not a dwim server: set DWIM_SERVER to an address that is free",
                        address.at()
                    )
                    .into());
                }
                thread::sleep(POLL);
                continue;
            }
            Err(_) if !address.is_here() => {
                return Err(format!("no dwim server answers at {}", address.at()).into());
            }
            Err(_) => strange = None,
        }
        match started {
            None => {
                spawn(options)?;
                on_status(Status::Starting);
                started = Some(Instant::now());
            }
            Some(since) if since.elapsed() > STARTING => {
                return Err(format!(
                    "the dwim server did not start listening at {}: see {}",
                    address.at(),
                    log_path().map_or("its log".to_string(), |path| path.display().to_string())
                )
                .into());
            }
            Some(_) => {}
        }
        thread::sleep(POLL);
    }
}

/// What is wrong with the server at `address`, which says it is `welcome`,
/// if its process is another user's: two users of one machine look for
/// their servers at the same address unless told otherwise, and a
/// session's conversation and its tools are not for another's server.
/// This tells of a server met by mistake, not of one that lies about its
/// process.
fn foreign(address: &Address, welcome: &Welcome) -> Option<String> {
    (address.is_here() && sys::process::foreign(welcome.pid)).then(|| {
        format!(
            "the dwim server at {} is another user's: set DWIM_SERVER to an address of your own, such as 127.0.0.1:{}",
            address.at(),
            server::PORT + 1
        )
    })
}

/// How the server differs from what `options` ask for, if it does.
fn difference(welcome: &Welcome, options: &Options) -> Option<String> {
    if welcome.build != server::build() {
        return Some("is from another build of dwim".to_string());
    }
    if welcome.model != options.model {
        return Some(format!("runs {}, not {}", welcome.model, options.model));
    }
    if welcome.device != options.device.to_string() {
        return Some(format!(
            "runs the model on the {}, not the {}",
            welcome.device.to_uppercase(),
            options.device.to_string().to_uppercase()
        ));
    }
    if let Some(sessions) = options.sessions
        && welcome.room != sessions
    {
        return Some(format!(
            "has room for {} {}, not {sessions}",
            welcome.room,
            plural(welcome.room, "session")
        ));
    }
    if let Some(context) = options.context
        && welcome.context != Some(context)
    {
        return Some(match welcome.context {
            Some(theirs) => format!("has a context of {theirs} tokens, not {context}"),
            None => format!("was not asked for a context of {context} tokens"),
        });
    }
    None
}

fn plural(n: usize, word: &str) -> String {
    if n == 1 {
        word.to_string()
    } else {
        format!("{word}s")
    }
}

/// Waits for the process `pid` to exit, for `longest` at most.
fn wait_for_exit(pid: u32, longest: Duration) {
    let deadline = Instant::now() + longest;
    while sys::process::alive(pid) && Instant::now() < deadline {
        thread::sleep(POLL);
    }
}

/// Starts the server as `options` have it, detached: in its own process
/// group, with no terminal, and with its standard error appended to its
/// log. The shell puts it in the background, so that it is not this
/// process's child to wait for.
fn spawn(options: &Options) -> Result<()> {
    let exe = env::current_exe()?;
    let mut args = vec![
        "--serve".to_string(),
        "--model".to_string(),
        options.model.clone(),
        "--device".to_string(),
        options.device.to_string(),
    ];
    if let Some(context) = options.context {
        args.push("--context".to_string());
        args.push(context.to_string());
    }
    if let Some(sessions) = options.sessions {
        args.push("--sessions".to_string());
        args.push(sessions.to_string());
    }
    let log = match log_path() {
        Some(path) => {
            if let Some(dir) = path.parent() {
                let _ = sys::fs::create_private_dir(dir);
            }
            OpenOptions::new()
                .append(true)
                .create(true)
                .open(&path)
                .map_or(Stdio::null(), Stdio::from)
        }
        None => Stdio::null(),
    };
    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg(r#"exec "$0" "$@" &"#)
        .arg(exe)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log);
    sys::process::own_group(&mut command);
    let status = command
        .status()
        .map_err(|e| format!("cannot start the dwim server: {e}"))?;
    if !status.success() {
        return Err("cannot start the dwim server".into());
    }
    Ok(())
}

/// Where the server's log is: in the user's state directory
/// (`~/.local/state`, or on macOS, where there is none, `~/Library/Application
/// Support`).
pub fn log_path() -> Option<PathBuf> {
    Some(sys::dirs::state()?.join("dwim").join("server.log"))
}
