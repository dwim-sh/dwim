//! Child processes: sessions, process groups, and signals.

use std::{
    io::{self, Write},
    os::unix::process::{CommandExt, ExitStatusExt},
    path::Path,
    process::{Command, ExitStatus, Stdio},
    ptr,
    sync::{
        Once,
        atomic::{AtomicI32, Ordering},
    },
};

/// The process groups held, to be killed if this process is told to end:
/// a slot each, 0 when free, read by the signal handler.
static RUNNING: [AtomicI32; 32] = [const { AtomicI32::new(0) }; 32];

/// Installs the handler of [`ENDING`] once, when a group is first held.
static HANDLED: Once = Once::new();

/// The signals that tell this process to end, on which the groups held
/// are killed first.
const ENDING: [libc::c_int; 3] = [libc::SIGTERM, libc::SIGHUP, libc::SIGINT];

/// A process group held in a slot of [`RUNNING`] until this is dropped;
/// `None` when every slot was taken, and the group is not held.
pub struct Held(Option<usize>);

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(slot) = self.0 {
            RUNNING[slot].store(0, Ordering::SeqCst);
        }
    }
}

/// Holds the process group led by `pid`, so that if this process is told
/// to end by `SIGTERM`, `SIGHUP` or `SIGINT`, the group is killed before
/// it ends, rather than left running.
pub fn hold(pid: u32) -> Held {
    HANDLED.call_once(handle_ending);
    Held(RUNNING.iter().position(|slot| {
        slot.compare_exchange(0, pid as i32, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }))
}

/// Runs `command` with `text` as its input, its output discarded.
///
/// Returns once the text is written; the child is reaped on a background
/// thread.
pub fn feed(mut command: Command, text: &str) -> io::Result<()> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let written = child
        .stdin
        .take()
        .expect("a piped stdin")
        .write_all(text.as_bytes());
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    written
}

/// Starts a server in the background and waits for its launcher to exit.
pub fn start_detached(exe: &Path, args: &[String], log: Stdio) -> io::Result<()> {
    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg(r#"exec "$0" "$@" &"#)
        .arg(exe)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log);
    own_group(&mut command);
    if command.status()?.success() {
        Ok(())
    } else {
        Err(io::Error::other("the server launcher failed"))
    }
}

/// Returns the default shell for commands.
pub fn shell() -> std::path::PathBuf {
    "sh".into()
}

/// Builds a command for the selected shell.
pub fn shell_command(shell: &Path, command: &str) -> Command {
    let script = format!("(set -o pipefail) 2>/dev/null && set -o pipefail\n{command}");
    let mut process = Command::new(shell);
    process.args(["-c", &script]);
    process
}

/// Makes `command` call `setsid(2)` before exec, so the child leads a new
/// session and process group and has no controlling terminal.
pub fn own_session(command: &mut Command) {
    // SAFETY: setsid is async-signal-safe, and the closure does nothing
    // else between fork and exec but read errno.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

/// Makes `command` run in a new process group led by the child, so signals
/// sent to this process's group, such as Ctrl-C, do not reach it.
pub fn own_group(command: &mut Command) {
    command.process_group(0);
}

/// Sends `SIGKILL` to the process group led by `pid`.
pub fn kill_group(pid: u32) {
    // SAFETY: kill only sends a signal; a negative ID names a group.
    unsafe { libc::kill(-(pid as libc::pid_t), libc::SIGKILL) };
}

/// Returns whether the process group led by `pid` has a process left in
/// it, whether or not `pid` itself is one.
pub fn group_alive(pid: u32) -> bool {
    // SAFETY: signal 0 sends nothing; a negative ID names a group.
    unsafe { libc::kill(-(pid as libc::pid_t), 0) == 0 }
}

/// Returns whether a process with `pid` exists, including a zombie that
/// has not been reaped.
///
/// Probes with `kill(pid, 0)`, treating `EPERM` (another user's process)
/// as alive.
pub fn alive(pid: u32) -> bool {
    // SAFETY: signal 0 sends nothing; it only checks that `pid` exists.
    let refused = unsafe { libc::kill(pid as libc::pid_t, 0) } != 0;
    !refused || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Installs [`ended`] for each signal of [`ENDING`] that has no handler
/// of its own, to run once.
fn handle_ending() {
    for signal in ENDING {
        unsafe {
            let mut old: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(signal, ptr::null(), &mut old) != 0
                || old.sa_sigaction != libc::SIG_DFL
            {
                continue;
            }
            let mut new: libc::sigaction = std::mem::zeroed();
            new.sa_sigaction = ended as extern "C" fn(libc::c_int) as libc::sighandler_t;
            libc::sigemptyset(&mut new.sa_mask);
            new.sa_flags = libc::SA_RESETHAND;
            libc::sigaction(signal, &new, ptr::null_mut());
        }
    }
}

/// Kills every process group held, then ends this process by `signal`,
/// as it would have ended without the handler.
extern "C" fn ended(signal: libc::c_int) {
    for slot in &RUNNING {
        let pid = slot.load(Ordering::SeqCst);
        if pid > 0 {
            unsafe { libc::kill(-pid, libc::SIGKILL) };
        }
    }
    unsafe { libc::raise(signal) };
}

/// Returns the signal that terminated the process, if any.
pub fn signal(status: ExitStatus) -> Option<i32> {
    status.signal()
}

/// Returns the name of `signal`, for common termination signals.
pub fn signal_name(signal: i32) -> Option<&'static str> {
    Some(match signal {
        libc::SIGHUP => "SIGHUP",
        libc::SIGINT => "SIGINT",
        libc::SIGQUIT => "SIGQUIT",
        libc::SIGILL => "SIGILL",
        libc::SIGABRT => "SIGABRT",
        libc::SIGFPE => "SIGFPE",
        libc::SIGKILL => "SIGKILL",
        libc::SIGBUS => "SIGBUS",
        libc::SIGSEGV => "SIGSEGV",
        libc::SIGPIPE => "SIGPIPE",
        libc::SIGALRM => "SIGALRM",
        libc::SIGTERM => "SIGTERM",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader, Read},
        process::{self, Stdio},
        time::{Duration, Instant},
    };

    use super::*;
    use crate::sys::user;

    #[test]
    fn a_process_is_alive_until_it_is_reaped() {
        assert!(alive(process::id()));
        let mut child = Command::new("true").spawn().unwrap();
        let pid = child.id();
        child.wait().unwrap();
        assert!(!alive(pid));
    }

    #[test]
    fn killing_a_group_kills_what_its_leader_started() {
        // The `sleep` holds the pipe open, so the pipe ends when it does.
        let mut command = Command::new("sh");
        command
            .args(["-c", "sleep 60 & echo started; wait"])
            .stdout(Stdio::piped());
        own_session(&mut command);
        let mut child = command.spawn().unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        out.read_line(&mut line).unwrap();
        let started = Instant::now();
        kill_group(child.id());
        out.read_to_string(&mut line).unwrap();
        child.wait().unwrap();
        assert!(started.elapsed() < Duration::from_secs(30));
    }

    #[test]
    fn a_group_is_alive_while_what_its_leader_started_runs() {
        let leaves = |script: &str| {
            let mut command = Command::new("sh");
            command.args(["-c", script]);
            own_session(&mut command);
            let mut child = command.spawn().unwrap();
            child.wait().unwrap();
            child.id()
        };
        let pid = leaves("sleep 60 >/dev/null 2>&1 &");
        assert!(group_alive(pid));
        kill_group(pid);
        assert!(!group_alive(leaves("true")));
    }

    #[test]
    fn a_child_in_its_own_group_leaves_this_ones() {
        let mut command = Command::new("sleep");
        command.arg("60");
        own_group(&mut command);
        let mut child = command.spawn().unwrap();
        // SAFETY: getpgid only reads what the kernel records of a process,
        // and 0 names this one.
        let (group, ours) = unsafe { (libc::getpgid(child.id() as libc::pid_t), libc::getpgid(0)) };
        assert_eq!(
            group,
            child.id() as libc::pid_t,
            "the child leads its group"
        );
        assert_ne!(group, ours, "a signal to this group does not reach it");
        child.kill().unwrap();
        child.wait().unwrap();
    }

    #[test]
    fn a_held_group_is_killed_when_a_signal_ends_this_process() {
        let mut holder = Command::new(std::env::current_exe().unwrap());
        holder
            .args([
                "--exact",
                "sys::unix::process::tests::holds_a_group",
                "--ignored",
                "--nocapture",
            ])
            .env("DWIM_HOLD", "1")
            .stdout(Stdio::piped());
        let mut holder = holder.spawn().unwrap();
        let mut out = BufReader::new(holder.stdout.take().unwrap());
        let mut line = String::new();
        let pid = loop {
            line.clear();
            assert_ne!(out.read_line(&mut line).unwrap(), 0, "the holder ended");
            if let Some(pid) = line.trim().strip_prefix("held ") {
                break pid.parse::<u32>().unwrap();
            }
        };
        unsafe { libc::kill(holder.id() as libc::pid_t, libc::SIGTERM) };
        assert_eq!(signal(holder.wait().unwrap()), Some(libc::SIGTERM));
        let started = Instant::now();
        while alive(pid) && started.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(!alive(pid));
    }

    #[test]
    #[ignore = "run by a_held_group_is_killed_when_a_signal_ends_this_process"]
    fn holds_a_group() {
        if std::env::var_os("DWIM_HOLD").is_none() {
            return;
        }
        let mut command = Command::new("sleep");
        command.arg("60");
        own_session(&mut command);
        let mut child = command.spawn().unwrap();
        let _held = hold(child.id());
        println!("held {}", child.id());
        let _ = child.wait();
    }

    #[test]
    fn another_users_process_is_alive() {
        // Process 1 is root's, and is always there.
        if user::id() != 0 {
            assert!(alive(1));
        }
    }
}
