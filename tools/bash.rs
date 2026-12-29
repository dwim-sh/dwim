//! The `bash` tool: runs a shell command, in the working directory or one
//! the call names, for at most a timeout, and gives the model what it
//! printed as a preview, its standard output apart from its standard
//! error, with a line of how it ended that is always there. A command
//! still running at its timeout goes on as a job, which the `job` tool
//! waits for, shows, or stops, so that a test that hangs or a server that
//! was never going to end does not hold the session, and a long build is
//! not lost for having run past it. A job is stopped, with what it
//! started, when the tool is dropped, or when this process is told to
//! end. A stream
//! that outgrows its preview is shown by its start and its end, and is
//! kept whole in a file of the tool's own, which the result names along
//! with the line to `read` it from, so the model can get the rest with
//! that tool instead of running the command again. A pipeline ends with
//! the status of its last command to fail, not of its last command: the
//! model pipes builds and tests through `head` and `tail` to keep their
//! output short, and with the shell's own rule every one of them ended
//! with `head`'s zero, so a failed build read as a success to the model
//! and to the harness alike.
//!
//! A command is over when its shell exits, not when its output ends. What
//! it leaves running in the background, as `server &` does, still has the
//! pipes open, and a call that waited for them to close was held until the
//! timeout, which then read as the command's own. What is left running
//! runs on, as `&` asks, and what it prints goes on being kept in the files
//! the result names, along with the `kill` that stops it. It is stopped
//! when the tool is dropped: with no one left to read what it prints, it
//! could not go on printing. What has sent its output elsewhere is not the
//! tool's to stop.
//!
//! A command that is running can be stopped: what is told of its progress
//! can answer that the turn is over, and the command is killed, with what
//! it started. Without that an interrupted turn waited for the command to
//! end, a server or a test that hangs for all of its timeout, and a dwim
//! that was quit in the meantime left the command running behind it.
//!
//! A command runs with no terminal: in a session of its own, with the
//! variables set that tell git and the programs it runs to do without an
//! editor, a pager, or a prompt. Without them, `git commit --amend` with a
//! trailer and no `--no-edit` opened `vi` on the terminal the user was
//! looking at dwim in, and the session sat at "Reading…" until the user
//! went looking for why, as a program that asks on the terminal, such as
//! `less`, `sudo`, or `ssh` at a new host, would too. With no terminal to
//! ask on, they fail, and the model sees the error.
//!
//! A command that would take away for good the changes the model has made
//! to the project's tracked files is not run: a checkout or restore of
//! files, a hard reset, a clean. `git stash` is run, since it keeps the
//! changes and is how the model finds out whether a test failed before
//! them: of 28 commands refused over a run of SWE-bench Verified Mini, 22
//! were a stash with its pop and 6 a checkout tried once the stash was
//! refused. While changes stashed in the session are still in the stash,
//! the result of every command says so: on SWE-bench's django-11797 the
//! model made the fix, ran `git stash` to see its new test fail without
//! it, and the run ended with nothing changed.

use std::{
    collections::VecDeque,
    env,
    fs::{self, File},
    io::{self, ErrorKind, Read, Seek, SeekFrom, Write},
    ops::ControlFlow,
    path::{Path, PathBuf},
    process::{self, Command, ExitStatus, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use serde_json::Value;

use crate::{
    sys,
    tools::{Parameter, Signature, Tool, Tools, cut, optional_number, plural, required, string},
};

pub const NAME: &str = "bash";

/// The environment every command runs with, over the user's: no editor,
/// since there is no one to type into one, so that `git commit --amend`,
/// `git rebase` and the like take the message they are given; no pager,
/// so that `git log` and `git diff` print and end; and no prompt for a
/// password or a passphrase, which could only hang.
pub const ENVIRONMENT: &[(&str, &str)] = &[
    ("GIT_EDITOR", "true"),
    ("EDITOR", "true"),
    ("VISUAL", "true"),
    ("GIT_PAGER", "cat"),
    ("PAGER", "cat"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("GIT_SEQUENCE_EDITOR", "true"),
];

pub const TOOL: Tool = Tool {
    name: NAME,
    signature,
    changes: true,
    describe,
    run,
};

fn signature() -> Signature {
    Signature {
        description: "Run a shell command in the working directory and return what it printed and its exit code (a pipeline's is that of its last command to fail). Long output is cut to its start and end, and kept whole in a file the result names for `read`. A command still running at its timeout goes on in the background as a job, which the job tool waits for, shows, or stops. What it leaves running in the background runs on, and what that prints is kept in files the result names.".to_string(),
        parameters: vec![
            Parameter::string("command", "The command to run."),
            Parameter::integer(
                "timeout",
                format!(
                    "Seconds to wait for the command before it goes on as a job (default {TIMEOUT}, at most {LONGEST}; 0 for the most). Give a long build or test run more."
                ),
            )
            .optional(),
            Parameter::string(
                "workdir",
                "The directory to run it in (default: the working directory).",
            )
            .optional(),
        ],
    }
}

/// How a call reads on screen: the command.
fn describe(arguments: &Value) -> Option<String> {
    string(arguments, "command").map(str::to_string)
}

fn run(tools: &mut Tools, arguments: &Value) -> Result<String, String> {
    tools.bash.run(&tools.dir, arguments)
}

/// The command a call of `tool` runs, if the tool is this one.
pub fn command<'a>(tool: &Tool, arguments: &'a Value) -> Option<&'a str> {
    (tool.name == NAME)
        .then(|| string(arguments, "command"))
        .flatten()
}

/// Whether the command whose result is `text` ran to the end and
/// succeeded: its last line says it exited with zero.
pub fn succeeded(text: &str) -> bool {
    text.ends_with("[exit code 0]")
}

/// Seconds a command may run unless the call says otherwise: long enough
/// for a build or a test run, short enough that a command that hangs, or
/// a server that was never going to end, does not hold the session long.
pub const TIMEOUT: u64 = 300;

/// Most seconds a call may give a command, or a job call may wait.
pub const LONGEST: u64 = 1800;

/// Seconds a job call waits for the job to end unless it says otherwise.
pub const JOB_WAIT: u64 = 60;

/// How long a job that was stopped is waited for to end.
const STOPPING: Duration = Duration::from_secs(5);

/// Most characters of a job's command shown on the board of jobs.
const JOB_COMMAND: usize = 60;

/// How long after the shell has exited the pipes may stay open before
/// what the command left running in its process group is taken to have
/// them.
const GRACE: Duration = Duration::from_millis(500);

/// How long they may with nothing left running in the group. The readers
/// may only be catching up on what the command printed, so they get
/// longer before something outside the group is taken to have the pipes.
const CAUGHT_UP: Duration = Duration::from_secs(5);

/// What the model is told for a command that would take away changes it
/// has made to the project's tracked files.
const DISCARDS: &str = "not run: this would take away for good the changes you have made to the project's files (git checkout or restore of files, reset --hard, or clean), and those changes are the work. To run the code without your changes, run git stash, then what you want, then git stash pop, which puts them back. git diff shows your changes.";

/// How a command ended that was killed because the turn was interrupted.
const INTERRUPTED: &str = "[killed: the turn was interrupted]";

/// What the result of a command says while changes stashed in the session
/// are still in the stash.
const STASHED: &str =
    "[your changes are in git's stash, not in the files: run git stash pop to put them back]";

/// Most of one stream of a command's output that goes back to the model as
/// it is, so that a chatty command can't fill the context window. A longer
/// stream is shown by its first and last [`HALF`] bytes, cut at line ends
/// where it can be, and kept whole on disk for the model to read from. A
/// test run or a diff of a few hundred lines comes whole: a preview of a
/// couple of thousand bytes had the model read the file of nearly every
/// build and test, a round trip each.
const PREVIEW: usize = 32 << 10;

/// How much of each end of a stream too long for its preview is shown.
const HALF: usize = PREVIEW / 2;

/// How often a running command's progress is reported, whether or not it
/// has printed more, which is how soon it is stopped when the answer is to
/// stop it.
const PROGRESS: Duration = Duration::from_millis(100);

/// The longest line of progress reported, in bytes: its end, which is
/// where a long line says what it is at.
const PROGRESS_LINE: usize = 512;

/// Most of one stream that is kept on disk. What a command prints past that
/// is discarded, and the model is told how much.
const RETAINED: u64 = 4 << 20;

/// The `bash` tool, and where it keeps a command's output when there is
/// more of it than the model is shown: a directory of this process's own
/// under the system's temporary directory, readable by this user alone,
/// with a file per stream of each command that outgrew its preview, named
/// by the command's number, as `3.stdout`. The directory is made when
/// first needed and removed when the tool is dropped. A process that ends
/// without dropping it, as the shell does while the model is busy, leaves
/// the directory behind, and the next to start removes what earlier
/// processes that are no longer running left. What commands left running
/// in the background with their output open is stopped when the tool is
/// dropped too.
pub struct Bash {
    /// The program commands run through, as `shell -c command`: `sh`,
    /// unless another is set.
    shell: PathBuf,
    outputs: PathBuf,
    /// Commands run so far; the next one's files are named by the count.
    calls: usize,
    /// Most bytes of a stream kept in its file.
    retain: u64,
    /// How many entries git's stash had before the first command that
    /// named it, once one has.
    stashes: Option<usize>,
    /// What commands left running in the background, and is running yet.
    left: Vec<Left>,
    /// The commands that went on as jobs, job 1 first.
    jobs: Vec<Job>,
}

/// A command still running at its timeout, which goes on as a job: its
/// streams go on being read into their files, from which the job tool
/// shows the model what it printed since it last looked.
struct Job {
    command: String,
    /// The command's process, which leads its process group.
    pid: u32,
    started: Instant,
    streams: [Arc<Mutex<Stream>>; 2],
    progress: Arc<Mutex<Live>>,
    /// Bytes of each stream the model has been shown.
    shown: [u64; 2],
    /// How it ended, once it has.
    status: Arc<Mutex<Option<String>>>,
    exited: Arc<Mutex<Option<Instant>>>,
    /// Whether the model has been told it ended.
    told: bool,
    /// Whether the plan has been told how it ended.
    recorded: bool,
    /// Its group held to be killed if this process is told to end.
    held: Option<sys::process::Held>,
}

/// Tells apart the output directories of the tools of one process.
static OUTPUT_DIRS: AtomicUsize = AtomicUsize::new(0);

/// What is told what a running command has printed so far, every
/// [`PROGRESS`] while it runs, and stops the command by breaking.
pub type OnProgress<'a> = &'a mut dyn FnMut(&Progress) -> ControlFlow<()>;

/// What a running command has printed so far, as it runs: the last line
/// it printed, a short tail from both streams, and how many lines and
/// bytes it has printed in all.
#[derive(Clone, Debug, PartialEq)]
pub struct Progress {
    /// The last line printed, without its ending, or what there is of it
    /// yet; empty while the command has printed nothing.
    pub line: String,
    /// Whether that line came from standard error.
    pub stderr: bool,
    /// How many lines the command has printed, on both streams.
    pub lines: u64,
    /// How many bytes.
    pub bytes: u64,
    /// Recent output from both streams, in the order it was received.
    pub tail: Vec<ProgressLine>,
    /// Output received since the preceding report, up to the retention cap.
    pub output: Vec<Output>,
}

/// Bytes from one pipe, before decoding or terminal escape filtering.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub stderr: bool,
    pub bytes: Vec<u8>,
}

/// A line of live command output, including a line still being written.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgressLine {
    pub text: String,
    pub stderr: bool,
    number: u64,
}

const PROGRESS_LINES: usize = 5;

impl Default for Bash {
    fn default() -> Self {
        let tmp = env::temp_dir();
        sweep(&tmp);
        let n = OUTPUT_DIRS.fetch_add(1, Ordering::Relaxed);
        Self {
            shell: sys::process::shell(),
            outputs: tmp.join(format!("dwim-{}-{n}", process::id())),
            calls: 0,
            retain: RETAINED,
            stashes: None,
            left: Vec::new(),
            jobs: Vec::new(),
        }
    }
}

impl Bash {
    /// Runs commands through `shell`, as `shell -c command`, instead of
    /// `sh`: a script that runs them somewhere else, such as in a container
    /// that has what the project needs installed.
    pub fn set_shell(&mut self, shell: PathBuf) {
        self.shell = shell;
    }

    /// The file for the `stream` of the command being run.
    fn file(&self, stream: &str) -> PathBuf {
        self.outputs.join(format!("{}.{stream}", self.calls))
    }

    /// Runs the command in `arguments` in `dir`, or in the directory the
    /// call names, returning what the model should see; not one that would
    /// discard the model's changes to the project at `dir`.
    fn run(&mut self, dir: &Path, arguments: &Value) -> Result<String, String> {
        self.run_with(dir, arguments, None)
    }

    /// The same, telling `on_progress` what the command has printed so
    /// far, every [`PROGRESS`] while it runs, and killing the command, with
    /// what it started, when `on_progress` breaks. A command still running
    /// at its timeout goes on as a job.
    pub fn run_with(
        &mut self,
        dir: &Path,
        arguments: &Value,
        on_progress: Option<OnProgress>,
    ) -> Result<String, String> {
        let command = required(arguments, NAME, "command")?;
        let timeout = match optional_number(arguments, "timeout", "a number of seconds")? {
            None => Duration::from_secs(TIMEOUT),
            Some(0) => Duration::from_secs(LONGEST),
            Some(seconds) => Duration::from_secs(seconds.min(LONGEST)),
        };
        let workdir = string(arguments, "workdir").map(|workdir| dir.join(workdir));
        if let Some(dir) = &workdir
            && !dir.is_dir()
        {
            return Err(format!("workdir {} is not a directory", dir.display()));
        }
        if discards(command, dir) && changed(dir) {
            return Err(DISCARDS.to_string());
        }
        if self.stashes.is_none() && command.contains("stash") {
            self.stashes = Some(stashes(dir));
        }
        self.calls += 1;
        self.left.retain(Left::running);
        let mut shell = sys::process::shell_command(&self.shell, command);
        shell
            .envs(ENVIRONMENT.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .current_dir(workdir.as_deref().unwrap_or(dir));
        // In a session of its own, which is a process group of its own
        // with the command's ID, so that the timeout ends what the
        // command started along with it, and with no controlling
        // terminal, so that nothing it runs can open the user's.
        sys::process::own_session(&mut shell);
        let started = Instant::now();
        let mut child = shell
            .spawn()
            .map_err(|e| format!("could not run {}: {e}", self.shell.display()))?;
        let pid = child.id();
        let held = sys::process::hold(pid);
        let (out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
        let stdout = Arc::new(Mutex::new(Stream::new("stdout", self)));
        let stderr = Arc::new(Mutex::new(Stream::new("stderr", self)));
        // Each pipe is read on its own thread, so that neither fills up and
        // blocks the command while the other is being read, and tells this
        // one what it has printed so far; a third waits for the shell, and
        // says how it ended. This one kills the command's process group
        // when told to stop, which closes the pipes too. None of them is
        // of the call: they go on with what the command left running, or
        // with a job, after the call has returned.
        let (event, events) = mpsc::channel::<Event>();
        let progress = Arc::new(Mutex::new(Live::default()));
        read(stdout.clone(), out, event.clone(), progress.clone());
        read(stderr.clone(), err, event.clone(), progress.clone());
        let status = Arc::new(Mutex::new(None::<String>));
        let exited = Arc::new(Mutex::new(None::<Instant>));
        {
            let (status, exited) = (status.clone(), exited.clone());
            let shell = self.shell.display().to_string();
            thread::spawn(move || {
                let ended = match child.wait() {
                    Ok(status) => ended(status),
                    Err(e) => format!("[error: could not wait for {shell}: {e}]"),
                };
                *status.lock().unwrap() = Some(ended);
                *exited.lock().unwrap() = Some(Instant::now());
                let _ = event.send(Event::Exited);
            });
        }
        let (left, interrupted) = match relay(&events, &progress, pid, timeout, on_progress) {
            Relayed::TimedOut => {
                let streams = [stdout, stderr];
                let shown = streams.each_ref().map(|stream| {
                    let mut stream = stream.lock().unwrap();
                    stream.follow();
                    stream.total
                });
                let job = Job {
                    command: command.to_string(),
                    pid,
                    started,
                    streams,
                    progress,
                    shown,
                    status,
                    exited,
                    told: false,
                    recorded: false,
                    held: Some(held),
                };
                return Ok(self.detach(job, timeout));
            }
            Relayed::Over { left, interrupted } => (left, interrupted),
        };
        drop(held);
        let mut status = match interrupted {
            true => INTERRUPTED.to_string(),
            false => status.lock().unwrap().take().unwrap_or_default(),
        };
        if left {
            // What has the pipes is of the command's process group, which
            // is how it can be stopped, unless it left the group too.
            let group = sys::process::group_alive(pid).then_some(pid);
            let (mut out, mut err) = (stdout.lock().unwrap(), stderr.lock().unwrap());
            out.follow();
            err.follow();
            status = format!("{}\n{status}", left_running(group, &out, &err));
            if let Some(group) = group {
                self.left.push(Left {
                    group,
                    streams: [stdout.clone(), stderr.clone()],
                });
            }
        }
        let status = match self.stashes {
            Some(before) if stashes(dir) > before => format!("{STASHED}\n{status}"),
            _ => status,
        };
        let status = self.board(None, status);
        let (stdout, stderr) = (stdout.lock().unwrap(), stderr.lock().unwrap());
        Ok(report(&stdout, &stderr, &status))
    }

    /// Makes `job`, a command still running at `timeout`, a job, and says
    /// so with what it has printed so far.
    fn detach(&mut self, job: Job, timeout: Duration) -> String {
        let id = self.jobs.len() + 1;
        let status = format!(
            "[still running after {} s, the timeout, so it goes on as job {id}: call job with id {id} to wait for it and see what it prints from now on, or to stop it. A job is stopped when you finish: to leave a server running after that, start it in the background with nohup and &]",
            timeout.as_secs()
        );
        let status = self.board(None, status);
        let text = {
            let (stdout, stderr) = (
                job.streams[0].lock().unwrap(),
                job.streams[1].lock().unwrap(),
            );
            report(&stdout, &stderr, &status)
        };
        self.jobs.push(job);
        text
    }

    /// How many commands have gone on as jobs so far.
    pub fn job_count(&self) -> usize {
        self.jobs.len()
    }

    /// The command of job `id`, and whether it exited with zero, the first
    /// time this is asked after it has ended.
    pub fn ended_job(&mut self, id: u64) -> Option<(String, bool)> {
        let job = self.jobs.get_mut((id as usize).checked_sub(1)?)?;
        let status = job.status.lock().unwrap().clone()?;
        if job.recorded {
            return None;
        }
        job.recorded = true;
        Some((job.command.clone(), status == "[exit code 0]"))
    }

    /// Waits up to `wait` for job `id` to end, or stops it, and says what
    /// it printed since the model last looked and how it ended, if it has,
    /// with the board of the other jobs.
    pub fn job(&mut self, id: u64, wait: Duration, stop: bool) -> Result<String, String> {
        self.job_with(id, wait, stop, None)
    }

    /// Waits for a job while reporting its live output, and stops it and
    /// what it started if `on_progress` breaks.
    pub fn job_with(
        &mut self,
        id: u64,
        wait: Duration,
        stop: bool,
        mut on_progress: Option<OnProgress>,
    ) -> Result<String, String> {
        let count = self.jobs.len();
        let job = (id as usize)
            .checked_sub(1)
            .and_then(|at| self.jobs.get_mut(at))
            .ok_or_else(|| match count {
                0 => format!("there is no job {id}: there are no jobs"),
                _ => format!("there is no job {id}: the jobs are 1 to {count}"),
            })?;
        if stop && !job.ended() {
            sys::process::kill_group(job.pid);
        }
        let mut until = Instant::now() + if stop { STOPPING } else { wait };
        let mut interrupted = false;
        while !job.ended() && Instant::now() < until {
            if !interrupted && let Some(sink) = on_progress.as_mut() {
                let progress = job.progress.lock().unwrap().snapshot();
                if sink(&progress).is_break() {
                    interrupted = true;
                    until = Instant::now() + STOPPING;
                }
            }
            if interrupted {
                sys::process::kill_group(job.pid);
            }
            thread::sleep(PROGRESS);
        }
        let ended = job.ended();
        if ended {
            job.held = None;
            thread::sleep(PROGRESS);
        }
        if let Some(sink) = on_progress.as_mut() {
            let _ = sink(&job.progress.lock().unwrap().snapshot());
        }
        let printed = job.since();
        job.told |= ended;
        let seconds = job.started.elapsed().as_secs();
        let status = match job.status.lock().unwrap().clone() {
            Some(status) => {
                let status = if interrupted { INTERRUPTED } else { &status };
                let seconds = job
                    .exited
                    .lock()
                    .unwrap()
                    .map_or(seconds, |at| (at - job.started).as_secs());
                format!("[job {id} ended, {seconds} s after it started]\n{status}")
            }
            None => format!("[job {id} is still running, {seconds} s after it started]"),
        };
        let status = self.board(Some(id as usize), status);
        Ok(match printed.is_empty() {
            true => status,
            false => format!("{printed}\n{status}"),
        })
    }

    /// `status` headed by a line for each job other than `except` that is
    /// running, or has ended since the model was last told of it.
    fn board(&mut self, except: Option<usize>, status: String) -> String {
        let mut lines = Vec::new();
        for (at, job) in self.jobs.iter_mut().enumerate() {
            let id = at + 1;
            if Some(id) == except {
                continue;
            }
            if !job.ended() {
                let mut command = job.command.replace('\n', "; ");
                cut(&mut command, JOB_COMMAND);
                lines.push(format!(
                    "[job {id} is running: {command}, {} s]",
                    job.started.elapsed().as_secs()
                ));
            } else if !job.told {
                job.told = true;
                job.held = None;
                lines.push(format!(
                    "[job {id} has ended: call job with id {id} for how, and what it printed]"
                ));
            }
        }
        match lines.is_empty() {
            true => status,
            false => format!("{}\n{status}", lines.join("\n")),
        }
    }
}

impl Job {
    /// Whether the job's command has ended.
    fn ended(&self) -> bool {
        self.status.lock().unwrap().is_some()
    }

    /// What the job printed since the model last looked, at most the last
    /// [`HALF`] bytes of each stream, with standard error after a
    /// `[stderr]` line and a note of what was left out.
    fn since(&mut self) -> String {
        let mut parts = Vec::new();
        for (at, stream) in self.streams.iter().enumerate() {
            let stream = stream.lock().unwrap();
            let end = stream.kept;
            let from = self.shown[at].max(end.saturating_sub(HALF as u64));
            let mut text = String::new();
            if from > self.shown[at] {
                text.push_str(&format!(
                    "[… {} bytes not shown; whole in {} …]\n",
                    from - self.shown[at],
                    stream.path.display()
                ));
            }
            let mut bytes = Vec::new();
            if end > from
                && let Ok(mut file) = File::open(&stream.path)
                && file.seek(SeekFrom::Start(from)).is_ok()
            {
                let _ = file.take(end - from).read_to_end(&mut bytes);
            }
            self.shown[at] = self.shown[at].max(end);
            let start = match from > 0 {
                true => char_start(&bytes),
                false => 0,
            };
            text.push_str(String::from_utf8_lossy(&bytes[start..]).trim_end());
            if stream.total > stream.kept && end == stream.retain {
                text.push_str(&format!(
                    "\n[the {} bytes printed past the first {} were discarded]",
                    stream.total - stream.kept,
                    stream.retain
                ));
            }
            if let Some(error) = &stream.error {
                text.push_str(&format!("\n[{error}]"));
            }
            let text = text.trim().to_string();
            if !text.is_empty() {
                parts.push(match at {
                    0 => text,
                    _ => format!("[stderr]\n{text}"),
                });
            }
        }
        parts.join("\n")
    }
}

impl Drop for Bash {
    fn drop(&mut self) {
        for job in &self.jobs {
            if !job.ended() {
                sys::process::kill_group(job.pid);
            }
        }
        // More than once, for a moment, while any of it still has a pipe
        // open: a process forked while its group was being killed is not
        // killed with it.
        for _ in 0..10 {
            let running: Vec<&Left> = self.left.iter().filter(|left| left.running()).collect();
            if running.is_empty() {
                break;
            }
            for left in running {
                sys::process::kill_group(left.group);
            }
            thread::sleep(Duration::from_millis(10));
        }
        let _ = fs::remove_dir_all(&self.outputs);
    }
}

/// What a command left running in the background with its output open:
/// its process group, and the streams it is still read into.
struct Left {
    group: u32,
    streams: [Arc<Mutex<Stream>>; 2],
}

impl Left {
    /// Whether it still has a pipe open: the thread that reads a pipe
    /// holds the pipe's stream until the pipe ends.
    fn running(&self) -> bool {
        self.streams
            .iter()
            .any(|stream| Arc::strong_count(stream) > 1)
    }
}

/// The line before the status of a command that left something running in
/// the background with its output open: where what it prints is kept, and
/// what stops it, if it is still of the process group `group`.
fn left_running(group: Option<u32>, stdout: &Stream, stderr: &Stream) -> String {
    let stop = group
        .map(|group| match cfg!(windows) {
            true => format!(", and taskkill /PID {group} /T /F stops it"),
            false => format!(", and kill -- -{group} stops it"),
        })
        .unwrap_or_default();
    format!(
        "[the command left something running in the background: what it prints is kept in {} and {}{stop}]",
        stdout.path.display(),
        stderr.path.display()
    )
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;

    #[test]
    fn runs_powershell_and_reports_failure() {
        let mut bash = Bash::default();
        let run = |bash: &mut Bash, command: &str| {
            crate::tools::shown(
                bash.run(Path::new("."), &serde_json::json!({ "command": command })),
            )
        };
        assert!(run(&mut bash, "Write-Output 'hello'").contains("hello\n[exit code 0]"));
        assert!(run(&mut bash, "exit 7").ends_with("[exit code 7]"));
        assert!(run(&mut bash, "cmd /c exit 9").ends_with("[exit code 9]"));
    }
}

/// Whether a shell command would take away for good changes to the files
/// of the git work tree at `dir`: `git checkout` of files, named with
/// `--`, as `.`, or by a path that is there, or forced, `git restore` of
/// files, `git reset --hard`, or `git clean` with force, in any of the
/// commands it chains.
fn discards(command: &str, dir: &Path) -> bool {
    command.split(['\n', ';', '&', '|', '(', ')']).any(|part| {
        let words: Vec<&str> = part.split_whitespace().collect();
        let Some(at) = words.iter().position(|word| *word == "git") else {
            return false;
        };
        // The subcommand, past git's own options and their values.
        let mut rest = words[at + 1..].iter().copied();
        let subcommand = loop {
            match rest.next() {
                Some("-C" | "-c" | "--git-dir" | "--work-tree") => {
                    rest.next();
                }
                Some(word) if word.starts_with('-') => {}
                other => break other,
            }
        };
        let args: Vec<&str> = rest.collect();
        match subcommand {
            Some("checkout") => args.iter().any(|arg| {
                ["--", ".", "-f", "--force"].contains(arg)
                    || !arg.starts_with('-') && dir.join(arg).exists()
            }),
            Some("restore") => {
                !args.contains(&"--staged")
                    || args.iter().any(|arg| ["--worktree", "-W"].contains(arg))
            }
            Some("reset") => args.contains(&"--hard"),
            Some("clean") => args.iter().any(|arg| {
                arg.starts_with('-') && !arg.starts_with("--") && arg.contains('f')
                    || *arg == "--force"
            }),
            _ => false,
        }
    })
}

/// Whether the git work tree at `dir` has changes to its tracked files; not
/// if it is not one.
fn changed(dir: &Path) -> bool {
    Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .current_dir(dir)
        .output()
        .is_ok_and(|output| output.status.success() && !output.stdout.is_empty())
}

/// How many entries the stash of the git work tree at `dir` has; none if
/// it is not one.
fn stashes(dir: &Path) -> usize {
    Command::new("git")
        .args(["stash", "list"])
        .current_dir(dir)
        .output()
        .map_or(0, |output| {
            output
                .stdout
                .split(|&b| b == b'\n')
                .filter(|line| !line.is_empty())
                .count()
        })
}

/// Removes the output directories in `tmp` of dwim processes that are no
/// longer running.
fn sweep(tmp: &Path) {
    let Ok(entries) = fs::read_dir(tmp) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let pid = name
            .to_str()
            .and_then(|name| name.strip_prefix("dwim-"))
            .and_then(|rest| rest.split('-').next())
            .and_then(|pid| pid.parse::<u32>().ok());
        if let Some(pid) = pid
            && pid != process::id()
            && !sys::process::alive(pid)
        {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// What the threads of a running command tell the one that called it.
enum Event {
    /// A stream was read and its live output updated.
    Printed,
    /// The shell has exited.
    Exited,
}

/// How the relay of a command's progress ended.
enum Relayed {
    /// The command was still running at its timeout, and goes on.
    TimedOut,
    /// The command is over: whether it left something running with the
    /// pipes open, and whether it was killed because what was told of its
    /// progress answered to stop it.
    Over { left: bool, interrupted: bool },
}

/// Passes what the streams of a command tell of as they are read, through
/// `events`, to `on_progress`, as both streams together, every
/// [`PROGRESS`], until the command is over: its shell has exited, and both
/// streams are read to their ends; or until `timeout`, if the shell is
/// still running then, when the command goes on. Kills the process group
/// `group`, which is the command and what it started, when `on_progress`
/// breaks. Says whether it ended sooner than the command did, with the
/// pipes still open after the shell had exited: for [`GRACE`] with
/// something of the group still running, which has them, or for
/// [`CAUGHT_UP`] with nothing.
fn relay(
    events: &mpsc::Receiver<Event>,
    progress: &Mutex<Live>,
    group: u32,
    timeout: Duration,
    mut on_progress: Option<OnProgress>,
) -> Relayed {
    let mut told = None::<Instant>;
    let start = Instant::now();
    let mut exited = None::<Instant>;
    let mut interrupted = false;
    loop {
        match events.recv_timeout(PROGRESS) {
            Ok(Event::Printed) => {}
            Ok(Event::Exited) => exited = Some(Instant::now()),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(sink) = on_progress.as_mut() {
                    let _ = sink(&progress.lock().unwrap().snapshot());
                }
                return Relayed::Over {
                    left: false,
                    interrupted,
                };
            }
        }
        if !interrupted && exited.is_none() && start.elapsed() >= timeout {
            return Relayed::TimedOut;
        }
        if !interrupted
            && let Some(sink) = on_progress.as_mut()
            && told.is_none_or(|told| told.elapsed() >= PROGRESS)
        {
            let snapshot = progress.lock().unwrap().snapshot();
            let flow = sink(&snapshot);
            if flow.is_break() {
                interrupted = true;
            }
            told = Some(Instant::now());
        }
        // Killed again each time round, for as long as something is left
        // of the group: a process forked while the group was being killed
        // is not killed with it, and would go on holding the pipes.
        if interrupted && sys::process::group_alive(group) {
            sys::process::kill_group(group);
        }
        if let Some(exited) = exited {
            let since = exited.elapsed();
            if since >= CAUGHT_UP || since >= GRACE && sys::process::group_alive(group) {
                return Relayed::Over {
                    left: true,
                    interrupted,
                };
            }
        }
    }
}

/// A bounded tail that the readers keep current even between job calls.
#[derive(Default)]
struct Live {
    streams: [Option<Progress>; 2],
    tail: VecDeque<ProgressLine>,
    latest: usize,
    output: Vec<Output>,
    retained: [usize; 2],
}

impl Live {
    fn update(&mut self, progress: Progress) {
        let at = usize::from(progress.stderr);
        merge_tail(&mut self.tail, &progress, self.streams[at].as_ref());
        if !progress.line.is_empty() {
            self.latest = at;
        }
        // Blank lines leave the last nonempty line as it was.
        let line = match (&self.streams[at], progress.line.is_empty()) {
            (Some(before), true) => before.line.clone(),
            _ => progress.line.clone(),
        };
        self.streams[at] = Some(Progress { line, ..progress });
    }

    fn capture(&mut self, stderr: bool, bytes: &[u8]) {
        let kept = &mut self.retained[usize::from(stderr)];
        let count = bytes.len().min((RETAINED as usize).saturating_sub(*kept));
        if count > 0 {
            self.output.push(Output {
                stderr,
                bytes: bytes[..count].to_vec(),
            });
            *kept += count;
        }
    }

    fn snapshot(&mut self) -> Progress {
        let total = |f: fn(&Progress) -> u64| self.streams.iter().flatten().map(f).sum();
        Progress {
            line: self.streams[self.latest]
                .as_ref()
                .map(|p| p.line.clone())
                .unwrap_or_default(),
            stderr: self.latest == 1,
            lines: total(|p| p.lines),
            bytes: total(|p| p.bytes),
            tail: self.tail.iter().cloned().collect(),
            output: std::mem::take(&mut self.output),
        }
    }
}

/// Merges stream snapshots without repeating old lines or partial writes.
fn merge_tail(tail: &mut VecDeque<ProgressLine>, progress: &Progress, previous: Option<&Progress>) {
    for line in &progress.tail {
        if let Some(before) = tail
            .iter_mut()
            .find(|before| before.stderr == line.stderr && before.number == line.number)
        {
            before.text.clone_from(&line.text);
        } else if previous.is_none_or(|previous| line.number >= previous.lines) {
            tail.push_back(line.clone());
        }
    }
    while tail.len() > PROGRESS_LINES {
        tail.pop_front();
    }
}

/// Starts a thread that reads `pipe` to its end, or until reading it
/// fails, into `stream`, telling `events` after each read what the stream
/// has printed so far. The thread holds `stream` until then, which for
/// what a command left running is after the call has returned.
fn read(
    stream: Arc<Mutex<Stream>>,
    mut pipe: impl Read + Send + 'static,
    events: mpsc::Sender<Event>,
    progress: Arc<Mutex<Live>>,
) {
    thread::spawn(move || {
        let mut buf = vec![0; 64 << 10];
        loop {
            let read = pipe.read(&mut buf);
            let mut stream = stream.lock().unwrap();
            match read {
                Ok(0) => break,
                Ok(n) => {
                    stream.push(&buf[..n]);
                    let mut progress = progress.lock().unwrap();
                    progress.capture(stream.name == "stderr", &buf[..n]);
                    progress.update(stream.progress());
                    let _ = events.send(Event::Printed);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => {
                    stream.error = Some(format!("could not read the rest: {e}"));
                    break;
                }
            }
        }
    });
}

/// Recent lines from a stream's retained bytes, with carriage returns
/// replacing a partial line rather than adding another one.
fn progress_tail(tail: &VecDeque<u8>, newlines: u64, stderr: bool) -> Vec<ProgressLine> {
    let bytes: Vec<u8> = tail.iter().copied().collect();
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<_> = text.split_terminator('\n').collect();
    let end = newlines + u64::from(!text.is_empty() && !text.ends_with('\n'));
    let start = end.saturating_sub(lines.len() as u64);
    lines
        .iter()
        .enumerate()
        .skip(lines.len().saturating_sub(PROGRESS_LINES))
        .map(|(i, line)| {
            let line = line
                .trim_end_matches('\r')
                .rsplit('\r')
                .next()
                .unwrap_or_default();
            let text = plain(line);
            let mut at = text.len().saturating_sub(PROGRESS_LINE);
            while !text.is_char_boundary(at) {
                at += 1;
            }
            ProgressLine {
                text: text[at..].to_string(),
                stderr,
                number: start + i as u64,
            }
        })
        .collect()
}

/// The last line in `tail` with something on it, from the last carriage
/// return in it on, as a progress bar redraws itself, without colors or
/// other control characters, and at most [`PROGRESS_LINE`] bytes of its
/// end.
fn last_line(tail: &VecDeque<u8>) -> String {
    let start = tail.len().saturating_sub(PROGRESS_LINE * 4);
    let bytes: Vec<u8> = tail.range(start..).copied().collect();
    let text = String::from_utf8_lossy(&bytes);
    let line = text
        .split(['\n', '\r'])
        .map(plain)
        .rfind(|line| !line.trim().is_empty())
        .unwrap_or_default();
    let line = line.trim();
    let mut at = line.len().saturating_sub(PROGRESS_LINE);
    while !line.is_char_boundary(at) {
        at += 1;
    }
    line[at..].to_string()
}

/// `text` without the escape sequences that color it or move the cursor,
/// and with tabs made spaces and other control characters dropped.
fn plain(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            // A control sequence ends at its final byte, `@` to `~`.
            '\x1b' => {
                if chars.next() == Some('[') {
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
            }
            '\t' => plain.push(' '),
            c if c.is_control() => {}
            c => plain.push(c),
        }
    }
    plain
}

/// One stream of a command's output as it is read: its first [`PREVIEW`]
/// bytes and its last [`HALF`] in memory, all of it in a file once it
/// outgrows the preview, up to the retention cap, and counts of the rest.
struct Stream {
    name: &'static str,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    /// Bytes read so far.
    total: u64,
    /// Newlines read so far.
    newlines: u64,
    /// Bytes written to the file, from the start of the stream.
    kept: u64,
    file: Option<File>,
    /// Whether the stream is kept in its file whatever its length.
    followed: bool,
    dir: PathBuf,
    path: PathBuf,
    retain: u64,
    /// Why the stream could not be read to the end or kept in its file, if
    /// it could not.
    error: Option<String>,
}

impl Stream {
    fn new(name: &'static str, bash: &Bash) -> Self {
        Self {
            name,
            head: Vec::new(),
            tail: VecDeque::new(),
            total: 0,
            newlines: 0,
            kept: 0,
            file: None,
            followed: false,
            dir: bash.outputs.clone(),
            path: bash.file(name),
            retain: bash.retain,
            error: None,
        }
    }

    /// What the stream has printed so far.
    fn progress(&self) -> Progress {
        Progress {
            line: last_line(&self.tail),
            stderr: self.name == "stderr",
            lines: self.newlines,
            bytes: self.total,
            tail: progress_tail(&self.tail, self.newlines, self.name == "stderr"),
            output: Vec::new(),
        }
    }

    /// Takes in the next `bytes` of the stream.
    fn push(&mut self, bytes: &[u8]) {
        let before = self.total;
        self.total += bytes.len() as u64;
        self.newlines += bytes.iter().filter(|&&b| b == b'\n').count() as u64;
        let room = PREVIEW - self.head.len();
        self.head.extend_from_slice(&bytes[..bytes.len().min(room)]);
        self.tail.extend(bytes.iter().copied());
        if self.tail.len() > HALF {
            self.tail.drain(..self.tail.len() - HALF);
        }
        if (self.total > PREVIEW as u64 || self.followed)
            && self.error.is_none()
            && let Err(e) = self.keep(before, bytes)
        {
            self.error = Some(format!("could not keep the rest: {e}"));
        }
    }

    /// Keeps the stream in its file from here on, however short it is: it
    /// is still being written after the call that started it has returned,
    /// and the file is where the model finds the rest.
    fn follow(&mut self) {
        self.followed = true;
        if self.file.is_none()
            && self.error.is_none()
            && let Err(e) = self.keep(self.total, &[])
        {
            self.error = Some(format!("could not keep the rest: {e}"));
        }
    }

    /// Writes what the file lacks of the stream up to the retention cap,
    /// opening it with the head of the stream if it is not open yet. The
    /// stream was `before` bytes long before `bytes`.
    fn keep(&mut self, before: u64, bytes: &[u8]) -> io::Result<()> {
        if self.file.is_none() {
            sys::fs::create_private_dir(&self.dir)?;
            let mut file = File::create(&self.path)?;
            let kept = self.head.len().min(self.retain as usize);
            file.write_all(&self.head[..kept])?;
            self.kept = kept as u64;
            self.file = Some(file);
        }
        let end = self.total.min(self.retain);
        if end > self.kept {
            // The head covers the stream up to where the file began, so
            // what the file lacks is within `bytes`.
            let range = (self.kept - before) as usize..(end - before) as usize;
            self.file.as_mut().unwrap().write_all(&bytes[range])?;
            self.kept = end;
        }
        Ok(())
    }

    /// Number of lines read: a last line without a newline counts.
    fn lines(&self) -> u64 {
        self.newlines + u64::from(self.tail.back().is_some_and(|&b| b != b'\n'))
    }

    /// The stream as the model sees it: all of it if it fits the preview,
    /// and otherwise its start and its end around a note of what lies
    /// between them.
    fn preview(&self) -> String {
        if self.total <= PREVIEW as u64 {
            return String::from_utf8_lossy(&self.head).trim_end().to_string();
        }
        let head = &self.head[..HALF];
        let cut = match head.iter().rposition(|&b| b == b'\n') {
            Some(at) if at + 1 >= HALF / 2 => at + 1,
            _ => char_end(head),
        };
        let head = &head[..cut];
        let (a, b) = self.tail.as_slices();
        let window = [a, b].concat();
        let skip = match window.iter().position(|&b| b == b'\n') {
            Some(at) if at < HALF / 2 => at + 1,
            _ => char_start(&window),
        };
        let tail = &window[skip..];
        // The lines with any part not shown: from the one the head ends
        // in, to the one before the tail's first, or the one the tail
        // starts in when it starts partway through a line.
        let first = head.iter().filter(|&&b| b == b'\n').count() as u64 + 1;
        let midline = skip == 0 || window[skip - 1] != b'\n';
        let last = self.newlines - tail.iter().filter(|&&b| b == b'\n').count() as u64
            + u64::from(midline);
        let bytes = self.total - head.len() as u64 - tail.len() as u64;
        let lines = if first == last {
            format!("line {first}")
        } else {
            format!("lines {first}–{last}")
        };
        let next = match self.kept {
            0 => String::new(),
            _ => format!("; next: read {} from line {first}", self.path.display()),
        };
        format!(
            "{}\n[… {lines} ({bytes} bytes) not shown{next} …]\n{}",
            String::from_utf8_lossy(head).trim_end(),
            String::from_utf8_lossy(tail).trim_end(),
        )
    }

    /// What the model is told about the stream beyond its preview, if
    /// there is anything: how much of it there was, and where it is.
    fn note(&self) -> Option<String> {
        if self.total <= PREVIEW as u64 && self.error.is_none() {
            return None;
        }
        let mut parts = vec![format!(
            "{} {}, {} bytes",
            self.lines(),
            plural(self.lines(), "line", "lines"),
            self.total
        )];
        let path = self.path.display();
        if self.file.is_some() {
            parts.push(if self.kept == self.total {
                format!("whole in {path}")
            } else {
                format!(
                    "the first {} bytes in {path}, the rest discarded",
                    self.kept
                )
            });
        }
        parts.extend(self.error.clone());
        Some(format!("[{}: {}]", self.name, parts.join(", ")))
    }
}

/// Where a cut at the end of `bytes` leaves no partial UTF-8 character:
/// their length, less an incomplete character at the end.
fn char_end(bytes: &[u8]) -> usize {
    for i in (bytes.len().saturating_sub(3)..bytes.len()).rev() {
        let b = bytes[i];
        if b & 0xC0 == 0x80 {
            continue;
        }
        let need = match b {
            0xF0.. => 4,
            0xE0.. => 3,
            0xC0.. => 2,
            _ => 1,
        };
        return if bytes.len() - i < need {
            i
        } else {
            bytes.len()
        };
    }
    bytes.len()
}

/// Where a cut at the start of `bytes` leaves no partial UTF-8 character:
/// past the continuation bytes of one cut off before them.
fn char_start(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .take(3)
        .position(|&b| b & 0xC0 != 0x80)
        .unwrap_or(bytes.len().min(3))
}

/// How a command ended, as the last line of its result.
fn ended(status: ExitStatus) -> String {
    match (status.code(), sys::process::signal(status)) {
        (Some(code), _) => format!("[exit code {code}]"),
        (None, Some(signal)) => {
            let name = sys::process::signal_name(signal)
                .map(|name| format!(" ({name})"))
                .unwrap_or_default();
            format!("[killed by signal {signal}{name}]")
        }
        (None, None) => format!("[{status}]"),
    }
}

/// What the model sees of a command: the preview of what it printed to
/// standard output, then to standard error after a `[stderr]` line, then
/// where the rest of either is if there is more, and how it ended. The two
/// streams are kept apart, so the order in which the command wrote to them
/// is not shown; the error on one cannot be crowded out by the other.
fn report(stdout: &Stream, stderr: &Stream, status: &str) -> String {
    let mut text = String::new();
    let preview = stdout.preview();
    if !preview.is_empty() {
        text.push_str(&preview);
        text.push('\n');
    }
    let preview = stderr.preview();
    if !preview.is_empty() {
        text.push_str("[stderr]\n");
        text.push_str(&preview);
        text.push('\n');
    }
    for note in [stdout.note(), stderr.note()].into_iter().flatten() {
        text.push_str(&note);
        text.push('\n');
    }
    text.push_str(status);
    text
}

#[cfg(all(test, unix))]
mod tests {
    use std::sync::mpsc;

    use super::*;
    use crate::tools::ToolCall;

    fn call(text: &str) -> ToolCall {
        ToolCall::parse(text).unwrap()
    }

    /// Runs the call in `arguments` in the working directory, as the model
    /// sees the result.
    fn run(bash: &mut Bash, arguments: &Value) -> String {
        crate::tools::shown(bash.run(Path::new("."), arguments))
    }

    /// Runs `command` through the tool.
    fn sh(command: &str, bash: &mut Bash) -> String {
        run(bash, &serde_json::json!({ "command": command }))
    }

    #[test]
    fn runs_bash() {
        let mut bash = Bash::default();
        assert_eq!(
            sh("echo hi; echo err >&2", &mut bash),
            "hi\n[stderr]\nerr\n[exit code 0]"
        );
        assert_eq!(sh("exit 3", &mut bash), "[exit code 3]");
        assert_eq!(sh("true", &mut bash), "[exit code 0]");
        assert_eq!(sh("echo; echo", &mut bash), "[exit code 0]");
        // A pipeline fails when any of its commands does, in a shell that
        // has `pipefail`; one without it, as dash 0.5.12 is, still runs
        // the command.
        if sh("(set -o pipefail)", &mut bash) == "[exit code 0]" {
            assert_eq!(sh("false | true", &mut bash), "[exit code 1]");
            assert_eq!(sh("exit 4 | head -1", &mut bash), "[exit code 4]");
        } else {
            assert_eq!(sh("false | true", &mut bash), "[exit code 0]");
        }
        assert_eq!(sh("echo hi | head -1", &mut bash), "hi\n[exit code 0]");
        assert_eq!(
            sh("kill -9 $$", &mut bash),
            "[killed by signal 9 (SIGKILL)]"
        );
        assert!(!bash.outputs.exists(), "nothing outgrew its preview");
    }

    #[test]
    fn runs_through_the_shell_set() {
        let script = env::temp_dir().join(format!("dwim-shell-{}", process::id()));
        fs::write(&script, "#!/bin/sh\necho via; exec sh \"$@\"\n").unwrap();
        sys::fs::make_executable(&script).unwrap();
        let mut bash = Bash::default();
        bash.set_shell(script.clone());
        assert_eq!(sh("echo hi", &mut bash), "via\nhi\n[exit code 0]");
        assert_eq!(sh("exit 3", &mut bash), "via\n[exit code 3]");
        fs::remove_file(script).unwrap();
        bash.set_shell(PathBuf::from("/nonexistent/shell"));
        assert!(sh("true", &mut bash).starts_with("error: could not run /nonexistent/shell: "));
    }

    #[test]
    fn makes_a_command_still_running_at_its_timeout_a_job() {
        let mut bash = Bash::default();
        let start = Instant::now();
        let output = run(
            &mut bash,
            &serde_json::json!({
                "command": "echo start; sleep 3; echo end",
                "timeout": 1
            }),
        );
        assert!(start.elapsed() < Duration::from_secs(3), "{output}");
        assert!(output.starts_with("start\n"), "{output}");
        assert!(!output.contains("end"), "{output}");
        assert!(output.contains("goes on as job 1"), "{output}");
        let output = bash.job(1, Duration::from_secs(30), false).unwrap();
        assert!(output.starts_with("end\n[job 1 ended"), "{output}");
        assert!(output.ends_with("[exit code 0]"), "{output}");
        assert_eq!(
            bash.job(1, Duration::ZERO, false).unwrap().lines().last(),
            Some("[exit code 0]")
        );
        assert!(bash.job(2, Duration::ZERO, false).is_err());
        assert_eq!(
            run(
                &mut bash,
                &serde_json::json!({ "command": "true", "timeout": 0 })
            ),
            "[exit code 0]"
        );
        assert!(
            run(
                &mut bash,
                &serde_json::json!({ "command": "true", "timeout": "soon" })
            )
            .starts_with("error: 'timeout' is")
        );
    }

    #[test]
    fn job_wait_streams_output_before_the_command_can_finish() {
        let dir = env::temp_dir().join(format!("dwim-job-progress-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut tools = Tools::new(&dir);
        let output = tools.run(&ToolCall {
            name: "bash".to_string(),
            arguments: serde_json::json!({
                "command": "echo before; until [ -e start ]; do sleep 0.02; done; seq 1 12; until [ -e stderr ]; do sleep 0.02; done; echo warning >&2; until [ -e finish ]; do sleep 0.02; done; echo done",
                "timeout": 1
            }),
        });
        assert!(output.contains("goes on as job 1"), "{output}");
        fs::write(dir.join("start"), "").unwrap();
        let mut saw_stdout = false;
        let mut saw_stderr = false;
        let output = tools.run_with(
            &ToolCall {
                name: "job".to_string(),
                arguments: serde_json::json!({"id": 1, "wait": 30}),
            },
            Some(&mut |progress: &Progress| {
                assert!(progress.tail.len() <= PROGRESS_LINES);
                saw_stdout |= progress
                    .tail
                    .iter()
                    .any(|line| !line.stderr && line.text == "12");
                if saw_stdout {
                    // Separate the bursts so either reader can run first
                    // without crowding the other stream out of the tail.
                    fs::write(dir.join("stderr"), "").unwrap();
                }
                saw_stderr |= progress
                    .tail
                    .iter()
                    .any(|line| line.stderr && line.text == "warning");
                if saw_stdout && saw_stderr {
                    // Only live progress can release the command.
                    fs::write(dir.join("finish"), "").unwrap();
                }
                ControlFlow::Continue(())
            }),
        );
        assert!(
            saw_stdout && saw_stderr,
            "both streams arrive during the wait"
        );
        assert!(output.contains("12\ndone"), "{output}");
        assert!(output.ends_with("[exit code 0]"), "{output}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn job_wait_can_interrupt_a_silent_command() {
        let mut tools = Tools::new(&env::temp_dir());
        let output = tools.run(&ToolCall {
            name: "bash".to_string(),
            arguments: serde_json::json!({"command": "sleep 60 & sleep 60", "timeout": 1}),
        });
        assert!(output.contains("goes on as job 1"), "{output}");
        let start = Instant::now();
        let output = tools.run_with(
            &ToolCall {
                name: "job".to_string(),
                arguments: serde_json::json!({"id": 1, "wait": 30}),
            },
            Some(&mut |_| ControlFlow::Break(())),
        );
        assert!(start.elapsed() < Duration::from_secs(10));
        assert!(output.ends_with(INTERRUPTED), "{output}");
        let pid = tools.bash.jobs[0].pid;
        assert!(eventually(|| !sys::process::group_alive(pid)));
    }

    #[test]
    fn stops_a_job_with_what_it_started() {
        let mut bash = Bash::default();
        let output = run(
            &mut bash,
            &serde_json::json!({ "command": "sleep 60 & echo $!; sleep 60", "timeout": 1 }),
        );
        assert!(output.contains("goes on as job 1"), "{output}");
        let child: u32 = output.lines().next().unwrap().parse().unwrap();
        let start = Instant::now();
        let output = bash.job(1, Duration::ZERO, true).unwrap();
        assert!(start.elapsed() < Duration::from_secs(10));
        assert!(
            output.ends_with("[killed by signal 9 (SIGKILL)]"),
            "{output}"
        );
        let start = Instant::now();
        while sys::process::alive(child) && start.elapsed() < Duration::from_secs(10) {
            thread::sleep(Duration::from_millis(50));
        }
        assert!(!sys::process::alive(child));
    }

    #[test]
    fn says_which_jobs_run_and_once_which_ended() {
        let mut bash = Bash::default();
        run(
            &mut bash,
            &serde_json::json!({ "command": "sleep 2", "timeout": 1 }),
        );
        let output = sh("true", &mut bash);
        assert!(
            output.starts_with("[job 1 is running: sleep 2, "),
            "{output}"
        );
        assert!(output.ends_with("[exit code 0]"), "{output}");
        thread::sleep(Duration::from_secs(3));
        assert_eq!(
            sh("true", &mut bash),
            "[job 1 has ended: call job with id 1 for how, and what it printed]\n[exit code 0]"
        );
        assert_eq!(sh("true", &mut bash), "[exit code 0]");
    }

    #[test]
    fn kills_the_jobs_it_leaves() {
        let mut bash = Bash::default();
        let output = run(
            &mut bash,
            &serde_json::json!({ "command": "echo $$; sleep 60", "timeout": 1 }),
        );
        let pid: u32 = output.lines().next().unwrap().parse().unwrap();
        drop(bash);
        let start = Instant::now();
        while sys::process::alive(pid) && start.elapsed() < Duration::from_secs(10) {
            thread::sleep(Duration::from_millis(50));
        }
        assert!(!sys::process::alive(pid));
    }

    /// Waits for `done` to hold, for at most half a minute.
    fn eventually(done: impl Fn() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !done() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        done()
    }

    #[test]
    fn returns_when_the_shell_exits_and_keeps_what_it_left_running() {
        // The job in the background waits to be told to go on, so the
        // result has come while it was running. What it prints after that
        // is in the files the result names.
        let dir = env::temp_dir().join(format!("dwim-left-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut bash = Bash::default();
        let output = bash
            .run(
                &dir,
                &serde_json::json!({
                    "command": "(until [ -e go ]; do sleep 0.1; done; echo late; echo oops >&2) & echo started",
                    "timeout": 0
                }),
            )
            .unwrap();
        let (stdout, stderr) = (bash.outputs.join("1.stdout"), bash.outputs.join("1.stderr"));
        let line = {
            let [out, err] = &bash.left[0].streams;
            left_running(
                Some(bash.left[0].group),
                &out.lock().unwrap(),
                &err.lock().unwrap(),
            )
        };
        assert_eq!(output, format!("started\n{line}\n[exit code 0]"));
        assert!(line.contains(stdout.to_str().unwrap()), "{line}");
        assert!(line.contains(stderr.to_str().unwrap()), "{line}");
        assert_eq!(fs::read_to_string(&stdout).unwrap(), "started\n");
        fs::write(dir.join("go"), "").unwrap();
        assert!(eventually(|| !bash.left[0].running()));
        assert_eq!(fs::read_to_string(&stdout).unwrap(), "started\nlate\n");
        assert_eq!(fs::read_to_string(&stderr).unwrap(), "oops\n");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stops_what_a_command_left_running() {
        // A server never ends, and the call that starts one returns all
        // the same, long before the timeout.
        let mut bash = Bash::default();
        let start = Instant::now();
        let output = sh("sleep 600 & echo started", &mut bash);
        assert!(start.elapsed() < Duration::from_secs(30));
        assert!(output.starts_with("started\n"), "{output}");
        assert!(output.ends_with("\n[exit code 0]"), "{output}");
        // The kill the result names stops it.
        let kill = format!("kill -- -{}", bash.left[0].group);
        assert!(output.contains(&kill), "{output}");
        assert_eq!(sh(&kill, &mut bash), "[exit code 0]");
        assert!(eventually(|| !bash.left[0].running()));
        // And so does dropping the tool.
        sh("sleep 600 & sleep 600 &", &mut bash);
        let streams = bash.left.last().unwrap().streams.clone();
        drop(bash);
        assert!(eventually(|| {
            streams.iter().all(|stream| Arc::strong_count(stream) == 1)
        }));
    }

    #[test]
    fn leaves_alone_what_sent_its_output_elsewhere() {
        // With its output sent elsewhere it does not have the pipes, which
        // close when the shell exits: the result says nothing of it, and
        // it outlives the tool.
        let mut bash = Bash::default();
        let start = Instant::now();
        let output = sh("sleep 600 >/dev/null 2>&1 & echo $!", &mut bash);
        assert!(start.elapsed() < Duration::from_secs(30));
        let pid: u32 = output.lines().next().unwrap().parse().unwrap();
        assert_eq!(output, format!("{pid}\n[exit code 0]"));
        drop(bash);
        assert!(sys::process::alive(pid));
        sh(&format!("kill {pid}"), &mut Bash::default());
    }

    #[test]
    fn runs_with_no_terminal() {
        let mut bash = Bash::default();
        // The variables that keep git and its programs from asking.
        assert_eq!(
            sh(
                "echo $GIT_EDITOR $EDITOR $GIT_PAGER $GIT_TERMINAL_PROMPT",
                &mut bash
            ),
            "true true cat 0\n[exit code 0]"
        );
        // No controlling terminal to ask on, even in a dwim run from one.
        assert_eq!(
            sh(
                "(exec < /dev/tty) 2>/dev/null && echo tty || echo none",
                &mut bash
            ),
            "none\n[exit code 0]"
        );
        // An amend with a trailer and no `--no-edit` opens the editor, which
        // takes the message as it is instead of hanging.
        let dir = env::temp_dir().join(format!("dwim-amend-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let git = "git -c user.name=t -c user.email=t@t -c commit.gpgsign=false";
        let out = run(
            &mut bash,
            &serde_json::json!({
                "command": format!(
                    "git init -q . && {git} commit -q --allow-empty -m first && \
                     {git} commit -q --allow-empty --amend --trailer=Generated-by:dwim && \
                     git log -1 --format=%B"
                ),
                "workdir": dir,
            }),
        );
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(out, "first\n\nGenerated-by: dwim\n[exit code 0]");
    }

    #[test]
    fn runs_in_the_directory_given() {
        let mut bash = Bash::default();
        let dir = env::temp_dir().canonicalize().unwrap();
        assert_eq!(
            run(
                &mut bash,
                &serde_json::json!({ "command": "pwd", "workdir": dir })
            ),
            format!("{}\n[exit code 0]", dir.display())
        );
        assert!(
            run(
                &mut bash,
                &serde_json::json!({ "command": "pwd", "workdir": "/nonexistent/dir" })
            )
            .starts_with("error: workdir /nonexistent/dir is not a directory")
        );
    }

    #[test]
    fn keeps_the_error_and_the_status_after_a_flood() {
        let mut bash = Bash::default();
        let output = sh("seq 1 50000; echo 'boom: it broke' >&2; exit 7", &mut bash);
        assert!(output.starts_with("1\n2\n3\n"), "{output}");
        assert!(output.contains("\n[… lines "), "{output}");
        assert!(
            output.contains("\n49999\n50000\n[stderr]\nboom: it broke\n"),
            "{output}"
        );
        assert!(
            output.contains("\n[stdout: 50000 lines, 288894 bytes, whole in "),
            "{output}"
        );
        assert!(output.ends_with("\n[exit code 7]"), "{output}");
        assert!(output.len() < PREVIEW + 400, "{}", output.len());
    }

    #[test]
    fn keeps_long_output_for_reading_later() {
        let mut bash = Bash::default();
        let output = sh("seq 1 50000", &mut bash);
        let path = bash.outputs.join("1.stdout");
        let note = output
            .lines()
            .find(|line| line.starts_with("[stdout: "))
            .unwrap();
        assert!(
            note.ends_with(&format!("whole in {}]", path.display())),
            "{note}"
        );
        let expected: String = (1..=50000).map(|i| format!("{i}\n")).collect();
        assert_eq!(fs::read_to_string(&path).unwrap(), expected);

        // The lines the preview says it left out are the ones between what
        // it shows, so a range read gets what is missing.
        let marker = output
            .lines()
            .find(|line| line.starts_with("[… lines "))
            .unwrap();
        assert!(
            marker.contains(&format!("; next: read {} from line ", path.display())),
            "{marker}"
        );
        let range = marker
            .strip_prefix("[… lines ")
            .unwrap()
            .split(' ')
            .next()
            .unwrap();
        let (first, last) = range.split_once('–').unwrap();
        let (first, last): (u64, u64) = (first.parse().unwrap(), last.parse().unwrap());
        let shown: Vec<u64> = output
            .lines()
            .take_while(|line| !line.starts_with('['))
            .chain(
                output
                    .lines()
                    .skip_while(|line| !line.starts_with("[… lines"))
                    .skip(1),
            )
            .filter_map(|line| line.parse().ok())
            .collect();
        assert!(shown.iter().all(|&n| n < first || n > last), "{output}");
        assert!(!shown.contains(&first) && !shown.contains(&last));
        assert_eq!(
            shown.iter().filter(|&&n| n < first).max(),
            Some(&(first - 1))
        );
        assert_eq!(shown.iter().filter(|&&n| n > last).min(), Some(&(last + 1)));
        let read = sh(
            &format!(
                "sed -n '{first},{}p;{},{last}p' {}",
                first + 2,
                last - 2,
                path.display()
            ),
            &mut bash,
        );
        let read: Vec<u64> = read.lines().filter_map(|line| line.parse().ok()).collect();
        assert_eq!(
            read,
            [first, first + 1, first + 2, last - 2, last - 1, last]
        );
        // And the read tool, from the line the marker names, starts on the
        // first line left out.
        let page = Tools::new(Path::new(".")).run(&ToolCall {
            name: "read".to_string(),
            arguments: serde_json::json!({ "path": path.to_str().unwrap(), "start": first }),
        });
        assert!(page.starts_with(&format!("{first}\t{first}\n")), "{page}");
        assert_eq!(
            sh(&format!("sed -n '500,502p' {}", path.display()), &mut bash),
            "500\n501\n502\n[exit code 0]"
        );

        drop(bash);
        assert!(!path.exists(), "the tool takes its files with it");
    }

    #[test]
    fn drains_both_streams_at_once() {
        let (done, finished) = mpsc::channel();
        thread::spawn(move || {
            let mut bash = Bash::default();
            let output = sh(
                "(head -c 300000 /dev/zero | tr '\\0' e >&2) & head -c 300000 /dev/zero | tr '\\0' o; wait",
                &mut bash,
            );
            let _ = done.send(output);
        });
        let output = finished
            .recv_timeout(Duration::from_secs(60))
            .expect("the command hung");
        assert!(
            output.contains("\n[stdout: 1 line, 300000 bytes, whole in "),
            "{output}"
        );
        assert!(
            output.contains("\n[stderr: 1 line, 300000 bytes, whole in "),
            "{output}"
        );
        assert!(output.ends_with("[exit code 0]"));
    }

    #[test]
    fn live_output_includes_a_burst_larger_than_the_tail_without_repeating_it() {
        let mut bash = Bash::default();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let output = bash
            .run_with(
                &env::temp_dir(),
                &serde_json::json!({ "command": "seq 1 2000; printf 'warning\\n' >&2" }),
                Some(&mut |progress: &Progress| {
                    for chunk in &progress.output {
                        if chunk.stderr {
                            stderr.extend_from_slice(&chunk.bytes);
                        } else {
                            stdout.extend_from_slice(&chunk.bytes);
                        }
                    }
                    ControlFlow::Continue(())
                }),
            )
            .unwrap();
        assert!(succeeded(&output));
        let expected = (1..=2000).map(|n| format!("{n}\n")).collect::<String>();
        assert_eq!(String::from_utf8(stdout).unwrap(), expected);
        assert_eq!(stderr, b"warning\n");
    }

    #[test]
    fn tells_what_a_command_prints_as_it_runs() {
        // A line on each stream, then a pause long enough to be told of
        // both before the command ends.
        let mut bash = Bash::default();
        let mut told = Vec::new();
        let output = bash.run_with(
            &env::temp_dir(),
            &serde_json::json!({
                "command": "echo one; sleep 0.3; printf '\\033[32mtwo\\033[0m\\n' >&2; sleep 0.3"
            }),
            Some(&mut |progress: &Progress| {
                told.push(progress.clone());
                ControlFlow::Continue(())
            }),
        );
        assert!(output.is_ok());
        let first = told.iter().find(|p| p.line == "one").expect("told of one");
        assert_eq!((first.stderr, first.lines, first.bytes), (false, 1, 4));
        let last = told.last().unwrap();
        assert_eq!(
            last,
            &Progress {
                line: "two".to_string(),
                stderr: true,
                lines: 2,
                bytes: 4 + 13,
                tail: vec![
                    ProgressLine {
                        text: "one".to_string(),
                        stderr: false,
                        number: 0
                    },
                    ProgressLine {
                        text: "two".to_string(),
                        stderr: true,
                        number: 0
                    },
                ],
                output: Vec::new(),
            }
        );
    }

    #[test]
    fn kills_a_command_when_told_to_stop() {
        // Told to stop once the command has printed, which is when it is
        // known to be running: the command and what it started are killed,
        // so the pipes close and the result comes at once, with what was
        // printed.
        let mut bash = Bash::default();
        let start = Instant::now();
        let output = bash.run_with(
            &env::temp_dir(),
            &serde_json::json!({ "command": "echo started; sleep 600 & sleep 600" }),
            Some(&mut |progress: &Progress| match progress.bytes {
                0 => ControlFlow::Continue(()),
                _ => ControlFlow::Break(()),
            }),
        );
        assert!(start.elapsed() < Duration::from_secs(30));
        // A shell that outlives its command by a moment may say on its
        // standard error that the command was killed.
        let output = output.unwrap();
        assert!(output.starts_with("started\n"), "{output}");
        assert!(output.ends_with(INTERRUPTED), "{output}");
        assert!(bash.left.is_empty(), "{output}");
        // A command that prints nothing is stopped too.
        let start = Instant::now();
        let output = bash.run_with(
            &env::temp_dir(),
            &serde_json::json!({ "command": "sleep 600", "timeout": 0 }),
            Some(&mut |_: &Progress| ControlFlow::Break(())),
        );
        assert!(start.elapsed() < Duration::from_secs(30));
        assert_eq!(output, Ok(INTERRUPTED.to_string()));
    }

    #[test]
    fn tells_where_a_progress_bar_is() {
        let tail: VecDeque<u8> = b"Building [==>  ] 1/3\rBuilding [====>] 2/3\r\n\n"
            .to_vec()
            .into();
        assert_eq!(last_line(&tail), "Building [====>] 2/3");
    }

    #[test]
    fn live_tail_keeps_a_burst_and_updates_partial_lines_across_streams() {
        let bash = Bash::default();
        let mut stdout = Stream::new("stdout", &bash);
        let mut stderr = Stream::new("stderr", &bash);
        let mut tail = VecDeque::new();
        stdout.push(b"one\ntwo\nthree\nfour\nfive\nsix\npar");
        let before = stdout.progress();
        merge_tail(&mut tail, &before, None);
        assert_eq!(
            tail.iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
            ["three", "four", "five", "six", "par"]
        );

        stderr.push(b"warning\n");
        merge_tail(&mut tail, &stderr.progress(), None);
        stdout.push(b"tial\r\x1b[32mready\x1b[0m\n");
        merge_tail(&mut tail, &stdout.progress(), Some(&before));
        assert_eq!(
            tail.iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
            ["four", "five", "six", "ready", "warning"]
        );
        assert!(tail.back().unwrap().stderr);
        let before = stdout.progress();
        stdout.push(b"\nlast");
        merge_tail(&mut tail, &stdout.progress(), Some(&before));
        assert_eq!(
            tail.iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
            ["six", "ready", "warning", "", "last"]
        );
    }

    #[test]
    fn progress_tail_bounds_long_lines_without_splitting_unicode() {
        let bytes: VecDeque<_> = format!("{}\nend", "界".repeat(1000)).bytes().collect();
        let tail = progress_tail(&bytes, 1, false);
        assert!(tail[0].text.len() <= PROGRESS_LINE);
        assert!(tail[0].text.chars().all(|c| c == '界'));
        assert_eq!(tail[1].text, "end");
    }

    #[test]
    fn makes_a_job_of_a_command_that_closes_its_output() {
        let mut bash = Bash::default();
        let output = run(
            &mut bash,
            &serde_json::json!({ "command": "exec >&- 2>&-; sleep 30", "timeout": 1 }),
        );
        assert!(output.contains("goes on as job 1"), "{output}");
    }

    #[test]
    fn cuts_between_characters() {
        let mut bash = Bash::default();
        let output = sh("yes ä | head -c 50000", &mut bash);
        assert!(!output.contains('\u{FFFD}'), "{output}");
        assert!(output.starts_with("ä\nä\n"));
        assert!(output.contains("\nä\n[… lines "), "{output}");
        assert!(output.contains(" …]\nä\nä\n"), "{output}");
        assert_eq!(
            fs::metadata(bash.outputs.join("1.stdout")).unwrap().len(),
            50000
        );
        let output = sh("printf 'x\\377\\376y'", &mut bash);
        assert_eq!(output, "x\u{FFFD}\u{FFFD}y\n[exit code 0]");
        // A single long line is cut at character boundaries, not line ends.
        let output = sh("yes ä | head -c 50000 | tr -d '\\n'", &mut bash);
        assert!(!output.contains('\u{FFFD}'), "{output}");
        assert!(output.contains("ä\n[… line 1 ("), "{output}");
    }

    #[test]
    fn discards_past_the_cap_and_says_so() {
        let mut bash = Bash::default();
        bash.retain = 3000;
        let output = sh("seq 1 20000", &mut bash);
        let path = bash.outputs.join("1.stdout");
        let note = output
            .lines()
            .find(|line| line.starts_with("[stdout: "))
            .unwrap();
        assert_eq!(
            note,
            format!(
                "[stdout: 20000 lines, 108894 bytes, the first 3000 bytes in {}, the rest discarded]",
                path.display()
            )
        );
        let expected: String = (1..=20000).map(|i| format!("{i}\n")).collect();
        assert_eq!(fs::read_to_string(&path).unwrap(), expected[..3000]);
        // The preview still shows the end, which was read even if not kept.
        assert!(output.contains("\n19999\n20000\n[stdout: "), "{output}");
    }

    #[test]
    fn reports_a_file_it_could_not_keep() {
        let mut bash = Bash::default();
        bash.outputs = PathBuf::from("/dev/null/nowhere");
        let output = sh("seq 1 20000", &mut bash);
        let note = output
            .lines()
            .find(|line| line.starts_with("[stdout: "))
            .unwrap();
        assert!(
            note.starts_with("[stdout: 20000 lines, 108894 bytes, could not keep the rest: "),
            "{note}"
        );
        assert!(output.contains("\n19999\n20000\n[stdout: "), "{output}");
        assert!(output.ends_with("[exit code 0]"));
    }

    #[test]
    fn sweeps_after_dead_processes() {
        let tmp = env::temp_dir();
        let stale = tmp.join("dwim-4000000-0");
        let mine = tmp.join(format!("dwim-{}-sweep", process::id()));
        let other = tmp.join("dwim-gguf-4000000");
        for dir in [&stale, &mine, &other] {
            fs::create_dir_all(dir).unwrap();
        }
        sweep(&tmp);
        assert!(!stale.exists());
        assert!(mine.exists() && other.exists());
        fs::remove_dir_all(mine).unwrap();
        fs::remove_dir_all(other).unwrap();
    }

    #[test]
    fn needs_a_command() {
        assert!(run(&mut Bash::default(), &serde_json::json!({})).starts_with("error: bash needs"));
    }

    #[test]
    fn knows_the_commands_that_discard_changes() {
        // A checkout of a path that is there discards it, as the model ran
        // it on django-11797; one of a branch, which is not a path, doesn't.
        let dir = env::temp_dir().join(format!("dwim-discards-{}", process::id()));
        fs::create_dir_all(dir.join("django/db/models")).unwrap();
        fs::write(dir.join("django/db/models/lookups.py"), "").unwrap();
        for command in [
            "git checkout -- django/db/models/lookups.py",
            "git checkout .",
            "git checkout -f main",
            "cp lookups.py /tmp/b && git checkout django/db/models/lookups.py && echo reverted",
            "git checkout HEAD django/db/models/lookups.py",
            "git restore lookups.py",
            "git restore --staged --worktree lookups.py",
            "git reset --hard",
            "git reset --hard HEAD~1",
            "git clean -fd",
            "git clean --force",
        ] {
            assert!(discards(command, &dir), "{command}");
        }
        for command in [
            "git status",
            "git diff",
            "git stash",
            "git stash && python3 tests/runtests.py lookup; git stash pop",
            "git stash -u",
            "git checkout -b fix",
            "git checkout main",
            "git restore --staged lookups.py",
            "git reset HEAD lookups.py",
            "git clean -n",
            "git log --oneline -5 && git show HEAD",
            "echo git stash is not run here > notes.txt",
        ] {
            assert!(!discards(command, &dir), "{command}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// A git repository of its own, called `name`, with `a.txt` committed
    /// as `old` and then changed to `new`.
    fn changed_repository(name: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!("dwim-{name}-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let git = |args: &[&str]| {
            assert!(
                Command::new("git")
                    .args(["-c", "user.name=t", "-c", "user.email=t@t"])
                    .args(args)
                    .current_dir(&dir)
                    .output()
                    .unwrap()
                    .status
                    .success()
            );
        };
        git(&["init", "-q"]);
        fs::write(dir.join("a.txt"), "old\n").unwrap();
        git(&["add", "a.txt"]);
        git(&["commit", "-qm", "a"]);
        assert!(!changed(&dir));
        fs::write(dir.join("a.txt"), "new\n").unwrap();
        assert!(changed(&dir));
        dir
    }

    #[test]
    fn refuses_to_discard_changes_to_the_project() {
        // With a tracked file changed, a checkout of it is refused and the
        // change stays; with none changed, it runs.
        let dir = changed_repository("refuses");
        let mut bash = Bash::default();
        let checkout = serde_json::json!({ "command": "git checkout -- a.txt" });
        assert_eq!(bash.run(&dir, &checkout), Err(DISCARDS.to_string()));
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "new\n");
        fs::write(dir.join("a.txt"), "old\n").unwrap();
        assert_eq!(bash.run(&dir, &checkout), Ok("[exit code 0]".to_string()));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stashes_changes_and_says_so_until_they_are_back() {
        // A command run between a stash and its pop sees the file as it
        // was, and the change is back after; a stash without its pop is
        // said in the result of every command until the pop.
        let dir = changed_repository("stashes");
        let mut bash = Bash::default();
        let mut run = |command: &str| {
            bash.run(&dir, &serde_json::json!({ "command": command }))
                .unwrap()
        };
        let between = run("git stash -q && cat a.txt; git stash pop -q");
        assert_eq!(between, "old\n[exit code 0]");
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "new\n");
        let left = run("git stash -q");
        assert_eq!(left, format!("{STASHED}\n[exit code 0]"));
        assert_eq!(run("cat a.txt"), format!("old\n{STASHED}\n[exit code 0]"));
        assert_eq!(run("git stash pop -q && cat a.txt"), "new\n[exit code 0]");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn parses_coder_calls() {
        let mut bash = Bash::default();
        let ls = call("<function=bash>\n<parameter=command>\nls -l\n</parameter>\n</function>");
        assert_eq!(ls.name, "bash");
        let echo =
            call("<function=bash>\n<parameter=command>\necho a\necho b\n</parameter>\n</function>");
        assert_eq!(run(&mut bash, &echo.arguments), "a\nb\n[exit code 0]");
        assert!(ToolCall::parse("<function=bash>\n<parameter=command>\nls").is_err());
    }
}
