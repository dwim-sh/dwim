//! Direct shell commands: a line starting with `!` runs the rest of it
//! through the same machinery as the model's `bash` tool, in the
//! directory the agent works in, and shows what it printed, without the
//! model. While a command runs, its last lines show in the live area,
//! and Ctrl+C stops it. A command still running when the shell quits is
//! stopped, with what it started, so it does not go on behind it. In
//! shell mode — toggled with `!` at an empty prompt — every line the
//! user types is a command, and the same machinery runs it.

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread,
};

use crate::tools::bash::{Bash, Progress};

/// What a command reports once it is over: the command, how it ended,
/// and whether it was started in shell mode.
pub type Finished = (String, Result<String, String>, bool);

/// What a direct command reports, every hundred milliseconds while it
/// runs, and once it is over.
pub enum Event {
    /// What the command has printed so far.
    Progress(Progress),
    /// How it ended, or why the shell could not run the command.
    Done(Result<String, String>),
}

/// A direct command in flight.
pub struct Job {
    /// Its number, as the shell last asked it to.
    pub id: u64,
    /// The command as the user typed it, without the leading `!`.
    pub command: String,
    /// Whether the user ran it in shell mode.
    pub shell: bool,
    /// What it has printed so far.
    pub progress: Progress,
    stop: Arc<AtomicBool>,
}

impl Job {
    /// A recent line or two, as the live area shows it.
    pub fn tail(&self) -> impl Iterator<Item = &str> {
        self.progress
            .tail
            .iter()
            .rev()
            .take(2)
            .rev()
            .map(|line| line.text.as_str())
    }
}

/// What a direct command has printed, so far — the default before it has
/// printed anything.
fn empty() -> Progress {
    Progress {
        line: String::new(),
        stderr: false,
        lines: 0,
        bytes: 0,
        tail: Vec::new(),
        output: Vec::new(),
    }
}

/// The direct commands in flight, as the shell watches them.
pub struct Jobs {
    jobs: Vec<Job>,
    events: Receiver<(u64, Event)>,
    sender: Sender<(u64, Event)>,
    /// The next id for a command.
    next: u64,
}

impl Jobs {
    /// Something to run direct commands with.
    pub fn new() -> Self {
        let (sender, events) = mpsc::channel();
        Self {
            jobs: Vec::new(),
            events,
            sender,
            next: 1,
        }
    }

    /// Runs `command` in `dir`, through `shell`, and returns its id. A
    /// command the user stops, or the shell that stops it, is killed with
    /// what it started, as a model's command is. `in_shell_mode` says
    /// whether the user started the command in shell mode, which the
    /// report and the live tail say.
    pub fn start(
        &mut self,
        command: &str,
        dir: &Path,
        shell: Option<PathBuf>,
        in_shell_mode: bool,
    ) -> u64 {
        let id = self.next;
        self.next += 1;
        let stop = Arc::new(AtomicBool::new(false));
        self.jobs.push(Job {
            id,
            command: command.to_string(),
            shell: in_shell_mode,
            progress: empty(),
            stop: stop.clone(),
        });
        let sender = self.sender.clone();
        let command = command.to_string();
        let dir = dir.to_path_buf();
        let guard = stop.clone();
        let reporter = sender.clone();
        thread::spawn(move || {
            let mut bash = Bash::default();
            if let Some(shell) = shell {
                bash.set_shell(shell);
            }
            // The longest timeout, not the model's default: a command
            // still running is a job of the tool kept for the model, and
            // is stopped, with what it started, with the tool. A direct
            // command the user asked for is not a job, and must not be
            // stopped for being long.
            let arguments = serde_json::json!({ "command": command, "timeout": 0 });
            let mut on_progress = move |progress: &Progress| {
                if guard.load(Ordering::Relaxed) {
                    std::ops::ControlFlow::Break(())
                } else {
                    let _ = reporter.send((id, Event::Progress(progress.clone())));
                    std::ops::ControlFlow::Continue(())
                }
            };
            let result = bash
                .run_with(&dir, &arguments, Some(&mut on_progress))
                .map(|result| {
                    if stop.load(Ordering::Relaxed) {
                        result.replace("[killed: the turn was interrupted]", "[interrupted]")
                    } else {
                        result
                    }
                });
            let _ = sender.send((id, Event::Done(result)));
        });
        id
    }

    /// Stops the command, with what it started, as interrupting a turn
    /// does. The command is killed, and its result says how it ended.
    pub fn stop(&mut self, id: u64) {
        if let Some(job) = self.jobs.iter().find(|job| job.id == id) {
            job.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Stops every command in flight, as quitting does.
    pub fn stop_all(&mut self) {
        for job in &self.jobs {
            job.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Moves what the commands have reported into their jobs, and returns
    /// whether any of them reported anything, with what finished, as the
    /// command, how it ended, and whether it was started in shell mode,
    /// oldest first.
    pub fn poll(&mut self) -> (bool, Vec<Finished>) {
        let mut changed = false;
        let mut finished: Vec<Finished> = Vec::new();
        loop {
            match self.events.try_recv() {
                Ok((id, event)) => {
                    changed = true;
                    match event {
                        Event::Progress(progress) => {
                            if let Some(job) = self.jobs.iter_mut().find(|job| job.id == id) {
                                job.progress = progress;
                            }
                        }
                        Event::Done(result) => {
                            if let Some(i) = self.jobs.iter().position(|job| job.id == id) {
                                let job = self.jobs.remove(i);
                                finished.push((job.command, result, job.shell));
                            }
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
        (changed, finished)
    }

    /// Whether any command is in flight.
    pub fn any(&self) -> bool {
        !self.jobs.is_empty()
    }

    /// The commands in flight, oldest first.
    pub fn active(&self) -> &[Job] {
        &self.jobs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_a_command_and_reports_how_it_ended() {
        let mut jobs = Jobs::new();
        jobs.start("echo hi", Path::new("."), None, false);
        let mut done = Vec::new();
        for _ in 0..100 {
            let (_, finished) = jobs.poll();
            done.extend(finished);
            if !done.is_empty() {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(50));
        }
        assert_eq!(done.len(), 1);
        let (command, result, shell) = &done[0];
        assert_eq!(command, "echo hi");
        assert!(!shell);
        let result = result.as_ref().unwrap();
        assert!(result.contains("hi"), "result: {result}");
        assert!(result.contains("[exit code 0]"), "result: {result}");
    }

    #[test]
    fn stops_the_command_it_runs() {
        let mut jobs = Jobs::new();
        let id = jobs.start("sleep 5; echo hi", Path::new("."), None, true);
        thread::sleep(std::time::Duration::from_millis(500));
        jobs.stop(id);
        let mut done = Vec::new();
        for _ in 0..100 {
            let (_, finished) = jobs.poll();
            done.extend(finished);
            if !done.is_empty() {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(50));
        }
        assert_eq!(done.len(), 1);
        let (_, result, shell) = &done[0];
        assert!(shell);
        let result = result.as_ref().unwrap();
        assert!(result.contains("[interrupted]"), "result: {result}");
    }
}
