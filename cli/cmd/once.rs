//! Answering one prompt and exiting, without the shell.
//!
//! The model's reply goes to standard output and nothing else does, so that
//! a script can read the reply on its own. Getting ready, what the model is
//! thinking, the commands it runs, and what they printed all go to standard
//! error.

use std::{
    error::Error,
    io::{self, IsTerminal, Write},
    ops::ControlFlow,
    path::Path,
    time::Instant,
};

use dwim::{
    harness::{Event, Transcript},
    ui::report::{Report, Reporter, State},
};

use crate::{
    session::{self, Settings},
    stderr::Stderr,
};

/// Answers `prompt` as [`answer`] does, and tells the terminal standard
/// error is, if it is one, that the model is at work on it, and then how
/// that ended, which the terminal goes on showing once dwim has exited.
pub fn run(
    settings: &Settings,
    prompt: &str,
    stats: bool,
    transcript: Option<&Path>,
) -> Result<(), Box<dyn Error>> {
    let mut reporter = io::stderr().is_terminal().then(Reporter::without_bar);
    let mut tell = |state: State, message: &str| {
        if let Some(reporter) = &mut reporter {
            let report = Report {
                state,
                progress: None,
                message: message.to_string(),
            };
            eprint!("{}", reporter.tell(&report));
        }
    };
    tell(State::Working, prompt);
    let result = answer(settings, prompt, stats, transcript);
    match &result {
        Ok(()) => tell(State::Done, prompt),
        Err(e) => tell(State::Error, &e.to_string()),
    }
    result
}

/// Answers `prompt` with the model, running the tools it calls, and returns
/// once it replies with text alone, keeping a transcript of it in
/// `transcript`, or a new file in the user's state directory; then reports
/// where the time went, if `stats` asks for it.
fn answer(
    settings: &Settings,
    prompt: &str,
    stats: bool,
    transcript: Option<&Path>,
) -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let log = Transcript::open(transcript)?;
    let transcript = log.path().map(Path::to_path_buf);
    let mut stderr = Stderr::new();
    let mut loaded = session::load(settings, log, move |status| stderr.report(&status))?;
    if let Some(path) = transcript {
        eprintln!("transcript in {}", path.display());
    }
    // No one is here to answer the model, so it goes on by itself.
    loaded.harness.set_auto(true);
    let mut printer = Printer::default();
    loaded.harness.send(prompt, |event| {
        printer.print(event);
        ControlFlow::Continue(())
    })?;
    drop(printer);
    if stats {
        let stats = loaded.harness.stats();
        for line in session::accounting(&stats, loaded.loading, started.elapsed()) {
            eprintln!("{line}");
        }
    }
    Ok(())
}

/// Prints a turn as it happens: the reply to standard output, and the
/// thought behind it, the tools it runs, and the note it writes along the
/// way to standard error.
#[derive(Default)]
struct Printer {
    /// Whether anything of the reply has been printed, so that the blank
    /// lines the model opens with are left out.
    replied: bool,
    /// Whether standard error is part way through a line of thought.
    thinking: bool,
    /// The plan as last printed.
    plan: String,
}

impl Printer {
    fn print(&mut self, event: Event) {
        if let Some(notice) = event.notice() {
            self.end_thought();
            eprintln!("[{notice}]");
            return;
        }
        match event {
            Event::Thought(text) | Event::Note(text) => {
                let text = if self.thinking {
                    text.as_str()
                } else {
                    text.trim_start()
                };
                if !text.is_empty() {
                    eprint!("{text}");
                    let _ = io::stderr().flush();
                    self.thinking = true;
                }
            }
            Event::Text(text) => {
                self.end_thought();
                let text = if self.replied {
                    text.as_str()
                } else {
                    text.trim_start()
                };
                if !text.is_empty() {
                    print!("{text}");
                    let _ = io::stdout().flush();
                    self.replied = true;
                }
            }
            Event::Call { name, detail } => {
                self.end_thought();
                eprintln!("{name}({detail})");
            }
            // The output follows in full once the command ends.
            Event::Progress(_) => {}
            Event::Output(output) => eprintln!("{output}"),
            Event::Plan(plan) => {
                // Not for what is known of a step alone: the calls that
                // add to it are printed as they are.
                let plan = plan.brief();
                if plan != self.plan {
                    self.end_thought();
                    eprintln!("[plan]\n{plan}");
                    self.plan = plan;
                }
            }
            Event::Token | Event::Cut | Event::Compacting | Event::Compacted { .. } => {}
        }
    }

    /// Ends the line of thought being printed, if there is one.
    fn end_thought(&mut self) {
        if self.thinking {
            eprintln!();
            self.thinking = false;
        }
    }
}

impl Drop for Printer {
    /// Ends the reply with a newline, as a command's output should end.
    fn drop(&mut self) {
        self.end_thought();
        if self.replied {
            println!();
        }
    }
}
