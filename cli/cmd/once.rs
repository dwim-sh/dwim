//! Answering one prompt and exiting, without the shell.
//!
//! The model's reply goes to standard output and nothing else does, so that
//! a script can read the reply on its own. A prompt starting with `/` and
//! a skill's name invokes it with any following arguments; other prompts,
//! including paths, are sent as they are. Getting ready, what the model is
//! thinking, the commands it runs, and what they printed all go to standard
//! error.
//!
//! What the model writes and what its commands print is not dwim's own
//! text: a file the model reads back, or a reply written under the
//! influence of one, can hold escape sequences, which on a terminal retitle
//! it, write the clipboard, or draw over what dwim printed before. So a
//! stream that is a terminal is given the text without its control
//! characters, as the shell draws it. A stream that is a file or a pipe is
//! given the text as it is, since whatever reads it there is owed every
//! byte.

use std::{
    borrow::Cow,
    env,
    error::Error,
    io::{self, IsTerminal, Write},
    ops::ControlFlow,
    path::Path,
    time::Instant,
};

use dwim::{
    harness::{Event, Transcript},
    skills::{self, Skill},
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
/// where the time went, if `stats` asks for it. The user's own server is
/// asked what it serves first, unless the command line named the model,
/// and what it said goes to standard error.
fn answer(
    settings: &Settings,
    prompt: &str,
    stats: bool,
    transcript: Option<&Path>,
) -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let mut settings = settings.clone();
    settings.skills = skills::find(&env::current_dir()?).skills;
    let message = message(prompt, &settings.skills)?;
    if let Some(note) = session::follow_server(&mut settings) {
        eprintln!("{note}");
    }
    let log = Transcript::open(transcript)?;
    let transcript = log.path().map(Path::to_path_buf);
    let mut stderr = Stderr::new();
    let mut loaded = session::load(&settings, log, move |status| stderr.report(&status))?;
    if let Some(path) = transcript {
        eprintln!("transcript in {}", path.display());
    }
    // No one is here to answer the model, so it goes on by itself.
    loaded.harness.set_auto(true);
    let mut printer = Printer::new();
    loaded.harness.send(&message, |event| {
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

/// Expands `/name [arguments]` when `name` matches one of `skills`, or
/// returns `prompt` unchanged.
fn message(prompt: &str, skills: &[Skill]) -> Result<String, String> {
    let Some(rest) = prompt.strip_prefix('/') else {
        return Ok(prompt.to_string());
    };
    let (name, arguments) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    if !skills.iter().any(|skill| skill.name == name) {
        return Ok(prompt.to_string());
    }
    skills::invoke(skills, name, arguments.trim())
}

/// Prints a turn as it happens: the reply to standard output, and the
/// thought behind it, the tools it runs, and the note it writes along the
/// way to standard error.
struct Printer {
    /// Whether standard output is a terminal, and whether standard error
    /// is: one that is gets text without its control characters.
    terminals: (bool, bool),
    /// Whether anything of the reply has been printed, so that the blank
    /// lines the model opens with are left out.
    replied: bool,
    /// Whether standard error is part way through a line of thought.
    thinking: bool,
    /// The plan as last printed.
    plan: String,
}

impl Printer {
    fn new() -> Self {
        Self {
            terminals: (io::stdout().is_terminal(), io::stderr().is_terminal()),
            replied: false,
            thinking: false,
            plan: String::new(),
        }
    }

    fn print(&mut self, event: Event) {
        let (out, err) = self.terminals;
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
                    eprint!("{}", shown(text, err));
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
                    print!("{}", shown(text, out));
                    let _ = io::stdout().flush();
                    self.replied = true;
                }
            }
            Event::Call { name, detail } => {
                self.end_thought();
                eprintln!("{name}({})", shown(&detail, err));
            }
            // The output follows in full once the command ends.
            Event::Progress(_) => {}
            Event::Output(output) => eprintln!("{}", shown(&output, err)),
            Event::Plan(plan) => {
                // Not for what is known of a step alone: the calls that
                // add to it are printed as they are.
                let plan = plan.brief();
                if plan != self.plan {
                    self.end_thought();
                    eprintln!("[plan]\n{}", shown(&plan, err));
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

/// `text` as a stream is given it: as it is, unless the stream is a
/// `terminal`, which gets it without its control characters, the escape
/// that starts a sequence and the carriage return that writes over a line
/// among them. Line ends and tabs stay.
fn shown(text: &str, terminal: bool) -> Cow<'_, str> {
    let unsafe_on_a_terminal = |c: char| c.is_control() && c != '\n' && c != '\t';
    if terminal && text.contains(unsafe_on_a_terminal) {
        Cow::Owned(text.chars().filter(|&c| !unsafe_on_a_terminal(c)).collect())
    } else {
        Cow::Borrowed(text)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn sends_a_skill_or_the_prompt_as_it_is() {
        let dir = std::env::temp_dir().join(format!("dwim-once-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("SKILL.md"),
            "---\nname: greet\ndescription: Greets.\n---\nSay hello.\n",
        )
        .unwrap();
        let skills = [Skill {
            name: "greet".into(),
            description: "Greets.".into(),
            dir: dir.clone(),
        }];
        let sent = message("/greet Pekka", &skills).unwrap();
        assert!(sent.starts_with("<skill name=\"greet\""));
        assert!(sent.ends_with("\n\nPekka"));
        for prompt in [
            "fix the build",
            "/etc/nginx/nginx.conf has a syntax error, fix it",
            "/gret Pekka",
        ] {
            assert_eq!(message(prompt, &skills).unwrap(), prompt);
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_terminal_is_not_given_escape_sequences() {
        // Sets the clipboard, retitles the window, and writes over the line.
        let text = "ok\x1b]52;c;ZXZpbA==\x07\x1b]0;title\x07\rdone\u{9b}2J\n\tnext\r\n";
        let shown = shown(text, true);
        assert_eq!(shown, "ok]52;c;ZXZpbA==]0;titledone2J\n\tnext\n");
    }

    #[test]
    fn a_file_or_a_pipe_is_given_every_byte() {
        let text = "\x1b[31mred\x1b[0m\r\n";
        assert_eq!(shown(text, false), text);
    }
}
