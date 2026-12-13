//! The monitor: it watches the calls of a turn for the signs of an agent
//! going round in circles, a call that returns what it returned before,
//! the same error again and again, a reply with only a thought, or a call
//! with no arguments, and says how firmly the model should be steered off
//! it, more firmly each time a sign comes back before the work moves on.

use std::{
    collections::{HashSet, VecDeque, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
};

use serde_json::Value;

use crate::tools::python;

/// How many of the latest calls a call is compared with.
const WINDOW: usize = 12;

/// How many earlier calls among the latest must have run into an error
/// for the same one again to be a sign.
const ERRORS: usize = 2;

/// Most characters of the line that names an error, by which errors are
/// told apart.
const ERROR_LINE: usize = 160;

/// A sign of an agent going round in circles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    Repeat,
    SameError,
    IdleThought,
    NoArguments,
}

impl Signal {
    /// The sign's name, as the transcript records it.
    pub fn name(self) -> &'static str {
        match self {
            Signal::Repeat => "repeat",
            Signal::SameError => "same error",
            Signal::IdleThought => "idle thought",
            Signal::NoArguments => "no arguments",
        }
    }
}

/// A sign seen, and how many signs have been seen since the work last
/// moved on, the sign's level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fired {
    pub signal: Signal,
    pub level: usize,
}

/// What is done about a sign: a note added to the call's result, or the
/// turn's tools taken away and the model asked for an account.
pub enum Step {
    Note(String),
    Stop(String),
}

impl Fired {
    /// What is done about the sign at its level, `alone` when no one is
    /// there to answer, so that the tools are taken away only later.
    pub fn step(self, alone: bool) -> Option<Step> {
        let what = match self.signal {
            Signal::Repeat => "This call returned the same as one you made a few calls ago",
            Signal::SameError => "This is the same error that earlier calls ran into",
            Signal::IdleThought | Signal::NoArguments => return None,
        };
        let note = |text: String| {
            Some(Step::Note(format!(
                "<system-reminder>{text}</system-reminder>"
            )))
        };
        match self.level {
            0 => None,
            1 => note(format!(
                "{what}. Use what you have rather than running it again."
            )),
            2 | 4 => note(format!(
                "{what}, and you have been getting nowhere for a while: what you are doing is not working. Try a different way, not a variation of the same one: read the code or the error closely, or check what you have been taking for granted."
            )),
            3 if alone => note(format!(
                "{what}. You are going round in circles. Before your next call, say in a few sentences what you are trying to do, what you have tried, why it has not worked, and the different thing you will try next; then do that."
            )),
            3 => Some(Step::Stop(format!(
                "You have been going round in circles. {what}. The tools are off until the user's next message. Reply with what you are trying to do, what you have tried and why it has not worked, and what you need from the user to go on, in a few sentences."
            ))),
            _ => Some(Step::Stop(format!(
                "You have been going round in circles. {what}. The tools are off for now. Reply with what you have done, what you found, and what remains, in a few sentences."
            ))),
        }
    }
}

/// The latest calls of a turn, every output seen in it, and the level
/// the signs have reached.
#[derive(Default)]
pub struct Monitor {
    recent: VecDeque<Seen>,
    outputs: HashSet<u64>,
    level: usize,
}

/// What is kept of a call: its name and arguments, its output, and the
/// line that names its error, if it failed.
struct Seen {
    call: u64,
    output: u64,
    error: Option<String>,
}

impl Monitor {
    /// Watches a call that returned `output`, `changed` if it changed a
    /// file, and says the sign it shows, if it shows one. A call that
    /// changed a file, or returned something new without failing, puts
    /// the level back to nothing.
    pub fn call(
        &mut self,
        name: &str,
        arguments: &Value,
        output: &str,
        changed: bool,
    ) -> Option<Fired> {
        if arguments.as_object().is_none_or(|fields| fields.is_empty()) {
            return Some(Fired {
                signal: Signal::NoArguments,
                level: self.level,
            });
        }
        let seen = Seen {
            call: hash(&(name, arguments.to_string())),
            output: hash(&output),
            error: failed(output).then(|| error_line(output)).flatten(),
        };
        let signal = self.signal(&seen);
        let new = self.outputs.insert(seen.output);
        if self.recent.len() == WINDOW {
            self.recent.pop_front();
        }
        self.recent.push_back(seen);
        match signal {
            Some(signal) => Some(self.raise(signal)),
            None => {
                if changed || (new && !failed(output)) {
                    self.level = 0;
                }
                None
            }
        }
    }

    /// Notes a reply with only a thought in it.
    pub fn idle(&mut self) -> Fired {
        self.raise(Signal::IdleThought)
    }

    /// Forgets the calls seen, for a new turn.
    pub fn clear(&mut self) {
        self.recent.clear();
        self.level = 0;
    }

    /// The sign a call shows against the latest ones: the same call with
    /// the same output, or an error the latest ones ran into enough.
    fn signal(&self, seen: &Seen) -> Option<Signal> {
        if self
            .recent
            .iter()
            .any(|earlier| earlier.call == seen.call && earlier.output == seen.output)
        {
            return Some(Signal::Repeat);
        }
        let error = seen.error.as_ref()?;
        let times = self
            .recent
            .iter()
            .filter(|earlier| earlier.error.as_ref() == Some(error))
            .count();
        (times >= ERRORS).then_some(Signal::SameError)
    }

    /// Raises the level for a sign seen.
    fn raise(&mut self, signal: Signal) -> Fired {
        self.level += 1;
        Fired {
            signal,
            level: self.level,
        }
    }
}

/// Whether a call's output says it failed: its command exited with
/// another code than zero, it was killed, the tool said it could not run
/// it, or a python call's code raised an error.
fn failed(output: &str) -> bool {
    let end = output.trim_end();
    match end
        .strip_suffix(']')
        .and_then(|rest| rest.rsplit_once("[exit code "))
    {
        Some((_, code)) => code != "0",
        None => {
            output.starts_with("error")
                || output.contains("[killed after")
                || output.contains(python::TRACEBACK)
        }
    }
}

/// The last line of `output` that names an error, with its numbers
/// taken out, so that the same error at another line or time is the same.
fn error_line(output: &str) -> Option<String> {
    const MARKS: [&str; 7] = [
        "error",
        "Error",
        "ERROR",
        "Traceback",
        "No such",
        "not found",
        "denied",
    ];
    let line = output
        .lines()
        .rfind(|line| MARKS.iter().any(|mark| line.contains(mark)))?;
    Some(
        line.trim()
            .chars()
            .map(|c| if c.is_ascii_digit() { 'N' } else { c })
            .take(ERROR_LINE)
            .collect(),
    )
}

/// A hash of `value`, to compare what is seen without keeping it.
fn hash(value: &impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn bash(command: &str) -> Value {
        json!({ "command": command })
    }

    #[test]
    fn fires_on_a_call_that_returns_what_it_returned_before() {
        let mut monitor = Monitor::default();
        assert_eq!(
            monitor.call("bash", &bash("ls"), "a\n[exit code 0]", false),
            None
        );
        assert_eq!(
            monitor.call("bash", &bash("ls"), "a\n[exit code 0]", false),
            Some(Fired {
                signal: Signal::Repeat,
                level: 1
            })
        );
        assert_eq!(
            monitor.call("bash", &bash("ls"), "a\n[exit code 0]", false),
            Some(Fired {
                signal: Signal::Repeat,
                level: 2
            })
        );
    }

    #[test]
    fn lets_a_call_whose_output_changed_go_as_polling() {
        let mut monitor = Monitor::default();
        for line in ["building 10%", "building 60%", "done"] {
            assert_eq!(
                monitor.call(
                    "bash",
                    &bash("tail -1 log"),
                    &format!("{line}\n[exit code 0]"),
                    false
                ),
                None
            );
        }
    }

    #[test]
    fn fires_on_calls_that_take_turns_over_and_over() {
        let mut monitor = Monitor::default();
        let steps = [("make", "x\n[exit code 0]"), ("run", "y\n[exit code 0]")];
        let mut fired = Vec::new();
        for _ in 0..3 {
            for (command, output) in steps {
                fired.push(monitor.call("bash", &bash(command), output, false));
            }
        }
        assert_eq!(fired[..2], [None, None]);
        assert!(fired[2..].iter().all(|fired| fired.is_some()));
    }

    #[test]
    fn fires_on_the_same_error_from_different_commands() {
        let mut monitor = Monitor::default();
        let error = |n: usize| format!("line {n}\nImportError: no module named foo\n[exit code 1]");
        assert_eq!(
            monitor.call("bash", &bash("python a.py"), &error(1), false),
            None
        );
        assert_eq!(
            monitor.call("bash", &bash("python b.py"), &error(2), false),
            None
        );
        assert_eq!(
            monitor.call("bash", &bash("python c.py"), &error(3), false),
            Some(Fired {
                signal: Signal::SameError,
                level: 1
            })
        );
    }

    #[test]
    fn starts_over_once_a_file_changes() {
        let mut monitor = Monitor::default();
        monitor.call("bash", &bash("ls"), "a\n[exit code 0]", false);
        monitor.call("bash", &bash("ls"), "a\n[exit code 0]", false);
        monitor.call("edit", &json!({ "path": "a" }), "edited a", true);
        assert_eq!(
            monitor.call("bash", &bash("cat a"), "b\n[exit code 0]", false),
            None
        );
        assert_eq!(
            monitor.idle(),
            Fired {
                signal: Signal::IdleThought,
                level: 1
            }
        );
    }

    #[test]
    fn steps_up_from_a_note_to_stopping_the_turn() {
        let fired = |level| Fired {
            signal: Signal::Repeat,
            level,
        };
        assert!(matches!(fired(1).step(true), Some(Step::Note(_))));
        assert!(matches!(fired(2).step(true), Some(Step::Note(_))));
        assert!(matches!(fired(3).step(true), Some(Step::Note(_))));
        assert!(matches!(fired(3).step(false), Some(Step::Stop(_))));
        assert!(matches!(fired(5).step(true), Some(Step::Stop(_))));
        let idle = Fired {
            signal: Signal::IdleThought,
            level: 5,
        };
        assert!(idle.step(true).is_none());
    }

    #[test]
    fn keeps_a_call_without_arguments_apart_from_being_stuck() {
        let mut monitor = Monitor::default();
        for _ in 0..3 {
            assert_eq!(
                monitor.call(
                    "bash",
                    &json!({}),
                    "error: bash needs a 'command' string",
                    false
                ),
                Some(Fired {
                    signal: Signal::NoArguments,
                    level: 0
                })
            );
        }
    }
}
