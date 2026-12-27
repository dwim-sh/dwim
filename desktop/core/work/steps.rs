//! What an agent does, told in few lines: a sentence for each step, and
//! whether it came out. The sentences are the agent's own, said before it
//! acts; for a step it said nothing of, it is what it did.

use crate::work::{Event, Kind};

/// One thing the agent set out to do.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Step {
    /// What it said, or what it did if it said nothing.
    pub text: String,
    /// Whether it did anything yet. The last thing it says, with nothing
    /// done after it, is its answer.
    pub acted: bool,
    /// How the last command of it ended; none if none did.
    pub ok: Option<bool>,
}

/// The steps since something was asked.
#[derive(Default)]
pub struct Steps {
    steps: Vec<Step>,
    /// Whether the agent has said what the last one is.
    said: bool,
    /// How much what the last one did tells of it, if it is not said.
    weight: u8,
}

impl Steps {
    /// Takes in what the agent did. Returns the last step and its place
    /// among them, if it is not what it was. What the agent says is only a
    /// step once it acts on it.
    pub fn hear(&mut self, event: &Event) -> Option<(usize, &Step)> {
        match event {
            Event::Said { text } => {
                if self.steps.last().is_none_or(|step| step.acted) {
                    if text.trim().is_empty() {
                        return None;
                    }
                    self.begin();
                }
                self.said = true;
                self.steps.last_mut()?.text.push_str(text);
                return None;
            }
            Event::Doing { kind, what, file } => {
                // What comes after a command that failed is another step.
                let failed = self.steps.last().is_some_and(|step| step.ok == Some(false));
                if self.steps.is_empty() || (failed && *kind == Kind::Other) {
                    self.begin();
                }
                let said = self.said;
                let (weight, words) = words(*kind, what, file.as_deref());
                let more = !said && weight > self.weight;
                if more {
                    self.weight = weight;
                }
                let step = self.steps.last_mut()?;
                if step.acted && !more {
                    return None;
                }
                step.acted = true;
                if more {
                    step.text = words;
                }
            }
            Event::Ran { ok } => self.steps.last_mut()?.ok = Some(*ok),
            _ => return None,
        }
        let at = self.steps.len() - 1;
        self.steps.last().map(|step| (at, step))
    }

    fn begin(&mut self) {
        self.steps.push(Step::default());
        self.said = false;
        self.weight = 0;
    }
}

/// What a step did, in words, and how much that tells of it.
fn words(kind: Kind, what: &str, file: Option<&str>) -> (u8, String) {
    let what = what.lines().next().unwrap_or_default();
    let place = file.unwrap_or(what);
    match kind {
        Kind::Other => (0, String::new()),
        Kind::Search => (1, format!("Searching for {what}")),
        Kind::Read => (1, format!("Reading {place}")),
        Kind::Run => (2, format!("Running {what}")),
        Kind::Write => (3, format!("Changing {place}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(text: &str) -> Event {
        Event::Said { text: text.into() }
    }

    fn doing(kind: Kind, what: &str) -> Event {
        Event::Doing {
            kind,
            what: what.into(),
            file: None,
        }
    }

    fn told(events: &[Event]) -> Vec<(String, bool, Option<bool>)> {
        let mut steps = Steps::default();
        for event in events {
            steps.hear(event);
        }
        let told = steps.steps.into_iter();
        told.map(|step| (step.text, step.acted, step.ok)).collect()
    }

    #[test]
    fn what_is_said_before_acting_is_the_step_and_what_is_said_last_the_answer() {
        let steps = told(&[
            said("I add "),
            said("the note."),
            doing(Kind::Other, "Running code"),
            doing(Kind::Write, "a.rs"),
            doing(Kind::Run, "cargo test"),
            Event::Ran { ok: true },
            said("It is done."),
        ]);
        let expected = [
            ("I add the note.".to_string(), true, Some(true)),
            ("It is done.".to_string(), false, None),
        ];
        assert_eq!(steps, expected);
    }

    #[test]
    fn a_step_nothing_is_said_of_is_what_it_did_and_one_that_failed_has_another_after_it() {
        let steps = told(&[
            doing(Kind::Other, "Running code"),
            doing(Kind::Read, "a.rs"),
            doing(Kind::Write, "a.rs"),
            doing(Kind::Run, "cargo test"),
            Event::Ran { ok: false },
            // What was changed is put back.
            doing(Kind::Write, "a.rs"),
            doing(Kind::Other, "Running code"),
            doing(Kind::Run, "cargo build"),
        ]);
        let expected = [
            ("Changing a.rs".to_string(), true, Some(false)),
            ("Running cargo build".to_string(), true, None),
        ];
        assert_eq!(steps, expected);
    }
}
