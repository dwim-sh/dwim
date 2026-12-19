//! What dwim tells the terminal it runs in of what it is doing, for the
//! terminal to show where dwim itself is not on screen: on a tab, in a
//! multiplexer's status line, as a notification. Three escape sequences
//! carry it, and a terminal that does not know one ignores it:
//!
//! - The Program Status Protocol, OSC 7501
//!   (<https://www.superlogical.com/rex/docs/build/program-status>): the
//!   state dwim is in, a line of what it is at, and how far along it is.
//!   The terminal keeps it as a record, and drops the record of work under
//!   way when the program exits.
//! - OSC 9;4, ConEmu's progress bar: busy, a percentage, paused, or
//!   failed, for the terminals that know no more. It goes only to the
//!   terminals known to take it: OSC 9 alone is iTerm2's notification, and
//!   a terminal that knows only that shows the rest as the notification's
//!   text. Nothing takes the bar down when a program is killed, so only a
//!   program that outlives its work, as the shell does, puts one up.
//! - OSC 2, the title, with the one before it put aside and brought back
//!   (XTWINOPS 22 and 23).

use std::env;

use base64::{Engine, engine::general_purpose::STANDARD};

/// What brings back the title [`title`] put aside.
pub const UNTITLE: &str = "\x1b[23;2t";

/// The name dwim reports under.
const APP: &str = "dwim";

/// Most characters of a report's message: a line a tab has room for.
const MESSAGE: usize = 120;

/// What takes the progress bar down.
const NO_BAR: &str = "\x1b]9;4;0;0\x1b\\";

/// What dwim is doing, as the terminal is told.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub state: State,
    /// How far along the work is, in percent, where that is known.
    pub progress: Option<u8>,
    /// What dwim is doing, waiting for, done with, or failed at. The
    /// terminal is told the first line of it.
    pub message: String,
}

/// The state dwim is in.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum State {
    /// At rest, waiting for the user's next message.
    #[default]
    Idle,
    Working,
    /// Finished a piece of work the user has not seen yet.
    Done,
    /// Unable to go on until the user does something.
    Blocked(Need),
    /// Failed and stopped.
    Error,
}

/// What a blocked dwim needs of the user.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Need {
    /// To sign in.
    Auth,
}

/// Tells the terminal what dwim is doing, each thing once.
pub struct Reporter {
    /// Whether the terminal takes OSC 9;4.
    bar: bool,
    /// What the terminal was last told, and the progress bar it was last
    /// given.
    told: Option<Report>,
    shown: String,
}

impl Reporter {
    /// A reporter to the terminal the environment says dwim runs in.
    pub fn new() -> Self {
        Self::with_bar(takes_bar())
    }

    /// A reporter of the status alone, for a program that exits with its
    /// work and so cannot take a progress bar down.
    pub fn without_bar() -> Self {
        Self::with_bar(false)
    }

    fn with_bar(bar: bool) -> Self {
        Self {
            bar,
            told: None,
            shown: NO_BAR.to_string(),
        }
    }

    /// What to write to the terminal to tell it of `report`: nothing, if
    /// that is what it was last told.
    pub fn tell(&mut self, report: &Report) -> String {
        let busy = matches!(report.state, State::Working | State::Blocked(_));
        let report = Report {
            state: report.state,
            progress: report
                .progress
                .filter(|_| busy)
                .map(|percent| percent.min(100)),
            message: line(&report.message),
        };
        if self.told.as_ref() == Some(&report) {
            return String::new();
        }
        let mut told = status(&report);
        if self.bar {
            let bar = bar(&report);
            if bar != self.shown {
                told.push_str(&bar);
                self.shown = bar;
            }
        }
        self.told = Some(report);
        told
    }

    /// What to write to the terminal as dwim leaves it: the record of what
    /// it was doing removed, and the progress bar taken down.
    pub fn leave(&self) -> String {
        let bar = if self.bar { NO_BAR } else { "" };
        format!("\x1b]7501;state=clear\x1b\\{bar}")
    }
}

impl Default for Reporter {
    fn default() -> Self {
        Self::new()
    }
}

/// What sets the terminal's title to `title`, with the title it had put
/// aside for [`UNTITLE`] to bring back.
pub fn title(title: &str) -> String {
    format!("\x1b[22;2t\x1b]2;{}\x1b\\", printable(title))
}

/// Whether the terminal the environment tells of takes OSC 9;4. Rex,
/// Ghostty and Windows Terminal show it. tmux keeps it for its formats and
/// passes it on to a terminal that shows it, and a tmux too old to know it
/// drops it.
fn takes_bar() -> bool {
    let set = |name: &str| env::var_os(name).is_some_and(|value| !value.is_empty());
    set("TMUX")
        || set("WT_SESSION")
        || matches!(env::var("TERM_PROGRAM").as_deref(), Ok("rex" | "ghostty"))
}

/// `report` as a report of the Program Status Protocol. A report replaces
/// the one before it whole, so each carries all there is to say.
fn status(report: &Report) -> String {
    let (state, kind) = match report.state {
        State::Idle => ("idle", ""),
        State::Working => ("working", ""),
        State::Done => ("done", ""),
        State::Blocked(Need::Auth) => ("blocked", ":kind=auth"),
        State::Error => ("error", ""),
    };
    let mut body = format!("state={state}{kind}:app={APP}");
    if let Some(percent) = report.progress {
        body.push_str(&format!(":progress={percent}"));
    }
    if !report.message.is_empty() {
        body.push_str(&format!(":msg={}", STANDARD.encode(&report.message)));
    }
    format!("\x1b]7501;{body}\x1b\\")
}

/// `report` as a progress bar: none at rest, one that fills as the work
/// goes, or runs with no end where there is no saying how far along it is,
/// and a whole one, paused or failed, where dwim waits or has failed.
fn bar(report: &Report) -> String {
    let (state, percent) = match (report.state, report.progress) {
        (State::Idle | State::Done, _) => return NO_BAR.to_string(),
        (State::Working, Some(percent)) => (1, percent),
        (State::Working, None) => (3, 0),
        (State::Blocked(_), percent) => (4, percent.unwrap_or(100)),
        (State::Error, _) => (2, 100),
    };
    format!("\x1b]9;4;{state};{percent}\x1b\\")
}

/// The first line of `text` that says anything, as a line a tab has room
/// for.
fn line(text: &str) -> String {
    let line = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default();
    let line = printable(line);
    if line.chars().count() <= MESSAGE {
        return line;
    }
    let mut short: String = line.chars().take(MESSAGE - 1).collect();
    short.push('…');
    short
}

/// `text` with a space for each control character: a terminal refuses a
/// report with one in its message, and one in a title ends the title.
fn printable(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn working(message: &str, progress: Option<u8>) -> Report {
        Report {
            state: State::Working,
            progress,
            message: message.to_string(),
        }
    }

    /// The message a report carries, decoded.
    fn message(told: &str) -> String {
        let encoded = told
            .split_once(":msg=")
            .and_then(|(_, rest)| rest.split_once('\x1b'))
            .map(|(encoded, _)| encoded)
            .unwrap();
        String::from_utf8(STANDARD.decode(encoded).unwrap()).unwrap()
    }

    #[test]
    fn tells_the_terminal_only_of_what_has_changed() {
        // The shell reports where it is many times a second.
        let mut reporter = Reporter::with_bar(true);
        assert!(!reporter.tell(&working("Run the tests", None)).is_empty());
        assert!(reporter.tell(&working("Run the tests", None)).is_empty());
        // The bar is told of again only when it would look different.
        let told = reporter.tell(&working("Fix what fails", None));
        assert!(told.contains("7501;") && !told.contains("]9;4;"));
        let told = reporter.tell(&working("Fix what fails", Some(50)));
        assert!(told.contains("progress=50") && told.contains("]9;4;1;50"));
    }

    #[test]
    fn puts_a_bar_up_only_where_the_terminal_takes_one() {
        let mut reporter = Reporter::with_bar(false);
        let told = reporter.tell(&working("", Some(10)));
        assert!(told.contains("7501;") && !told.contains("]9;"));
        assert!(!reporter.leave().contains("]9;"));
    }

    #[test]
    fn reports_a_message_the_terminal_will_not_refuse() {
        // A terminal discards a report whose message has a control
        // character in it, or is longer than it stores.
        let mut reporter = Reporter::with_bar(false);
        let told = reporter.tell(&working("\n  fix the\ttests\x1b[0m\nand more", None));
        assert_eq!(message(&told), "fix the tests [0m");
        let told = reporter.tell(&working(&"é".repeat(5000), None));
        assert_eq!(message(&told).chars().count(), MESSAGE);
        assert!(told.len() < 4096);
    }
}
