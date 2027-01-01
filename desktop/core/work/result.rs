//! What a program prints, and what the user wants it to print. The user
//! says what to change by changing that text; the agent then changes the
//! code until the program prints it.

use std::{
    io::Read,
    os::unix::process::CommandExt,
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

/// Longest a command may take.
const LONGEST: Duration = Duration::from_secs(300);

/// Most lines that are taken of what it prints.
const MOST: usize = 1_000;

/// What a command printed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Printed {
    pub text: String,
    /// Whether it ended as it should.
    pub ok: bool,
}

/// What a command is to print.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Wanted {
    pub command: String,
    /// What it printed when the user changed that.
    pub before: String,
    /// What the user made of it.
    pub wanted: String,
}

/// A line of a result.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Row {
    pub state: State,
    pub text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// As it was, and as it should be.
    Same,
    /// The user wrote it, and the program prints it.
    True,
    /// It should be printed and is not.
    Wanted,
    /// It is still printed and should not be.
    Old,
    /// It is printed, was not before, and nobody asked for it.
    New,
    /// It was printed and is not any more, and nobody asked for that.
    Gone,
}

/// Runs `command`, unless `stop` is set before it ends.
pub fn run(mut command: Command, stop: &Arc<AtomicBool>) -> Result<Printed, String> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    let mut child = command.spawn().map_err(|e| e.to_string())?;
    let read = |mut from: Box<dyn Read + Send>| {
        thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = from.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        })
    };
    let output = child.stdout.take().map(|from| read(Box::new(from)));
    let errors = child.stderr.take().map(|from| read(Box::new(from)));
    let since = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break status;
        }
        let late = since.elapsed() > LONGEST;
        if late || stop.load(Ordering::Relaxed) {
            // SAFETY: the group is that of the child, which was not waited
            // for yet, so its number is not another's.
            unsafe { libc::killpg(child.id() as i32, libc::SIGKILL) };
            let _ = child.wait();
            return Err(if late {
                format!("It did not end in {} minutes", LONGEST.as_secs() / 60)
            } else {
                "Stopped".to_string()
            });
        }
        thread::sleep(Duration::from_millis(20));
    };
    let text = |from: Option<thread::JoinHandle<String>>| {
        from.and_then(|reader| reader.join().ok())
            .unwrap_or_default()
    };
    let (output, errors) = (text(output), text(errors));
    let ok = status.success();
    // What builders tell on the way is not the result, unless it is all
    // there is, or says what went wrong.
    let text = if output.trim().is_empty() {
        errors
    } else if ok {
        output
    } else {
        format!("{}\n{errors}", output.trim_end())
    };
    Ok(Printed {
        text: clean(&text),
        ok,
    })
}

/// `text` without what colours it in a terminal, the blank lines around
/// it, and what is after the first [`MOST`] lines.
fn clean(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            plain.push(c);
        } else if chars.next() == Some('[') {
            chars.by_ref().find(|c| ('@'..='~').contains(c));
        }
    }
    let lines: Vec<&str> = plain.lines().map(str::trim_end).take(MOST).collect();
    lines.join("\n").trim_matches('\n').to_string()
}

impl Wanted {
    /// What the agent is asked.
    pub fn request(&self) -> String {
        let changes = align(&self.before, &self.wanted, |a, b| a == b);
        let diff: Vec<String> = changes
            .iter()
            .filter(|(sign, _)| *sign != ' ')
            .map(|(sign, line)| format!("{sign}{line}"))
            .collect();
        format!(
            "This command, run at the top of the project:\n\n```\n{}\n```\n\nprints:\n\n\
             ```\n{}\n```\n\nThe user typed over a part of that to show what they want, `-` \
             being what was there and `+` what they made of it:\n\n```diff\n{}\n```\n\n\
             Change the project so that the command prints the lines with `+`. They are one \
             example of a rule. That the user did not type over the other lines says nothing \
             about those: they expect you to see which are of the same kind, and to have the \
             rule hold for them too. So take the plainest rule a person would mean, with no \
             bounds or exceptions that serve only to keep other lines as they were. The app \
             shows the user which other lines changed, and they decide. Do not write these very \
             lines into the program, or change what the command reads. The app runs the command \
             again after each of your steps, and shows which lines have come true. When you are \
             done, say only the rule, in one short sentence.",
            self.command,
            self.before,
            diff.join("\n")
        )
    }

    /// How what is printed `now` compares to what is wanted.
    pub fn rows(&self, now: &str) -> Vec<Row> {
        let before: Vec<&str> = self.before.lines().collect();
        // The lines of the wanted text that the user did not write.
        let kept: Vec<bool> = align(&self.before, &self.wanted, |a, b| a == b)
            .iter()
            .filter(|(sign, _)| *sign != '-')
            .map(|(sign, _)| *sign == ' ')
            .collect();
        let mut at = 0;
        let rows = align(now, &self.wanted, |a, b| {
            a == b || (before.contains(&b) && untimed(a) == untimed(b))
        });
        rows.into_iter()
            .map(|(sign, line)| {
                let state = match sign {
                    '-' if before.contains(&line) => State::Old,
                    '-' => State::New,
                    sign => {
                        at += 1;
                        match (sign, kept[at - 1]) {
                            ('+', true) => State::Gone,
                            ('+', _) => State::Wanted,
                            (_, true) => State::Same,
                            _ => State::True,
                        }
                    }
                };
                Row {
                    state,
                    text: line.to_string(),
                }
            })
            .collect()
    }
}

/// `line` without how long something took, which is never the same twice.
fn untimed(line: &str) -> String {
    let words = line.split(' ').map(|word| {
        let inner = word.trim_matches(|c: char| !c.is_alphanumeric());
        let timed = ["ms", "µs", "ns", "s"].iter().any(|unit| {
            let number = inner.strip_suffix(unit);
            number.is_some_and(|number| number.parse::<f64>().is_ok())
        });
        if timed { "" } else { word }
    });
    words.collect::<Vec<_>>().join(" ")
}

/// The lines of both texts in order, each with ` ` if it is in both, `-` if
/// only in `from` and `+` if only in `to`. A line in both is that of
/// `from`.
fn align<'a>(
    from: &'a str,
    to: &'a str,
    same: impl Fn(&str, &str) -> bool,
) -> Vec<(char, &'a str)> {
    let (from, to): (Vec<&str>, Vec<&str>) = (from.lines().collect(), to.lines().collect());
    // How many lines the rests from each place on have in common.
    let mut common = vec![vec![0u32; to.len() + 1]; from.len() + 1];
    for a in (0..from.len()).rev() {
        for b in (0..to.len()).rev() {
            common[a][b] = if same(from[a], to[b]) {
                common[a + 1][b + 1] + 1
            } else {
                common[a + 1][b].max(common[a][b + 1])
            };
        }
    }
    let (mut a, mut b) = (0, 0);
    let mut lines = Vec::new();
    while a < from.len() || b < to.len() {
        if a < from.len() && b < to.len() && same(from[a], to[b]) {
            lines.push((' ', from[a]));
            (a, b) = (a + 1, b + 1);
        } else if b == to.len() || (a < from.len() && common[a + 1][b] >= common[a][b + 1]) {
            lines.push(('-', from[a]));
            a += 1;
        } else {
            lines.push(('+', to[b]));
            b += 1;
        }
    }
    lines
}

/// What the agent `said` for the user to read, and the command it wants
/// them to see the result of, once it has named it.
pub fn shown(said: &str) -> (String, Option<String>) {
    let lines: Vec<&str> = said.lines().collect();
    let Some(start) = lines.iter().rposition(|line| line.trim() == "```show") else {
        return (said.to_string(), None);
    };
    let rest = &lines[start + 1..];
    let end = rest.iter().position(|line| line.trim() == "```");
    let command = end.map(|end| rest[..end].join("\n").trim().to_string());
    let after = end.map_or(&[][..], |end| &rest[end + 1..]);
    let text = [&lines[..start], after].concat().join("\n");
    (
        text.trim_end().to_string(),
        command.filter(|command| !command.is_empty()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wanted() -> Wanted {
        Wanted {
            command: "list".to_string(),
            before: "a\nb\ndone in 0.12s".to_string(),
            wanted: "a\nB\ndone in 0.12s".to_string(),
        }
    }

    fn states(now: &str) -> Vec<State> {
        let rows = wanted().rows(now);
        rows.into_iter().map(|row| row.state).collect()
    }

    #[test]
    fn a_line_comes_true_once_it_is_printed() {
        use State::*;
        assert_eq!(states("a\nb\ndone in 0.12s"), [Same, Old, Wanted, Same]);
        // It took longer, which nobody changed.
        assert_eq!(states("a\nB\ndone in 3.4s"), [Same, True, Same]);
        assert_eq!(states("a\nB\nmore\ndone in 1s"), [Same, True, New, Same]);
        assert_eq!(states("A\nB\ndone in 1s"), [New, Gone, True, Same]);
        assert_eq!(states(""), [Gone, Wanted, Gone]);
    }

    #[test]
    fn a_command_gives_what_it_printed_and_one_that_is_stopped_ends() {
        let shell = |line: &str| {
            let mut command = Command::new("/bin/sh");
            command.args(["-c", line]);
            command
        };
        let stop = Arc::new(AtomicBool::new(false));
        let printed = run(
            shell("echo building >&2; printf '\\033[31mred\\033[0m\\n\\n'"),
            &stop,
        );
        let red = Printed {
            text: "red".to_string(),
            ok: true,
        };
        assert_eq!(printed, Ok(red));
        let failed = run(shell("echo out; echo why >&2; exit 3"), &stop).unwrap();
        assert_eq!((failed.text.as_str(), failed.ok), ("out\nwhy", false));
        let since = Instant::now();
        stop.store(true, Ordering::Relaxed);
        assert!(run(shell("sleep 20 & wait"), &stop).is_err());
        assert!(since.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn the_command_to_show_is_taken_out_of_what_is_said() {
        let said = "Here it is.\n\n```show\npython3 a.py\n```\n";
        let command = Some("python3 a.py".to_string());
        assert_eq!(shown(said), ("Here it is.".to_string(), command));
        // While it is still being written, it is not shown either.
        let partly = "Here it is.\n\n```show\npyth";
        assert_eq!(shown(partly), ("Here it is.".to_string(), None));
        let code = "Run:\n\n```sh\nls\n```";
        assert_eq!(shown(code), (code.to_string(), None));
    }
}
