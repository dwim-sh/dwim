//! `python`: runs the model's code in a Python process that lives for the
//! session, so what one call defines the next can use. The process has
//! helpers for the work, written in `python/kernel.py`: `sh`, `edit` and
//! `write` ask this process to run the `bash`, `edit` and `write` tools,
//! the same ones the separate set has, over the pipe the code goes down;
//! `attempt` and `original` are made of them; `read`, `grep`, `outline`, `show` and `refs`
//! only read, and run in Python. It keeps every call's whole output in
//! `_out`. A call says back only what its code printed, and the value of
//! its last line when that is an expression.

use std::{
    env, fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError},
    },
    thread,
    time::Duration,
};

use serde_json::{Value, json};

use crate::tools::{Parameter, Signature, Tool, Tools, bash, optional_number, required};

pub const NAME: &str = "python";

/// Seconds a call's code may run when the call does not say.
pub const TIMEOUT: u64 = 120;

/// Most seconds a call's code may run, whatever the call says: the agent
/// waits for the code, so no call may hold it longer than a bash command
/// does before it goes on as a job. A longer command belongs in `sh`,
/// whose command goes on as a job past its timeout.
pub const LONGEST: u64 = bash::TIMEOUT;

/// Seconds past its own limit a call is waited for before the process is
/// taken to be stuck and is started again.
const GRACE: u64 = 15;

const KERNEL: &str = include_str!("python/kernel.py");

/// Python processes started so far by this one, to name each one's file.
static STARTED: AtomicUsize = AtomicUsize::new(0);

pub const TOOL: Tool = Tool {
    name: NAME,
    signature,
    changes: true,
    describe,
    run: |tools, arguments| {
        let code = required(arguments, NAME, "code")?;
        let timeout = optional_number(arguments, "timeout", "a number of seconds")?
            .unwrap_or(TIMEOUT)
            .clamp(1, LONGEST);
        tools.python_run(code, timeout)
    },
};

fn signature() -> Signature {
    Signature {
        description: "Run Python code in the Python process kept for the session, in the working directory. What earlier calls defined is still there. You see what the code prints, and the value of its last line when that is an expression.".to_string(),
        parameters: vec![
            Parameter::string("code", "The Python code to run."),
            Parameter::integer(
                "timeout",
                format!("Seconds the code may run (default {TIMEOUT}, at most {LONGEST}). For a command that may take longer, use sh, whose command goes on as a job past its timeout."),
            )
            .optional(),
        ],
    }
}

fn describe(arguments: &Value) -> Option<String> {
    let code = arguments.get("code")?.as_str()?;
    let mut lines = code.lines().map(str::trim).filter(|line| !line.is_empty());
    let first = lines.next()?;
    let more = lines.count();
    let mut shown = first.chars().take(100).collect::<String>();
    if more > 0 {
        shown.push_str(&format!(" (+{more} lines)"));
    }
    Some(shown)
}

/// The Python process, and the shapes of the code run in it so far, to
/// tell the model when it runs the same code again.
pub struct Python {
    child: Child,
    input: ChildStdin,
    replies: Receiver<String>,
    shapes: Vec<String>,
    script: PathBuf,
}

impl Python {
    /// Starts the process in `dir`.
    pub fn start(dir: &Path) -> Result<Self, String> {
        let script = env::temp_dir().join(format!(
            "dwim-python-{}-{}.py",
            std::process::id(),
            STARTED.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&script, KERNEL)
            .map_err(|error| format!("cannot write the Python helpers: {error}"))?;
        let mut command = Command::new("python3");
        command
            .arg("-I")
            .arg(&script)
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = command
            .spawn()
            .map_err(|error| format!("python3 cannot be started here: {error}"))?;
        let input = child
            .stdin
            .take()
            .ok_or("the Python process has no input")?;
        let output = child
            .stdout
            .take()
            .ok_or("the Python process has no output")?;
        let (sender, replies) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                let Ok(line) = line else { break };
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            input,
            replies,
            shapes: Vec::new(),
            script,
        })
    }

    /// Runs `code` for at most `timeout` seconds of its own, the time the
    /// tools it asks for take not counted, and says what the model should
    /// see of it. `tool` runs a tool the code asks for. An error means the
    /// process is gone, and the caller starts a new one.
    pub fn run(
        &mut self,
        code: &str,
        timeout: u64,
        mut tool: impl FnMut(&str, &Value) -> Result<String, String>,
    ) -> Result<String, String> {
        let shape = shape(code);
        let earlier: Vec<usize> = self
            .shapes
            .iter()
            .enumerate()
            .filter(|(_, seen)| **seen == shape)
            .map(|(index, _)| index)
            .collect();
        let number = self.shapes.len();
        self.shapes.push(shape);
        let request = json!({ "code": code, "timeout": timeout });
        writeln!(self.input, "{request}")
            .and_then(|()| self.input.flush())
            .map_err(|error| format!("the Python process stopped: {error}"))?;
        let reply = loop {
            let line = match self
                .replies
                .recv_timeout(Duration::from_secs(timeout + GRACE))
            {
                Ok(line) => line,
                Err(RecvTimeoutError::Timeout) => {
                    return Err(format!(
                        "the code was still running {GRACE} s after its timeout of {timeout} s, so the Python process was stopped and started again: what earlier calls defined is gone"
                    ));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("the Python process ended, so it was started again: what earlier calls defined is gone".to_string());
                }
            };
            let message: Value = serde_json::from_str(&line).map_err(|error| {
                format!("the Python process answered with something unreadable: {error}")
            })?;
            let Some(name) = message["call"].as_str() else {
                break message;
            };
            let answer = match tool(name, &message["arguments"]) {
                Ok(text) => json!({ "ok": true, "text": text }),
                Err(error) => json!({ "ok": false, "text": error }),
            };
            writeln!(self.input, "{answer}")
                .and_then(|()| self.input.flush())
                .map_err(|error| format!("the Python process stopped: {error}"))?;
        };
        let mut text = reply["output"].as_str().unwrap_or_default().to_string();
        if text.trim().is_empty() {
            text = "[nothing printed]".to_string();
        }
        let defined: Vec<&str> = reply["defined"]
            .as_array()
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        text.push_str(&format!("\n[call {number}"));
        if !defined.is_empty() {
            text.push_str(&format!("; defined by you: {}", defined.join(", ")));
        }
        text.push(']');
        if let Some(note) = repeated(&earlier) {
            text.push('\n');
            text.push_str(&note);
        }
        Ok(text)
    }
}

impl Drop for Python {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_file(&self.script);
    }
}

impl Tools {
    /// Runs `code` in the session's Python process, starting it if there
    /// is none, or again if the last call ended it.
    fn python_run(&mut self, code: &str, timeout: u64) -> Result<String, String> {
        let mut python = match self.python.take() {
            Some(python) => python,
            None => Python::start(&self.dir)?,
        };
        let result = python.run(code, timeout, |name, arguments| {
            self.for_python(name, arguments)
        });
        if result.is_ok() {
            self.python = Some(python);
        }
        result
    }
}

/// The code with its spacing evened and its numbers taken out, so that
/// code run again with only a counter or a file name's number changed is
/// seen as the same.
fn shape(code: &str) -> String {
    let mut shape = String::new();
    let mut last_space = false;
    let mut last_digit = false;
    for c in code.trim().chars() {
        if c.is_whitespace() {
            if !last_space {
                shape.push(' ');
            }
            last_space = true;
            last_digit = false;
        } else if c.is_ascii_digit() {
            if !last_digit {
                shape.push('N');
            }
            last_digit = true;
            last_space = false;
        } else {
            shape.push(c);
            last_space = false;
            last_digit = false;
        }
    }
    shape
}

/// What the model is told when it runs code it has run before: firmer
/// after the third time.
fn repeated(earlier: &[usize]) -> Option<String> {
    match earlier {
        [] => None,
        [.., last] if earlier.len() < 3 => Some(format!(
            "[you ran the same code before, at call {last}, with at most its numbers changed. Running it again tells you nothing new: decide from what you have, change something, or finish.]"
        )),
        _ => Some(format!(
            "[you have now run this same code {} times, with at most its numbers changed. It will not tell you anything new. Stop running it: say in one line what you have learned from it, then take a different step.]",
            earlier.len() + 1
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn python() -> Option<Tools> {
        let found = Command::new("python3").arg("--version").output().is_ok();
        found.then(|| Tools::new(&env::temp_dir()))
    }

    #[test]
    fn keeps_what_a_call_defined_for_the_next() {
        let Some(mut tools) = python() else { return };
        let first = tools
            .python_run("x = 20\ndef twice(n): return 2 * n", 30)
            .unwrap();
        assert!(first.contains("defined by you: twice(n)"), "{first}");
        let second = tools.python_run("twice(x) + 2", 30).unwrap();
        assert!(second.starts_with("42\n"), "{second}");
    }

    #[test]
    fn shows_an_error_in_the_code_and_goes_on() {
        let Some(mut tools) = python() else { return };
        let error = tools.python_run("y = 1\nundefined_name", 30).unwrap();
        assert!(error.contains("NameError"), "{error}");
        assert!(error.contains("line 2"), "{error}");
        let after = tools.python_run("y", 30).unwrap();
        assert!(after.starts_with("1\n"), "{after}");
    }

    #[test]
    fn ends_code_that_runs_past_its_timeout_and_keeps_the_process() {
        let Some(mut tools) = python() else { return };
        tools.python_run("kept = 'yes'", 30).unwrap();
        let slow = tools.python_run("import time\ntime.sleep(30)", 1).unwrap();
        assert!(slow.contains("ran past its time limit"), "{slow}");
        let after = tools.python_run("kept", 30).unwrap();
        assert!(after.starts_with("yes\n"), "{after}");
    }

    #[test]
    fn keeps_an_edit_only_if_its_check_passes() {
        let Some((dir, mut tools)) = workspace("attempt") else {
            return;
        };
        fs::write(dir.join("f.py"), "x = 1\n").unwrap();
        let failed = tools
            .python_run(
                "attempt([('f.py', 'x = 1', 'x = 2')], 'grep -q \"x = 3\" f.py')",
                30,
            )
            .unwrap();
        assert!(failed.contains("failed, edits undone"), "{failed}");
        assert_eq!(fs::read_to_string(dir.join("f.py")).unwrap(), "x = 1\n");
        let passed = tools
            .python_run(
                "attempt([('f.py', 'x = 1', 'x = 3')], 'grep -q \"x = 3\" f.py')",
                30,
            )
            .unwrap();
        assert!(passed.contains("passed, edits kept"), "{passed}");
        assert_eq!(fs::read_to_string(dir.join("f.py")).unwrap(), "x = 3\n");
        fs::remove_dir_all(&dir).unwrap();
    }

    fn workspace(name: &str) -> Option<(PathBuf, Tools)> {
        python()?;
        let dir = env::temp_dir().join(format!("dwim-python-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let tools = Tools::new(&dir);
        Some((dir, tools))
    }

    #[test]
    fn leaves_every_file_as_it_was_when_one_edit_of_an_attempt_fails() {
        let Some((dir, mut tools)) = workspace("partial") else {
            return;
        };
        fs::write(dir.join("a.py"), "a = 1\n").unwrap();
        fs::write(dir.join("b.py"), "b = 1\n").unwrap();
        let result = tools
            .python_run(
                "attempt([('a.py', 'a = 1', 'a = 2'), ('b.py', 'missing', 'x')], 'true')",
                30,
            )
            .unwrap();
        assert!(result.contains("not applied"), "{result}");
        assert_eq!(fs::read_to_string(dir.join("a.py")).unwrap(), "a = 1\n");
        assert_eq!(fs::read_to_string(dir.join("b.py")).unwrap(), "b = 1\n");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_check_piped_through_another_command_fails_when_its_test_does() {
        let Some((dir, mut tools)) = workspace("pipe") else {
            return;
        };
        fs::write(dir.join("a.py"), "a = 1\n").unwrap();
        let code = tools.python_run("sh('false | tail -1').code", 30).unwrap();
        assert!(code.starts_with("1\n"), "{code}");
        let result = tools
            .python_run(
                "attempt([('a.py', 'a = 1', 'a = 2')], 'false | tail -1')",
                30,
            )
            .unwrap();
        assert!(result.contains("failed, edits undone"), "{result}");
        assert_eq!(fs::read_to_string(dir.join("a.py")).unwrap(), "a = 1\n");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn undoes_edits_whose_check_cannot_run_at_all() {
        let Some((dir, mut tools)) = workspace("broken") else {
            return;
        };
        fs::write(dir.join("a.py"), "a = 1\n").unwrap();
        let result = tools
            .python_run(
                "attempt([('a.py', 'a = 1', 'a = 2')], 'python3 -c \"import no_such_module\"')",
                30,
            )
            .unwrap();
        assert!(result.contains("failed, edits undone"), "{result}");
        assert_eq!(fs::read_to_string(dir.join("a.py")).unwrap(), "a = 1\n");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn runs_a_check_on_the_committed_code_without_touching_the_files() {
        let Some((dir, mut tools)) = workspace("original") else {
            return;
        };
        let git = |args: &[&str]| {
            Command::new("git")
                .args(args)
                .current_dir(&dir)
                .output()
                .unwrap();
        };
        git(&["init", "-q"]);
        fs::write(dir.join("a.py"), "a = 1\n").unwrap();
        git(&["add", "."]);
        git(&[
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-qm",
            "a",
        ]);
        fs::write(dir.join("a.py"), "a = 2\n").unwrap();
        let before = tools
            .python_run("original('grep -q \"a = 1\" a.py')", 60)
            .unwrap();
        assert!(before.contains("without your changes: passed"), "{before}");
        assert_eq!(fs::read_to_string(dir.join("a.py")).unwrap(), "a = 2\n");
        let now = tools
            .python_run("sh('grep -q \"a = 1\" a.py').code", 30)
            .unwrap();
        assert!(now.starts_with("1\n"), "{now}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn tells_the_model_when_it_runs_the_same_code_again() {
        let Some(mut tools) = python() else { return };
        let first = tools.python_run("print('t1')", 30).unwrap();
        assert!(!first.contains("same code"), "{first}");
        let again = tools.python_run("print('t2')", 30).unwrap();
        assert!(again.contains("you ran the same code before"), "{again}");
        tools.python_run("print('t3')", 30).unwrap();
        let fourth = tools.python_run("print('t4')", 30).unwrap();
        assert!(fourth.contains("4 times"), "{fourth}");
    }
}
