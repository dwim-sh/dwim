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
    env,
    io::{BufRead, BufReader, Read, Write},
    ops::ControlFlow,
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

use crate::{
    sys::{self, process::Held},
    tools::{
        OnRunning, Parameter, Running, Signature, Tool, Tools,
        bash::{self, Progress},
        optional_number, required,
    },
};

pub const NAME: &str = "python";

/// Seconds a call's code may run when the call does not say.
pub const TIMEOUT: u64 = 120;

/// Most seconds a call's code may run, whatever the call says: the agent
/// waits for the code, so no call may hold it longer than a bash command
/// does before it goes on as a job. A longer command belongs in `sh`,
/// whose command goes on as a job past its timeout.
pub const LONGEST: u64 = bash::TIMEOUT;

/// What heads the account of an error the code raised.
pub const TRACEBACK: &str = "Traceback, in your code:";

/// Seconds past its own limit a call is waited for before the process is
/// taken to be stuck and is started again.
const GRACE: u64 = 15;

/// How often what the code does is told while it runs, which is how soon it
/// is stopped when the answer is to stop it.
const PROGRESS: Duration = Duration::from_millis(100);

/// What the model is told of code that was stopped.
const INTERRUPTED: &str = "the turn was interrupted, so the Python process was stopped; the next call starts a new one, without what earlier calls defined";

/// The helpers, run as the process's program.
const KERNEL: &str = include_str!("python/kernel.py");

/// Most bytes of what the process wrote to its standard error that are
/// kept, to say why it ended if it does.
const STDERR_KEPT: usize = 4096;

pub const TOOL: Tool = Tool {
    name: NAME,
    signature,
    changes: true,
    describe,
    run: |tools, arguments| run_with(tools, arguments, &mut |_| ControlFlow::Continue(())),
};

/// Runs a call, telling `on_running` which helpers its code uses and what
/// their commands print, and ending the process when `on_running` breaks.
pub fn run_with(
    tools: &mut Tools,
    arguments: &Value,
    on_running: OnRunning,
) -> Result<String, String> {
    let code = required(arguments, NAME, "code")?;
    let timeout = optional_number(arguments, "timeout", "a number of seconds")?
        .unwrap_or(TIMEOUT)
        .clamp(1, LONGEST);
    tools.python_run_with(code, timeout, on_running)
}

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
    errors: Arc<Mutex<Vec<u8>>>,
    errors_read: Receiver<()>,
    shapes: Vec<String>,
    _held: Held,
}

impl Python {
    /// Starts the process in `dir`, in a session of its own with the
    /// environment bash commands have, so that what its code runs can
    /// neither open the user's terminal nor outlive it.
    pub fn start(dir: &Path) -> Result<Self, String> {
        let program = interpreter();
        let mut command = Command::new(&program);
        command
            .args(["-I", "-c", KERNEL, &TIMEOUT.to_string()])
            .envs(bash::ENVIRONMENT.iter().copied())
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        sys::process::own_session(&mut command);
        let mut child = command
            .spawn()
            .map_err(|error| format!("{} cannot be started here: {error}", program.display()))?;
        let held = sys::process::hold(child.id());
        let input = child
            .stdin
            .take()
            .ok_or("the Python process has no input")?;
        let output = child
            .stdout
            .take()
            .ok_or("the Python process has no output")?;
        let mut stderr = child
            .stderr
            .take()
            .ok_or("the Python process has no error output")?;
        let errors = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&errors);
        let (read_all, errors_read) = mpsc::channel();
        thread::spawn(move || {
            let mut buffer = [0; 1024];
            while let Ok(read) = stderr.read(&mut buffer) {
                if read == 0 {
                    break;
                }
                let mut kept = kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                kept.extend_from_slice(&buffer[..read]);
                let over = kept.len().saturating_sub(STDERR_KEPT);
                kept.drain(..over);
            }
            let _ = read_all.send(());
        });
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
            errors,
            errors_read,
            shapes: Vec::new(),
            _held: held,
        })
    }

    /// Runs `code` for at most `timeout` seconds of its own, the time the
    /// tools it asks for take not counted, and says what the model should
    /// see of it. `tool` runs a tool the code asks for, and `on_running` is
    /// told what the code does. An error means the process is gone, or is
    /// to go, and the caller starts a new one: so it does when `on_running`
    /// breaks.
    pub fn run(
        &mut self,
        code: &str,
        timeout: u64,
        on_running: OnRunning,
        mut tool: impl FnMut(&str, &Value, OnRunning) -> Result<String, String>,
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
        let idle = Progress::default();
        let longest = Duration::from_secs(timeout + GRACE);
        let mut since = Instant::now();
        let reply = loop {
            let line = match self.replies.recv_timeout(PROGRESS) {
                Ok(line) => line,
                Err(RecvTimeoutError::Timeout) if since.elapsed() < longest => {
                    if on_running(Running::Printed(&idle)).is_break() {
                        return Err(INTERRUPTED.to_string());
                    }
                    continue;
                }
                Err(RecvTimeoutError::Timeout) => {
                    return Err(format!(
                        "the code was still running {GRACE} s after its timeout of {timeout} s, so the Python process was stopped; the next call starts a new one, without what earlier calls defined"
                    ));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(format!(
                        "the Python process ended; the next call starts a new one, without what earlier calls defined{}",
                        self.last_errors()
                    ));
                }
            };
            let message: Value = serde_json::from_str(&line).map_err(|error| {
                format!("the Python process answered with something unreadable: {error}")
            })?;
            let arguments = &message["arguments"];
            let asked = message["call"].as_str();
            if let Some(name) = asked.or(message["note"].as_str())
                && on_running(Running::Step { name, arguments }).is_break()
            {
                return Err(INTERRUPTED.to_string());
            }
            if message["note"].is_string() {
                continue;
            }
            let Some(name) = asked else {
                break message;
            };
            let mut stopped = false;
            let answer = tool(name, arguments, &mut |running| {
                let flow = on_running(running);
                stopped |= flow.is_break();
                flow
            });
            let result = &answer;
            stopped |= on_running(Running::Stepped { name, result }).is_break();
            if stopped {
                return Err(INTERRUPTED.to_string());
            }
            since = Instant::now();
            let answer = match answer {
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

impl Python {
    /// The end of what the process wrote to its standard error, if it
    /// wrote anything, to follow a message that it ended.
    fn last_errors(&self) -> String {
        let _ = self.errors_read.recv_timeout(Duration::from_secs(1));
        let errors = self
            .errors
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let text = String::from_utf8_lossy(&errors);
        match text.trim() {
            "" => String::new(),
            text => format!(". It wrote:\n{text}"),
        }
    }
}

impl Drop for Python {
    fn drop(&mut self) {
        sys::process::kill_group(self.child.id());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Tools {
    /// Runs `code` in the session's Python process, starting it if there
    /// is none, or again if the last call ended it.
    fn python_run_with(
        &mut self,
        code: &str,
        timeout: u64,
        on_running: OnRunning,
    ) -> Result<String, String> {
        let mut python = match self.python.take() {
            Some(python) => python,
            None => Python::start(&self.dir)?,
        };
        let result = python.run(code, timeout, on_running, |name, arguments, on_running| {
            self.for_python(name, arguments, on_running)
        });
        if result.is_ok() {
            self.python = Some(python);
        }
        result
    }
}

/// The code with its spacing evened and the numbers in its strings taken
/// out, so that code run again with only a counter or a file name's
/// number changed is seen as the same, while code given other numbers,
/// such as the lines of a file to read, is not.
fn shape(code: &str) -> String {
    let mut shape = String::new();
    let mut quote = None;
    let mut escaped = false;
    let mut last_space = false;
    let mut last_digit = false;
    for c in code.trim().chars() {
        let in_string = quote.is_some();
        match quote {
            Some(_) if escaped => escaped = false,
            Some(_) if c == '\\' => escaped = true,
            Some(open) if c == open => quote = None,
            None if c == '\'' || c == '"' => quote = Some(c),
            _ => {}
        }
        if c.is_whitespace() && !in_string {
            if !last_space {
                shape.push(' ');
            }
            last_space = true;
            last_digit = false;
        } else if c.is_ascii_digit() && in_string {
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

/// `output`, a call's result, without what follows what its code
/// printed: the call's number, the names it defined, and a note that it
/// ran the same code before, which differ from call to call.
pub fn printed(output: &str) -> &str {
    output
        .rfind("\n[call ")
        .map_or(output, |end| &output[..end])
}

/// The Python to run: the one `DWIM_PYTHON` names, or `python3` on the path.
pub fn interpreter() -> PathBuf {
    env::var_os("DWIM_PYTHON").map_or_else(|| PathBuf::from("python3"), PathBuf::from)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    impl Tools {
        fn python_run(&mut self, code: &str, timeout: u64) -> Result<String, String> {
            self.python_run_with(code, timeout, &mut |_| ControlFlow::Continue(()))
        }
    }

    #[test]
    fn tells_the_helpers_code_uses_as_it_uses_them() {
        let Some((dir, mut tools)) = workspace("told") else {
            return;
        };
        fs::write(dir.join("f.py"), "x = 1\n").unwrap();
        let mut steps = Vec::new();
        let mut done = Vec::new();
        let code = "read('f.py')\nedit('f.py', 'x = 1', 'x = 2')\nsh('false')";
        tools
            .python_run_with(code, 30, &mut |running| {
                match running {
                    Running::Step { name, arguments } => {
                        let path = arguments["path"].as_str().unwrap_or_default();
                        steps.push((name.to_string(), path.ends_with("/f.py")));
                    }
                    Running::Stepped { name, result } => {
                        done.push((name.to_string(), result.clone().unwrap_or_default()));
                    }
                    Running::Printed(_) => {}
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        let expected = [("read", true), ("edit", true), ("bash", false)];
        assert_eq!(
            steps,
            expected.map(|(name, there)| (name.to_string(), there))
        );
        assert_eq!(done[0].0, "edit");
        assert_eq!(done[1].0, "bash");
        assert!(done[1].1.ends_with("[exit code 1]"), "{done:?}");
    }

    #[test]
    fn code_is_stopped_when_told_to_and_so_is_its_command() {
        let Some(mut tools) = python() else { return };
        for code in ["import time\ntime.sleep(30)", "sh('sleep 30')"] {
            let since = Instant::now();
            let stopped = tools.python_run_with(code, 60, &mut |running| match running {
                Running::Printed(_) => ControlFlow::Break(()),
                _ => ControlFlow::Continue(()),
            });
            assert_eq!(stopped, Err(INTERRUPTED.to_string()));
            assert!(since.elapsed() < Duration::from_secs(10));
        }
        let after = tools.python_run("1 + 1", 30).unwrap();
        assert!(after.starts_with("2\n"), "{after}");
    }

    fn python() -> Option<Tools> {
        let found = Command::new(interpreter())
            .arg("--version")
            .output()
            .is_ok();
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
        assert_ne!(printed(&again), again);
        assert_ne!(
            again[printed(&again).len()..],
            fourth[printed(&fourth).len()..]
        );
    }

    #[test]
    fn takes_code_given_other_numbers_for_other_code() {
        let Some(mut tools) = python() else { return };
        tools.python_run("list(range(1, 3))", 30).unwrap();
        let other = tools.python_run("list(range(3, 5))", 30).unwrap();
        assert!(!other.contains("same code"), "{other}");
    }

    #[test]
    fn stops_a_check_that_runs_past_its_timeout_and_undoes_the_edits() {
        let Some((dir, mut tools)) = workspace("slow") else {
            return;
        };
        fs::write(dir.join("a.py"), "a = 1\n").unwrap();
        let result = tools
            .python_run(
                "attempt([('a.py', 'a = 1', 'a = 2')], 'sleep 30', timeout=1)",
                60,
            )
            .unwrap();
        assert!(result.contains("timed out"), "{result}");
        assert_eq!(fs::read_to_string(dir.join("a.py")).unwrap(), "a = 1\n");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn puts_a_file_back_with_its_own_line_endings() {
        let Some((dir, mut tools)) = workspace("crlf") else {
            return;
        };
        fs::write(dir.join("a.py"), "a = 1\r\nb = 1\r\n").unwrap();
        tools
            .python_run("attempt([('a.py', 'a = 1', 'a = 2')], 'false')", 30)
            .unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("a.py")).unwrap(),
            "a = 1\r\nb = 1\r\n"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn edits_the_file_a_path_names_from_where_the_code_has_gone() {
        let Some((dir, mut tools)) = workspace("chdir") else {
            return;
        };
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("a.py"), "top = 1\n").unwrap();
        fs::write(dir.join("src/a.py"), "a = 1\n").unwrap();
        let result = tools
            .python_run(
                "import os\nos.chdir('src')\nprint(attempt([('a.py', 'a = 1', 'a = 2')], 'grep -q \"a = 2\" a.py'))",
                30,
            )
            .unwrap();
        assert!(result.contains("passed, edits kept"), "{result}");
        assert_eq!(fs::read_to_string(dir.join("src/a.py")).unwrap(), "a = 2\n");
        assert_eq!(fs::read_to_string(dir.join("a.py")).unwrap(), "top = 1\n");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn imports_the_modules_of_the_working_directory() {
        let Some((dir, mut tools)) = workspace("import") else {
            return;
        };
        fs::write(dir.join("helper.py"), "VALUE = 7\n").unwrap();
        let value = tools.python_run("import helper\nhelper.VALUE", 30).unwrap();
        assert!(value.starts_with("7\n"), "{value}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn ends_code_that_catches_every_exception_at_its_timeout() {
        let Some(mut tools) = python() else { return };
        tools.python_run("kept = 'yes'", 30).unwrap();
        let code = "import time\nwhile True:\n    try:\n        time.sleep(30)\n    except Exception:\n        pass";
        let slow = tools.python_run(code, 1).unwrap();
        assert!(slow.contains("ran past its time limit"), "{slow}");
        let after = tools.python_run("kept", 30).unwrap();
        assert!(after.starts_with("yes\n"), "{after}");
    }
}
