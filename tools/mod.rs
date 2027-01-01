//! The tools the model can call: `bash`, which runs a shell command,
//! `job`, which waits for one that went on past its timeout, `read`,
//! which gives it a file a page at a time, `edit`, which replaces a
//! string in a file with another, `write`, which writes a file whole,
//! `grep`, which searches files for a pattern, `glob`, which lists the
//! files whose paths match one, and `plan` and `done`, which lay out the
//! plan of the work and finish a step of it. With [`Toolset::Python`] the
//! model has `python` in place of the first seven: its code runs in a
//! Python process kept for the session, with helpers for the same work.
//! Each is a [`Tool`]: the signature the
//! system prompt declares it with, whether it can change files, how a call
//! reads on screen, and what it does. The tools work in the directory the
//! agent does: a path a call gives is taken from there.
//!
//! A program that has the agent in it can give it tools of its own beside
//! these, each a [`Custom`]: the model is told of them in the same list,
//! and a call of one runs what the program gave.

pub mod bash;
mod call;
mod done;
mod edit;
mod glob;
mod grep;
mod job;
pub mod plan;
pub mod python;
pub mod read;
mod write;

use std::{
    fs,
    ops::ControlFlow,
    path::{Path, PathBuf},
    sync::Arc,
};

use serde_json::Value;

pub use crate::tools::call::ToolCall;
use crate::tools::{bash::Bash, plan::Plan, python::Python};

/// A tool: what the model is told of it, and what it does.
pub struct Tool {
    name: &'static str,
    /// The signature the system prompt declares it with.
    signature: fn() -> Signature,
    /// Whether a call can change files.
    changes: bool,
    /// How a call reads on screen, if its arguments make sense.
    describe: fn(&Value) -> Option<String>,
    /// Runs a call, returning what the model should see, or what it is
    /// told went wrong.
    run: fn(&mut Tools, &Value) -> Result<String, String>,
}

/// The tools, in the order the system prompt lists them.
static TOOLS: [Tool; 9] = [
    bash::TOOL,
    job::TOOL,
    read::TOOL,
    edit::TOOL,
    write::TOOL,
    grep::TOOL,
    glob::TOOL,
    plan::TOOL,
    done::TOOL,
];

/// The tools with [`Toolset::Python`], in the order the system prompt
/// lists them.
static PYTHON_TOOLS: [Tool; 3] = [python::TOOL, plan::TOOL, done::TOOL];

/// Which tools the model is given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Toolset {
    /// A tool for each kind of work: bash, read, edit and the rest.
    #[default]
    Separate,
    /// `python`, whose code does the work through helpers, with `plan` and
    /// `done`.
    Python,
}

impl Toolset {
    fn tools(self) -> &'static [Tool] {
        match self {
            Toolset::Separate => &TOOLS,
            Toolset::Python => &PYTHON_TOOLS,
        }
    }
}

impl std::str::FromStr for Toolset {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "separate" => Ok(Toolset::Separate),
            "python" => Ok(Toolset::Python),
            _ => Err(format!(
                "no set of tools is called '{text}': there are separate and python"
            )),
        }
    }
}

/// The tool called `name`, of either set: to describe a call, and to tell
/// what it can do, whichever set the model was given.
fn tool(name: &str) -> Option<&'static Tool> {
    TOOLS
        .iter()
        .chain(PYTHON_TOOLS.iter())
        .find(|tool| tool.name == name)
}

/// The tools' signatures, one per line, as the system prompt lists them:
/// the agent's own of `set`, then the `custom` ones a program gives it.
pub fn signatures(set: Toolset, custom: &[Custom]) -> String {
    let own = set
        .tools()
        .iter()
        .map(|tool| (tool.signature)().json(tool.name));
    let custom = custom.iter().map(|tool| tool.signature.json(&tool.name));
    own.chain(custom).collect::<Vec<_>>().join("\n")
}

/// Checks that `custom` can be told from the agent's own tools and from
/// each other, and called as the model writes a call: each has a name of
/// letters, digits, `_` and `-` that no other tool has.
pub fn distinct(custom: &[Custom]) -> Result<(), String> {
    for (i, tool) in custom.iter().enumerate() {
        let name = tool.name.as_str();
        let written = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
        if name.is_empty() || !name.chars().all(written) {
            return Err(format!(
                "a tool's name is letters, digits, _ and -, and '{name}' is not"
            ));
        }
        if self::tool(name).is_some() {
            return Err(format!("the agent has a tool called '{name}' of its own"));
        }
        if custom[..i].iter().any(|other| other.name == name) {
            return Err(format!("two tools are called '{name}'"));
        }
    }
    Ok(())
}

/// What opens and closes the harness's declaration of the tools in a
/// system prompt, and the signatures in it, a line each.
const DECLARATION: (&str, &str) = ("# Tools\n", "</IMPORTANT>");
const SIGNATURES: (&str, &str) = ("<tools>\n", "\n</tools>");

/// A system prompt without its declaration of the tools, and the tools it
/// declared, as a request declares them. A prompt that declares none, or
/// not as expected, is left as it is, and the model calls the tools as the
/// prompt tells it to.
pub fn declared(system: &str) -> (String, Vec<Value>) {
    let parts = || {
        let start = system.find(DECLARATION.0)?;
        let end = start + system[start..].find(DECLARATION.1)? + DECLARATION.1.len();
        let declaration = &system[start..end];
        let from = declaration.find(SIGNATURES.0)? + SIGNATURES.0.len();
        let to = from + declaration[from..].find(SIGNATURES.1)?;
        let tools: Vec<Value> = declaration[from..to]
            .lines()
            .map(serde_json::from_str)
            .collect::<std::result::Result<_, _>>()
            .ok()?;
        let rest = format!("{}{}", &system[..start], system[end..].trim_start());
        Some((rest, tools))
    };
    parts().unwrap_or_else(|| (system.to_string(), Vec::new()))
}

/// A tool's signature: what it does, and its parameters.
#[derive(Clone)]
struct Signature {
    description: String,
    parameters: Vec<Parameter>,
}

/// A parameter of a tool: its name, its JSON type, what it is, and
/// whether a call must give it.
#[derive(Clone)]
pub struct Parameter {
    name: String,
    kind: &'static str,
    description: String,
    required: bool,
}

impl Parameter {
    /// A string parameter.
    pub fn string(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: "string",
            description: description.into(),
            required: true,
        }
    }

    /// A parameter that is true or false.
    fn boolean(name: &'static str, description: impl Into<String>) -> Self {
        Self {
            kind: "boolean",
            ..Self::string(name, description)
        }
    }

    /// An integer parameter.
    pub fn integer(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            kind: "integer",
            ..Self::string(name, description)
        }
    }

    /// The parameter, which a call may leave out.
    pub fn optional(self) -> Self {
        Self {
            required: false,
            ..self
        }
    }
}

impl Signature {
    /// The signature of the tool called `name`, as the chat template lists
    /// it: JSON as Python's `json.dumps` writes it, with a space after
    /// each colon and comma, since that is how the template's `tojson`
    /// writes one.
    fn json(&self, name: &str) -> String {
        let quoted = |text: &str| Value::String(text.to_string()).to_string();
        let properties: Vec<String> = self
            .parameters
            .iter()
            .map(|p| {
                format!(
                    "{}: {{\"type\": {}, \"description\": {}}}",
                    quoted(&p.name),
                    quoted(p.kind),
                    quoted(&p.description)
                )
            })
            .collect();
        let required: Vec<String> = self
            .parameters
            .iter()
            .filter(|p| p.required)
            .map(|p| quoted(&p.name))
            .collect();
        format!(
            "{{\"type\": \"function\", \"function\": {{\"name\": {}, \"description\": {}, \"parameters\": {{\"type\": \"object\", \"properties\": {{{}}}, \"required\": [{}]}}}}}}",
            quoted(name),
            quoted(&self.description),
            properties.join(", "),
            required.join(", ")
        )
    }
}

/// A tool a program gives the agent beside the agent's own: what the
/// model is told of it, and what a call of it runs, which is the
/// program's.
#[derive(Clone)]
pub struct Custom {
    name: String,
    signature: Signature,
    /// Whether a call can change files in the directory the agent works
    /// in.
    changes: bool,
    run: Run,
}

/// What a call of a [`Custom`] tool runs.
type Run = Arc<dyn Fn(&Value) -> Result<String, String> + Send + Sync>;

impl Custom {
    /// A tool called `name`, which the model is told does what
    /// `description` says. A call runs `run` with the arguments the model
    /// gave, a JSON object, and the model sees what it returns, or, marked
    /// as an error, what it says went wrong. The arguments are as the
    /// model wrote them: `run` checks them, and a number may come as a
    /// string.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        run: impl Fn(&Value) -> Result<String, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            signature: Signature {
                description: description.into(),
                parameters: Vec::new(),
            },
            changes: false,
            run: Arc::new(run),
        }
    }

    /// The tool, taking `parameter` after the parameters it has.
    pub fn parameter(mut self, parameter: Parameter) -> Self {
        self.signature.parameters.push(parameter);
        self
    }

    /// The tool, said to change files in the directory the agent works
    /// in: the harness then looks for what a call changed, as it does
    /// after `bash`, `edit` and `write`.
    pub fn changes_files(mut self) -> Self {
        self.changes = true;
        self
    }

    /// What the tool is called.
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// What is told of a call while it runs.
pub enum Running<'a> {
    /// What the command it runs has printed so far; nothing, if it runs
    /// none.
    Printed(&'a bash::Progress),
    /// The code of a `python` call uses a helper: the tool that does what
    /// the helper does, and what it is given.
    Step { name: &'a str, arguments: &'a Value },
    /// The helper is done, and what it returned, or why it could not. Only
    /// of the ones that are tools as well.
    Stepped {
        name: &'a str,
        result: &'a Result<String, String>,
    },
}

/// What is told of a call while it runs, a few times a second at least,
/// and stops the call by breaking.
pub type OnRunning<'a> = &'a mut dyn FnMut(Running) -> ControlFlow<()>;

/// The tools, working in a directory, with what they keep between calls.
pub struct Tools {
    dir: PathBuf,
    /// The tools the model was given, the only ones a call of its may run.
    set: Toolset,
    bash: Bash,
    /// The Python process of `python`, once a call has started it.
    python: Option<Python>,
    /// The plan of the work, as the model has laid it out.
    plan: Plan,
    /// The tools the program gave beside the agent's own.
    custom: Vec<Custom>,
}

impl Tools {
    /// The tools working in `dir`: a path a call gives is taken from
    /// there, and `bash` runs there.
    pub fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            set: Toolset::Separate,
            bash: Bash::default(),
            python: None,
            plan: Plan::default(),
            custom: Vec::new(),
        }
    }

    /// Gives the agent `custom` tools beside its own, which
    /// [`distinct`] has checked: a call of one runs what the program
    /// gave. The system prompt declares them, as [`signatures`] lists
    /// them.
    pub fn add(&mut self, custom: Vec<Custom>) {
        self.custom.extend(custom);
    }

    /// The plan of the work, as it stands.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Forgets the plan of the work.
    pub fn clear_plan(&mut self) {
        self.plan.clear();
    }

    /// Runs bash commands through `shell`, as `shell -c command`, instead
    /// of `sh`.
    pub fn set_shell(&mut self, shell: PathBuf) {
        self.bash.set_shell(shell);
    }

    /// Gives the model the tools of `set`, and no others.
    pub fn set_toolset(&mut self, set: Toolset) {
        self.set = set;
    }

    /// Whether calling `call` again can give another result than it just
    /// did, though nothing else changed: a `python` call, whose process
    /// keeps what earlier code left, or a `job` call, which waits for more
    /// of a command still running. Such a call is not refused as a repeat.
    pub fn may_differ(&self, call: &ToolCall) -> bool {
        call.name == python::NAME || call.name == job::NAME
    }

    /// Whether a call can change files, as one of `bash`, `edit` or
    /// `write` can, or of a tool the program gave and said can: what it
    /// did change, the files tell.
    pub fn changes(&self, call: &ToolCall) -> bool {
        match tool(&call.name) {
            Some(tool) => tool.changes,
            None => self.custom(&call.name).is_some_and(|tool| tool.changes),
        }
    }

    /// The tool the program gave that is called `name`.
    fn custom(&self, name: &str) -> Option<&Custom> {
        self.custom.iter().find(|tool| tool.name == name)
    }

    /// Runs a call, returning what the model should see, and notes for
    /// the step of the plan under way the command it ran, if it ran one,
    /// and whether that succeeded.
    pub fn run(&mut self, call: &ToolCall) -> String {
        self.run_with(call, None)
    }

    /// The same, telling `on_running` what a command prints during `bash`,
    /// `job` and `python` calls, and which helpers the code of a `python`
    /// call uses, and killing what runs when `on_running` breaks.
    pub fn run_with(&mut self, call: &ToolCall, on_running: Option<OnRunning>) -> String {
        let Some(tool) = self.set.tools().iter().find(|tool| tool.name == call.name) else {
            return shown(match self.custom(&call.name) {
                Some(tool) => (tool.run)(&call.arguments),
                None => Err(format!("unknown tool '{}'", call.name)),
            });
        };
        if empty(&call.arguments) {
            return shown(Err(unsent(tool)));
        }
        shown(self.execute(tool, &call.arguments, on_running))
    }

    /// Runs `tool` with `arguments`, and notes for the plan a command that
    /// ran to its end, or a job seen to end. A command that goes on as a
    /// job is noted once the job tells it has ended.
    fn execute(
        &mut self,
        tool: &Tool,
        arguments: &Value,
        on_running: Option<OnRunning>,
    ) -> Result<String, String> {
        let jobs = self.bash.job_count();
        let mut nothing = |_: Running| ControlFlow::Continue(());
        let on_running = on_running.unwrap_or(&mut nothing);
        let result = if tool.name == bash::NAME {
            let mut printed = |progress: &bash::Progress| on_running(Running::Printed(progress));
            self.bash.run_with(&self.dir, arguments, Some(&mut printed))
        } else if tool.name == job::NAME {
            let mut printed = |progress: &bash::Progress| on_running(Running::Printed(progress));
            job::run_with(self, arguments, Some(&mut printed))
        } else if tool.name == python::NAME {
            python::run_with(self, arguments, on_running)
        } else {
            (tool.run)(self, arguments)
        };
        if let Ok(text) = &result
            && let Some(command) = bash::command(tool, arguments)
            && self.bash.job_count() == jobs
        {
            self.plan.ran(command, bash::succeeded(text));
        }
        if result.is_ok()
            && tool.name == job::NAME
            && let Some(id) = number(arguments, "id")
            && let Some((command, passed)) = self.bash.ended_job(id)
        {
            self.plan.ran(&command, passed);
        }
        result
    }

    /// Runs `name`, one of `bash`, `job`, `edit` and `write`, for the code
    /// of a `python` call: the same tools as the separate set has, so that
    /// both sets run commands and change files the same way.
    fn for_python(
        &mut self,
        name: &str,
        arguments: &Value,
        on_running: OnRunning,
    ) -> Result<String, String> {
        let tool = TOOLS
            .iter()
            .find(|tool| {
                tool.name == name
                    && [bash::NAME, job::NAME, edit::NAME, write::NAME].contains(&name)
            })
            .ok_or_else(|| format!("the python helpers have no tool '{name}'"))?;
        self.execute(tool, arguments, Some(on_running))
    }

    /// Notes for the step of the plan under way that the file at `path`
    /// was changed.
    pub fn changed(&mut self, path: &str) {
        self.plan.changed(path);
    }
}

/// What the model sees of a call's result, marked `error:` if it went
/// wrong.
fn shown(result: Result<String, String>) -> String {
    match result {
        Ok(text) => text,
        Err(error) => format!("error: {error}"),
    }
}

/// How a call reads on screen: as its tool describes it, or as the
/// arguments as written, for a call of no tool or one its tool cannot
/// make sense of.
pub fn describe(call: &ToolCall) -> String {
    tool(&call.name)
        .and_then(|tool| (tool.describe)(&call.arguments))
        .unwrap_or_else(|| call.arguments.to_string())
}

/// Whether a call came with no arguments at all.
pub fn empty(arguments: &Value) -> bool {
    arguments.is_null()
        || arguments
            .as_object()
            .is_some_and(|fields| fields.is_empty())
}

fn unsent(tool: &Tool) -> String {
    let needed: Vec<String> = (tool.signature)()
        .parameters
        .iter()
        .filter(|p| p.required)
        .map(|p| format!("'{}'", p.name))
        .collect();
    format!(
        "this call to {} reached the tools with no arguments, so it was not run. If you wrote them, they were lost on the way: call {} again with {}, each as a parameter of the call.",
        tool.name,
        tool.name,
        needed.join(" and ")
    )
}

/// The string argument `key`, which `tool` needs.
fn required<'a>(arguments: &'a Value, tool: &str, key: &str) -> Result<&'a str, String> {
    string(arguments, key).ok_or_else(|| format!("{tool} needs a '{key}' string"))
}

/// The string argument `key`, if there is one.
fn string<'a>(arguments: &'a Value, key: &str) -> Option<&'a str> {
    arguments.get(key)?.as_str()
}

/// The argument `key` as a number, written as a number or, as the
/// `<function=…>` call format writes every argument, as a string.
fn number(arguments: &Value, key: &str) -> Option<u64> {
    match arguments.get(key)? {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// The argument `key` as a number, if the call gives it, or the error
/// for one given that is not a number, saying it is `what`.
fn optional_number(arguments: &Value, key: &str, what: &str) -> Result<Option<u64>, String> {
    match arguments.get(key) {
        None => Ok(None),
        Some(_) => number(arguments, key)
            .map(Some)
            .ok_or_else(|| format!("'{key}' is {what}")),
    }
}

/// The directory argument `path`, if the call gives one that is not
/// empty.
fn directory(arguments: &Value) -> Option<&str> {
    string(arguments, "path").filter(|path| !path.is_empty())
}

/// Checks that `path`, taken from `dir`, is `dir` or below it, symbolic
/// links resolved, as the tools that search require of where they are
/// pointed: the rest of the disk is not the project's. Says why otherwise:
/// `tool` does not search outside, or the path or `dir` cannot be
/// resolved.
fn within(tool: &str, dir: &Path, path: &str) -> Result<(), String> {
    let (target, root) = match (fs::canonicalize(dir.join(path)), fs::canonicalize(dir)) {
        (Ok(target), Ok(root)) => (target, root),
        (Err(error), _) => return Err(format!("{path} cannot be resolved: {error}")),
        (_, Err(error)) => {
            return Err(format!("the working directory cannot be resolved: {error}"));
        }
    };
    if target.starts_with(root) {
        Ok(())
    } else {
        Err(format!(
            "{tool} searches the working directory and the directories under it; {path} is outside it. Use bash for other places."
        ))
    }
}

/// How a search reads on screen: the pattern, and where it is looked for.
fn search(arguments: &Value) -> Option<String> {
    let pattern = string(arguments, "pattern")?;
    Some(match directory(arguments) {
        Some(path) => format!("{pattern} in {path}"),
        None => pattern.to_string(),
    })
}

/// `one` if `n` is one, and otherwise `many`: the word for `n` of
/// something.
fn plural<'a>(n: u64, one: &'a str, many: &'a str) -> &'a str {
    if n == 1 { one } else { many }
}

/// Cuts `text` to at most `max` bytes, on a character boundary, with a
/// mark; returns whether it was cut.
fn cut(text: &mut String, max: usize) -> bool {
    if text.len() <= max {
        return false;
    }
    let end = (0..=max)
        .rev()
        .find(|&i| text.is_char_boundary(i))
        .unwrap_or(0);
    text.truncate(end);
    text.push('…');
    true
}

/// The line `line` without its ending, whether that is `\n` or `\r\n`.
fn without_ending(line: &[u8]) -> &[u8] {
    let content = line.strip_suffix(b"\n").unwrap_or(line);
    content.strip_suffix(b"\r").unwrap_or(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(text: &str) -> ToolCall {
        ToolCall::parse(text).unwrap()
    }

    #[test]
    fn runs_the_tool_named() {
        let mut tools = Tools::new(Path::new("."));
        let hi = tools.run(&call(
            r#"{"name": "bash", "arguments": {"command": "echo hi"}}"#,
        ));
        assert_eq!(hi, "hi\n[exit code 0]");
        let read = tools.run(&call(
            r#"{"name": "read", "arguments": {"path": "Cargo.toml"}}"#,
        ));
        assert!(read.starts_with("1\t[package]\n"), "{read}");
        assert!(
            tools
                .run(&call(r#"{"name": "rm", "arguments": {}}"#))
                .starts_with("error: unknown tool")
        );
        assert!(
            tools
                .run(&call(r#"{"name": "bash", "arguments": {"cmd": "ls"}}"#))
                .starts_with("error: bash needs")
        );
        assert!(
            tools
                .run(&call(r#"{"name": "read", "arguments": {"file": "a"}}"#))
                .starts_with("error: read needs")
        );
    }

    #[test]
    fn notes_a_check_that_went_on_as_a_job_once_the_job_ends() {
        let mut tools = Tools::new(Path::new("."));
        tools.plan.lay(vec!["change".to_string()], None);
        tools.changed("a.rs");
        let slow =
            call(r#"{"name": "bash", "arguments": {"command": "sleep 2; true", "timeout": 1}}"#);
        let detached = tools.run(&slow);
        assert!(detached.contains("job 1"), "{detached}");
        assert_eq!(tools.plan().steps()[0].check, None);
        let wait = call(r#"{"name": "job", "arguments": {"id": 1, "wait": 30}}"#);
        let ended = tools.run(&wait);
        assert!(ended.contains("ended"), "{ended}");
        assert!(tools.plan().steps()[0].check.as_ref().unwrap().passed);
    }

    #[test]
    fn runs_only_the_tools_of_the_set_the_model_was_given() {
        let mut tools = Tools::new(Path::new("."));
        let python = call(r#"{"name": "python", "arguments": {"code": "print(1)"}}"#);
        assert!(tools.run(&python).starts_with("error: unknown tool"));
        tools.set_toolset(Toolset::Python);
        let read = call(r#"{"name": "read", "arguments": {"path": "Cargo.toml"}}"#);
        assert!(tools.run(&read).starts_with("error: unknown tool"));
    }

    #[test]
    fn tells_of_a_call_whose_arguments_were_lost() {
        let dir = std::env::temp_dir();
        let mut tools = Tools::new(&dir);
        let output = tools.run(&call(r#"{"name": "edit", "arguments": {}}"#));
        assert!(output.contains("no arguments"), "{output}");
        assert!(
            output.contains("'path'") && output.contains("'old_string'"),
            "{output}"
        );
    }

    #[test]
    fn lists_the_tools() {
        for set in [Toolset::Separate, Toolset::Python] {
            let signatures = signatures(set, &[]);
            assert_eq!(signatures.lines().count(), set.tools().len());
            for (line, tool) in signatures.lines().zip(set.tools()) {
                let signature: Value = serde_json::from_str(line).unwrap();
                assert_eq!(signature["type"], "function");
                assert_eq!(signature["function"]["name"], tool.name);
                assert!(signature["function"]["parameters"]["required"].is_array());
            }
        }
        // As Python's json.dumps writes it, which the template's tojson
        // does, with the constants the tools work by in the prose.
        let read = Signature {
            description: format!("Read up to {} lines.", read::PAGE),
            parameters: vec![
                Parameter::string("path", "The file."),
                Parameter::integer("start", "The \"first\" line.").optional(),
            ],
        };
        assert_eq!(
            read.json("read"),
            format!(
                r#"{{"type": "function", "function": {{"name": "read", "description": "Read up to {} lines.", "parameters": {{"type": "object", "properties": {{"path": {{"type": "string", "description": "The file."}}, "start": {{"type": "integer", "description": "The \"first\" line."}}}}, "required": ["path"]}}}}}}"#,
                read::PAGE
            )
        );
    }

    /// A tool of a program's that says what is known of a key.
    fn lookup() -> Custom {
        Custom::new("lookup", "Look a key up.", |arguments| {
            match string(arguments, "key") {
                Some("answer") => Ok("42".to_string()),
                Some(key) => Err(format!("nothing is known of {key}")),
                None => Err("lookup needs a 'key' string".to_string()),
            }
        })
        .parameter(Parameter::string("key", "The key."))
    }

    #[test]
    fn runs_a_tool_the_program_gave() {
        let mut tools = Tools::new(Path::new("."));
        tools.add(vec![lookup()]);
        let mut lookup = |arguments: &str| {
            tools.run(&call(&format!(
                r#"{{"name": "lookup", "arguments": {arguments}}}"#
            )))
        };
        assert_eq!(lookup(r#"{"key": "answer"}"#), "42");
        assert_eq!(
            lookup(r#"{"key": "question"}"#),
            "error: nothing is known of question"
        );
        // The model is told of it after the agent's own tools.
        let signatures = signatures(Toolset::Separate, &[self::lookup()]);
        let last: Value = serde_json::from_str(signatures.lines().last().unwrap()).unwrap();
        assert_eq!(last["function"]["name"], "lookup");
        assert_eq!(last["function"]["parameters"]["required"][0], "key");
        assert_eq!(signatures.lines().count(), TOOLS.len() + 1);
    }

    #[test]
    fn takes_only_tools_that_can_be_told_apart() {
        let named = |name: &str| Custom::new(name, "", |_| Ok(String::new()));
        assert!(distinct(&[named("lookup"), named("look-up_2")]).is_ok());
        assert!(distinct(&[named("bash")]).is_err());
        assert!(distinct(&[named("lookup"), named("lookup")]).is_err());
        assert!(distinct(&[named("look up")]).is_err());
        assert!(distinct(&[named("")]).is_err());
    }

    #[test]
    fn cuts_text_between_characters() {
        let mut short = "abc".to_string();
        assert!(!cut(&mut short, 3));
        assert_eq!(short, "abc");
        assert_eq!(plural(1, "match", "matches"), "match");
        assert_eq!(plural(2, "match", "matches"), "matches");
        assert_eq!(plural(0, "line", "lines"), "lines");
        let mut long = "ääää".to_string();
        assert!(cut(&mut long, 5));
        assert_eq!(long, "ää…");
        assert_eq!(without_ending(b"a\r\n"), b"a");
        assert_eq!(without_ending(b"a"), b"a");
    }
}
