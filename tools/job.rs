//! `job`: waits for a job, a `bash` command still running at its timeout
//! that went on in the background, and says what it printed since the
//! model last looked and how it ended; or stops it and what it started.

use std::time::Duration;

use serde_json::Value;

use crate::tools::{
    Parameter, Signature, Tool, Tools,
    bash::{JOB_WAIT, LONGEST, OnProgress},
    number, optional_number, string,
};

pub const NAME: &str = "job";

pub const TOOL: Tool = Tool {
    name: NAME,
    signature,
    changes: true,
    describe,
    run: |tools, arguments| run_with(tools, arguments, None),
};

pub fn run_with(
    tools: &mut Tools,
    arguments: &Value,
    on_progress: Option<OnProgress>,
) -> Result<String, String> {
    let id = number(arguments, "id").ok_or_else(|| format!("{NAME} needs an 'id' number"))?;
    let wait = optional_number(arguments, "wait", "a number of seconds")?
        .unwrap_or(JOB_WAIT)
        .min(LONGEST);
    let stop = match arguments.get("stop") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(stop)) => *stop,
        Some(Value::String(stop)) if stop.trim() == "true" => true,
        Some(Value::String(stop)) if stop.trim() == "false" => false,
        Some(_) => return Err("'stop' is true or false".to_string()),
    };
    tools
        .bash
        .job_with(id, Duration::from_secs(wait), stop, on_progress)
}

fn signature() -> Signature {
    Signature {
        description: "Wait for a job, a bash command that went on past its timeout, and see what it printed since you last looked and whether it has ended; or stop it.".to_string(),
        parameters: vec![
            Parameter::integer("id", "The job's number, as bash gave it."),
            Parameter::integer(
                "wait",
                format!("Most seconds to wait for it to end (default {JOB_WAIT}, at most {LONGEST}; 0 to look without waiting)."),
            )
            .optional(),
            Parameter::boolean("stop", "true to stop the job and what it started.").optional(),
        ],
    }
}

fn describe(arguments: &Value) -> Option<String> {
    let id = number(arguments, "id")?;
    Some(
        match string(arguments, "stop").map(str::trim) == Some("true")
            || arguments.get("stop") == Some(&Value::Bool(true))
        {
            true => format!("stop job {id}"),
            false => format!("job {id}"),
        },
    )
}
