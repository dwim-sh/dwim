mod help;

use std::{env, io, path::PathBuf, time::Duration};

use argh::{EarlyExit, FromArgs};
use dwim::{
    harness::{Saved, Steering, journal},
    model::{Device, Model},
    providers::Kind,
    tools::Toolset,
};

use crate::{
    config::Config,
    session::{self, Settings},
};

/// A coding agent at the command line
#[derive(FromArgs)]
pub struct Opts {
    /// model to run: inkling2-mini or qwen4-35b-a3b, on this machine, at
    /// OpenRouter or at Vercel, or the larger of each family,
    /// inkling2-small or qwen4-max, at OpenRouter or Vercel, and
    /// inkling2-small at Cerebras too (default: the one /model last
    /// picked, else inkling2-mini, and at your own server the one it
    /// serves)
    #[argh(option)]
    pub model: Option<Model>,

    /// where the model runs: local, on this machine, openrouter, with the
    /// key in OPENROUTER_API_KEY, vercel, Vercel's AI Gateway, with the
    /// key in AI_GATEWAY_API_KEY, cerebras, with the key in
    /// CEREBRAS_API_KEY, or endpoint, your own server, whose address
    /// /login takes (default: where /model last picked, else endpoint
    /// where its address is kept, else local where the model runs here,
    /// and a host there is a key to where it does not)
    #[argh(option)]
    pub provider: Option<Kind>,

    /// device to run the model on: gpu (default), cpu, or the GPU through
    /// one API: cuda, vulkan, or metal
    #[argh(option, default = "Device::Gpu(None)", from_str_fn(device))]
    pub device: Device,

    /// tokens of conversation each session has room for (default: as
    /// many as fit in the device's free memory, shared among the sessions)
    #[argh(option, arg_name = "tokens")]
    pub context: Option<usize>,

    /// most sessions the model has room for at once, each with state and
    /// a context of its own beside the weights they share (default: 2)
    #[argh(option, arg_name = "n", from_str_fn(sessions))]
    pub sessions: Option<usize>,

    /// download the model if it is not yet, print the path of its weights,
    /// and exit
    #[argh(switch)]
    pub download: bool,

    /// print the version and exit
    #[argh(switch)]
    pub version: bool,

    /// print where the time went when the reply ends
    #[argh(switch)]
    pub stats: bool,

    /// time the model reading a page and generating at several depths of
    /// context, and print tokens a second for each
    #[argh(switch)]
    pub bench: bool,

    /// run the server that has the model, which sessions connect to, in the
    /// foreground; a session starts one itself when none is running
    #[argh(switch)]
    pub serve: bool,

    /// show thinking and expand new tool entries in the shell
    /// (/verbose toggles)
    #[argh(switch)]
    pub thinking: bool,

    /// most tokens the model may think at a time before it is made to act,
    /// or 0 for no limit (default: 2048)
    #[argh(
        option,
        arg_name = "tokens",
        default = "dwim::harness::THINKING_BUDGET.unwrap_or(0)"
    )]
    pub thinking_budget: usize,

    #[argh(
        option,
        hidden_help,
        description = "steering features to turn off for this session"
    )]
    pub steering_off: Option<Steering>,

    /// how much the model reasons before it replies, as its chat template
    /// asks it to: xhigh, high, medium or low (default: medium for
    /// inkling2-mini, low otherwise)
    #[argh(option, arg_name = "effort")]
    pub reasoning_effort: Option<dwim::model::Effort>,

    /// sampling temperature (default: what the model file recommends; 0
    /// always picks the likeliest token)
    #[argh(option, arg_name = "t", from_str_fn(temperature))]
    pub temperature: Option<f32>,

    /// tokens the model drafts ahead and verifies in one pass, or 0 to
    /// decode a token at a time (default: 4)
    #[argh(option, arg_name = "n", default = "dwim::inference::DRAFTS")]
    pub speculate: usize,

    /// program to run the model's shell commands through, as `shell -c
    /// command` (default: sh)
    #[argh(option, arg_name = "program")]
    pub shell: Option<PathBuf>,

    /// the tools the model works with: separate, a tool for each kind of
    /// work, or python, one tool whose code runs in a Python process kept
    /// for the session (default: separate)
    #[argh(option, arg_name = "set", default = "Toolset::Separate")]
    pub tools: Toolset,

    /// seconds the work has, which the model is told of and reminded of as
    /// they go by; whoever runs dwim stops it when they are up (default:
    /// no limit)
    #[argh(option, arg_name = "seconds", from_str_fn(seconds))]
    pub time_limit: Option<u64>,

    /// file to write the session's transcript to, as JSON Lines (default:
    /// a new file under ~/.local/state/dwim/projects/)
    #[argh(option, arg_name = "file")]
    pub transcript: Option<PathBuf>,

    /// go on with the conversation of an earlier session of this
    /// directory, by the name dwim gave when it ended, or with the one in
    /// a journal file
    #[argh(option, arg_name = "session")]
    pub resume: Option<String>,

    /// go on with the conversation of the session of this directory that
    /// was last at work
    #[argh(switch, long = "continue")]
    pub last: bool,

    /// prompt to answer without the shell, as the words after the options
    #[argh(positional, greedy)]
    pub prompt: Vec<String>,
}

impl Opts {
    /// The options as the command line gives them: a parse error prints
    /// the help, or the error, and exits.
    pub fn parse() -> Opts {
        let args: Vec<String> = env::args().collect();
        let command = args[0].rsplit('/').next().unwrap_or(&args[0]);
        let rest: Vec<&str> = args[1..].iter().map(String::as_str).collect();
        match Opts::from_args(&[command], &rest) {
            Ok(opts) => opts,
            Err(EarlyExit { output, status }) => {
                match status {
                    Ok(()) => print!("{}", help::help(&output, &rest)),
                    Err(()) => eprint!("{output}"),
                }
                std::process::exit(status.map_or(1, |()| 0));
            }
        }
    }

    /// How the model runs, as the options set it: the model `/model` last
    /// picked, where it picked it, if they name neither a model nor a
    /// provider.
    pub fn settings(&self, config: &Config) -> Settings {
        let kept = match (self.model, self.provider) {
            (None, None) => session::kept(config),
            _ => None,
        };
        let model = self
            .model
            .or(kept.map(|(_, model)| model))
            .unwrap_or_default();
        Settings {
            model,
            provider: self.provider.or(kept.map(|(provider, _)| provider)),
            device: self.device,
            context: self.context,
            sessions: self.sessions,
            thinking_budget: session::budget(self.thinking_budget),
            steering: self.steering_off.unwrap_or_else(|| config.steering()),
            effort: self
                .reasoning_effort
                .unwrap_or_else(|| model.default_effort()),
            temperature: self.temperature,
            speculate: self.speculate,
            shell: self.shell.clone(),
            tools: self.tools,
            time_limit: self.time_limit.map(Duration::from_secs),
            served: None,
        }
    }

    /// The conversation the session goes on with, if the options ask for
    /// one: that of the session `--resume` names, or of the last one at
    /// work in this directory with `--continue`.
    pub fn resumed(&self) -> io::Result<Option<Saved>> {
        let path = match (&self.resume, self.last) {
            (Some(session), _) => journal::named(session)?,
            (None, true) => journal::last()?,
            (None, false) => return Ok(None),
        };
        let saved = Saved::load(&path)?;
        if saved.is_empty() {
            return Err(io::Error::other(format!(
                "{} has no conversation to resume",
                path.display()
            )));
        }
        Ok(Some(saved))
    }

    /// What the options ask dwim to do. A switch that does something
    /// instead of a session wins over a prompt, and `--version` over the
    /// rest.
    pub fn command(&self) -> Command {
        let prompt = self.prompt.join(" ");
        let prompt = prompt.trim();
        if self.version {
            Command::Version
        } else if self.download {
            Command::Download
        } else if self.bench {
            Command::Bench
        } else if self.serve {
            Command::Serve
        } else if prompt.is_empty() {
            Command::Shell
        } else {
            Command::Once(prompt.to_string())
        }
    }
}

/// What dwim is asked to do.
pub enum Command {
    /// Print the version.
    Version,
    /// Download the model and print the path of its weights.
    Download,
    /// Time the model and print tokens a second.
    Bench,
    /// Run the server that has the model.
    Serve,
    /// Start an interactive session.
    Shell,
    /// Answer a prompt without the shell.
    Once(String),
}

/// A device as `--device` takes it.
fn device(value: &str) -> Result<Device, String> {
    match value {
        "cpu" => Ok(Device::Cpu),
        "gpu" => Ok(Device::Gpu(None)),
        _ => value
            .parse()
            .map(|api| Device::Gpu(Some(api)))
            .map_err(|_| {
                format!("unknown device '{value}' (expected gpu, cpu, cuda, vulkan, or metal)")
            }),
    }
}

/// A number of sessions as `--sessions` takes it: 1 or more.
fn sessions(value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(0) => Err("a server needs room for one session at least".to_string()),
        Ok(n) => Ok(n),
        Err(_) => Err("expected a number of sessions, 1 or more".to_string()),
    }
}

/// A temperature as `--temperature` takes it: a number, 0 or more.
fn temperature(value: &str) -> Result<f32, String> {
    match value.parse::<f32>() {
        Ok(t) if t.is_finite() && t >= 0.0 => Ok(t),
        _ => Err("expected a temperature, a number 0 or more".to_string()),
    }
}

/// A time limit as `--time-limit` takes it: 1 second or more.
fn seconds(value: &str) -> Result<u64, String> {
    match value.parse::<u64>() {
        Ok(seconds) if seconds > 0 => Ok(seconds),
        _ => Err("expected a number of seconds, 1 or more".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_steering_given_on_the_command_line_wins_over_the_config() {
        let config: Config = serde_json::from_str(r#"{"steering_off": ["nudge"]}"#).unwrap();
        let settings = |args: &[&str]| Opts::from_args(&["dwim"], args).unwrap().settings(&config);

        assert_eq!(settings(&[]).steering, "nudge".parse::<Steering>().unwrap());
        assert_eq!(
            settings(&["--steering-off", "go-on"]).steering,
            "go-on".parse::<Steering>().unwrap()
        );
        assert_eq!(
            settings(&["--steering-off", ""]).steering,
            Steering::default()
        );
    }

    #[test]
    fn a_model_or_provider_on_the_command_line_wins_over_the_one_kept() {
        let config: Config =
            serde_json::from_str(r#"{"model": {"name": "qwen4-max", "provider": "vercel"}}"#)
                .unwrap();
        let settings = |args: &[&str]| Opts::from_args(&["dwim"], args).unwrap().settings(&config);

        let named = settings(&["--model", "inkling2-mini"]);
        assert_eq!((named.model, named.provider), (Model::InklingMini, None));
        let placed = settings(&["--provider", "local"]);
        assert_eq!(
            (placed.model, placed.provider),
            (Model::default(), Some(Kind::Local))
        );
    }

    #[test]
    fn refuses_a_time_limit_of_nothing() {
        assert!(Opts::from_args(&["dwim"], &["--time-limit", "0"]).is_err());
        let opts = Opts::from_args(&["dwim"], &["--time-limit", "90"]).unwrap();
        assert_eq!(opts.time_limit, Some(90));
    }
}
