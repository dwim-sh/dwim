//! An agent, put together: the settings it runs with, where its model
//! runs, the session opened there with the system prompt, and the harness
//! around it. What the `dwim` command and a program that has the agent in
//! it both start from.
//!
//! An [`Agent`] is opened with [`Settings`] and sent messages, and
//! reports what it does in a turn as the harness's events:
//!
//! ```no_run
//! use std::{ops::ControlFlow, path::Path};
//!
//! use dwim::{
//!     agent::{Agent, Settings},
//!     harness::{Event, Transcript},
//!     model::Model,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let settings = Settings::new(Path::new("."), Model::InklingMini);
//! let mut agent = Agent::open(settings, Transcript::none(), |_status| {})?;
//! agent.send("What does this project do?", |event| {
//!     if let Event::Text(text) = event {
//!         print!("{text}");
//!     }
//!     ControlFlow::Continue(())
//! })?;
//! # Ok(())
//! # }
//! ```
//!
//! The model runs where the settings say: at a host there is a key to,
//! or on this machine, where [`Engine`] says what loads it. The settings
//! [`Settings::new`] makes load it in the program itself, as an
//! [`Embedded`] engine; `dwim` has it in a server of its own, which its
//! sessions share. The pieces an agent is opened from are here too, for a
//! program that opens the session on a thread of its own, as the shell
//! does: [`open`], [`harness()`], [`reopen`] and [`switch`].

mod engine;

use std::{
    error::Error,
    ops::ControlFlow,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use crate::{
    harness::{self, Event, Harness, Steering, Transcript},
    inference::{self, DRAFTS, Loaded, Progress},
    model::{Device, Effort, Model},
    providers::{self, Auth, Conversation, Kind, Params, dwim as server, endpoint, keys},
    sys::memory,
    tools::{self, Custom, Toolset},
};

pub use crate::{
    agent::engine::{Embedded, serve},
    server::protocol::Status,
};

/// How an agent runs: where it works, its model, and how the model runs.
#[derive(Clone)]
pub struct Settings {
    /// The directory the agent works in.
    pub dir: PathBuf,
    /// The model to run.
    pub model: Model,
    /// Whether the user named the model, which the user's own
    /// server does not override with the one it serves.
    pub model_given: bool,
    /// Where it runs, if that is settled.
    pub provider: Option<Kind>,
    /// Where it may run, if it is not.
    pub places: Places,
    /// Where the model is loaded, when it runs on this machine.
    pub engine: Engine,
    pub device: Device,
    /// Tokens of conversation to make room for in each session, or as
    /// many as fit.
    pub context: Option<usize>,
    /// Sessions to make room for at once, or the default.
    pub sessions: Option<usize>,
    /// Most tokens of a thought, if they are limited.
    pub thinking_budget: Option<usize>,
    pub steering: Steering,
    pub effort: Effort,
    /// Whether the user named the effort, which the user's own
    /// server does not override with the served model's default.
    pub effort_given: bool,
    /// The sampling temperature, or the model file's.
    pub temperature: Option<f32>,
    /// Tokens the model drafts after each token picked, or none.
    pub speculate: usize,
    /// The program the model's shell commands run through, or `sh`.
    pub shell: Option<PathBuf>,
    /// Which tools the model is given.
    pub tools: Toolset,
    /// The time the work has, if it is limited.
    pub time_limit: Option<Duration>,
    /// The tools the program gives the agent beside the agent's own.
    pub custom: Vec<Custom>,
    /// What the program tells the agent beside how the agent is told to
    /// behave, such as what its tools are for: it goes into the system
    /// prompt after that, ahead of the project's own instructions.
    pub instructions: Option<String>,
    /// What the user's own server said it serves when last asked.
    pub served: Option<endpoint::Served>,
}

/// Where a model may run when nothing says where: the user's own choices,
/// which the program keeps.
#[derive(Clone, Default)]
pub struct Places {
    /// The providers no model is run at unless one is named.
    pub disabled: Vec<Kind>,
    /// Where the user's own server is, if there is one.
    pub endpoint: Option<endpoint::Address>,
}

/// Where a model that runs on this machine is loaded.
#[derive(Clone)]
pub enum Engine {
    /// In a dwim server, a process of its own, which the sessions on this
    /// machine share: `program` is started with `--serve` when none is
    /// listening, and is `dwim`, or a program that serves as it does.
    Server { program: PathBuf },
    /// In this program, on a thread of it, once a session is opened: the
    /// sessions opened with clones of the engine share the model, which
    /// is dropped when the last of them and of the clones is.
    Embedded(Embedded),
}

impl Settings {
    /// The settings of an agent that works in `dir` on `model`, as `dwim`
    /// runs it unless told, but for where a model that runs on this
    /// machine is loaded, which is in this program: it runs where
    /// [`provider`] finds, on the GPU, with the context that fits, the
    /// thinking budget the harness has, and the effort the model reasons
    /// at by default.
    pub fn new(dir: &Path, model: Model) -> Self {
        Self {
            dir: dir.to_path_buf(),
            model,
            model_given: true,
            provider: None,
            places: Places::default(),
            engine: Engine::Embedded(Embedded::default()),
            device: Device::Gpu(None),
            context: None,
            sessions: None,
            thinking_budget: harness::THINKING_BUDGET,
            steering: Steering::default(),
            effort: model.default_effort(),
            effort_given: false,
            temperature: None,
            speculate: DRAFTS,
            shell: None,
            tools: Toolset::default(),
            time_limit: None,
            custom: Vec::new(),
            instructions: None,
            served: None,
        }
    }

    /// The server the settings ask for, started as `program`.
    fn server(&self, program: &Path) -> server::Options {
        server::Options {
            program: program.to_path_buf(),
            model: self.model.name().to_string(),
            device: self.device,
            context: self.context,
            sessions: self.sessions,
        }
    }
}

/// The session the harness runs on: a conversation at whichever provider
/// the model runs at.
pub type Session = Conversation;

/// An agent, ready for a message: the harness around a session with the
/// model, opened where the model runs.
pub struct Agent {
    harness: Harness<Session>,
    loading: Duration,
}

impl Agent {
    /// Opens a session where the model `settings` name runs, with the
    /// system prompt for the directory the agent works in, and builds the
    /// harness around it, keeping the session in `transcript`. A model that
    /// runs on this machine is loaded first if it is not, and fetched if
    /// its files are not there. `on_status` is told how that goes, and
    /// after, when the session waits for another's request.
    pub fn open(
        settings: Settings,
        transcript: Transcript,
        on_status: impl FnMut(Status) + Send + 'static,
    ) -> Result<Self, Box<dyn Error>> {
        let loading = Instant::now();
        let (session, system) = open(&settings, on_status)?;
        let harness = harness(&settings, session, system, transcript)?;
        Ok(Self {
            harness,
            loading: loading.elapsed(),
        })
    }

    /// Sends a message from the user and runs the turn it starts, to the
    /// reply that calls no tool, reporting what happens to `on_event`,
    /// which ends the turn early by breaking: what [`Harness::send`]
    /// does.
    pub fn send(
        &mut self,
        message: &str,
        on_event: impl FnMut(Event) -> ControlFlow<()>,
    ) -> Result<(), Box<dyn Error>> {
        self.harness.send(message, on_event)
    }

    /// The harness, for what else is asked of it: to compact the
    /// conversation, to go on with no one to answer, to set the plan
    /// aside.
    pub fn harness(&mut self) -> &mut Harness<Session> {
        &mut self.harness
    }

    /// Where the conversation's time has gone so far.
    pub fn stats(&self) -> harness::Stats {
        self.harness.stats()
    }

    /// How long getting the model ready took: reaching it, the loading
    /// if it was loading, and the system prompt.
    pub fn loading(&self) -> Duration {
        self.loading
    }
}

/// Where `model` runs: at `provider` if one is named, and otherwise at the
/// user's own server if there is one, or else on this machine if it can,
/// or at a cloud provider there is a key to, leaving out the ones
/// `places` disables. Nowhere, if no provider is named and the model can
/// run neither here nor anywhere there is a key to. A provider that is
/// named is only returned if the model can run there: a local one needs
/// this machine to have the memory for it.
pub fn provider(
    provider: Option<Kind>,
    model: Model,
    places: &Places,
) -> Result<Option<Kind>, Box<dyn Error>> {
    match provider {
        Some(kind) if !kind.supports(model) => {
            let place = if kind.is_local() {
                "on this machine".to_string()
            } else {
                format!("at {}", kind.name())
            };
            let named: Vec<String> = priority()
                .filter(|&kind| kind != Kind::Endpoint && kind.supports(model))
                .map(|kind| kind.to_string())
                .collect();
            Err(format!(
                "{model} does not run {place}: it runs with --provider {}",
                either(&named)
            )
            .into())
        }
        Some(Kind::Local) => {
            memory::check()?;
            Ok(Some(Kind::Local))
        }
        Some(kind) => Ok(Some(kind)),
        None => {
            Ok(priority()
                .find(|&kind| !places.disabled.contains(&kind) && ready(kind, model, places)))
        }
    }
}

/// The providers, in the order a model is run at the first that can run
/// it.
pub fn priority() -> impl Iterator<Item = Kind> {
    [Kind::Endpoint, Kind::Local].into_iter().chain(Kind::CLOUD)
}

/// Whether `model` can run at `kind` as things are: on this machine with
/// the memory for it, at a cloud provider that runs it with a key to it,
/// or at the user's own server once `places` says where it is.
pub fn ready(kind: Kind, model: Model, places: &Places) -> bool {
    kind.supports(model)
        && match kind {
            Kind::Local => memory::check().is_ok(),
            Kind::Endpoint => places.endpoint.is_some(),
            _ => keys::find(kind).is_some(),
        }
}

/// Why `model` has nowhere to run, when [`provider`] finds none: providers
/// of it are disabled in `places`, or else it does not run on this
/// machine, which leaves the cloud providers, without a key.
pub fn nowhere(model: Model, places: &Places) -> String {
    let disabled: Vec<&str> = priority()
        .filter(|&kind| kind.supports(model) && places.disabled.contains(&kind))
        .map(Kind::name)
        .collect();
    if !disabled.is_empty() {
        return format!(
            "{model} has nowhere to run with {} disabled",
            disabled.join(" and ")
        );
    }
    match memory::check() {
        Err(e) if model.weights().is_some() => e.to_string(),
        _ => {
            let names: Vec<&str> = cloud_providers(model).map(Kind::name).collect();
            format!("{model} runs only at {}", either(&names))
        }
    }
}

/// The cloud providers `model` runs at, in the order it is run at the first
/// there is a key to.
fn cloud_providers(model: Model) -> impl Iterator<Item = Kind> {
    Kind::CLOUD
        .into_iter()
        .filter(move |&kind| kind.supports(model))
}

/// `names` as a choice among them: "a", "a or b", "a, b or c".
fn either<T: AsRef<str>>(names: &[T]) -> String {
    let names: Vec<&str> = names.iter().map(AsRef::as_ref).collect();
    match names.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} or {last}", rest.join(", ")),
        _ => names.concat(),
    }
}

/// Fetches the model's files if they are not yet there, reporting the
/// download to `on_status`, and returns the directory they are in. Checks
/// first that this machine has the memory to run the model, so an
/// undersized machine fails before the weights are downloaded: every
/// caller means to run the model here.
pub fn fetch_model(
    model: Model,
    mut on_status: impl FnMut(Status),
) -> Result<PathBuf, Box<dyn Error>> {
    memory::check()?;
    let weights = model
        .weights()
        .ok_or_else(|| format!("{model} does not run on this machine"))?;
    let dir = weights.dir().ok_or("cannot determine the home directory")?;
    inference::fetch(weights, &dir, |progress| {
        on_status(Status::Downloading {
            file: progress.file.to_string(),
            done: progress.done,
            total: progress.total,
        })
    })?;
    Ok(dir)
}

/// Fetches the model if needed, opens the device, and loads the model
/// onto it in this process, sized for `sessions` sequences, reporting
/// each stage to `on_status`: what the server does, and `bench`.
pub fn load_model(
    settings: &Settings,
    sessions: usize,
    mut on_status: impl FnMut(Status),
) -> Result<Loaded, Box<dyn Error>> {
    let dir = fetch_model(settings.model, &mut on_status)?;
    Loaded::load(
        settings.model,
        &dir,
        settings.device,
        settings.context,
        sessions,
        |progress| {
            on_status(match progress {
                Progress::Device(name) => Status::Device(name),
                Progress::Sized(size) => Status::Sized(size),
                Progress::Weights { done, total } => Status::Weights { done, total },
            })
        },
    )
}

/// Builds the harness around `session`, opened with the system prompt
/// `system`, with `settings`, keeping the session in `transcript`.
pub fn harness(
    settings: &Settings,
    mut session: Session,
    system: String,
    transcript: Transcript,
) -> Result<Harness<Session>, Box<dyn Error>> {
    let device = device(&mut session);
    let mut harness = Harness::new(session, &settings.dir, {
        let system = system.clone();
        move |session: &mut Session| session.start(&system, |_, _| {})
    })?;
    harness.set_steering(settings.steering);
    harness.set_thinking_budget(settings.thinking_budget);
    harness.set_model(settings.model);
    harness.set_toolset(settings.tools);
    harness.add_tools(settings.custom.clone());
    if let Some(limit) = settings.time_limit {
        harness.set_time_limit(limit);
    }
    if let Some(shell) = settings.shell.clone() {
        harness.set_shell(shell);
    }
    harness.keep_transcript(
        transcript,
        settings.model.name(),
        &device,
        settings.effort,
        &system,
    );
    Ok(harness)
}

/// Opens the session over on a server, starting one if none is running,
/// after the one it was on stopped, and reads the conversation so far
/// back into it. `on_status` is told what the server is doing, as with
/// [`Agent::open`].
pub fn reopen(
    settings: &Settings,
    harness: &mut Harness<Session>,
    on_status: impl FnMut(Status) + Send + 'static,
) -> Result<(), Box<dyn Error>> {
    let (session, _) = open(settings, on_status)?;
    harness.reopen(session)
}

/// Goes on with the conversation on the model `settings` now name, where
/// that one runs, in place of the model it was on: opens a session there,
/// reads the conversation so far back into it, and notes the change in
/// the transcript. Returns where the model runs. `on_status` is told what
/// the server is doing, as with [`Agent::open`].
pub fn switch(
    settings: &Settings,
    harness: &mut Harness<Session>,
    on_status: impl FnMut(Status) + Send + 'static,
) -> Result<Kind, Box<dyn Error>> {
    harness.set_model(settings.model);
    reopen(settings, harness, on_status)?;
    let device = device(harness.session());
    harness.note_model(settings.model.name(), &device);
    Ok(harness.session().provider().kind())
}

/// Asks the user's own server, if the session runs there, what it serves,
/// keeps the answer in `settings` and runs that model, unless the command
/// line named it, as `settings` say. Returns what to tell the user.
pub fn follow_server(settings: &mut Settings) -> Option<String> {
    if provider(settings.provider, settings.model, &settings.places).ok()?? != Kind::Endpoint {
        return None;
    }
    let served = endpoint::served(settings.places.endpoint.as_ref()?);
    let mut note = follow(
        settings,
        &served,
        settings.model_given,
        settings.effort_given,
    );
    if let Some(warning) = served.warning {
        note.push_str(&format!("\nwarning: {} {warning}", served.base));
    }
    settings.served = Some(served);
    Some(note)
}

/// Has `settings` run the model `served` names, unless `model_given`, at
/// its default effort unless `effort_given`.
fn follow(
    settings: &mut Settings,
    served: &endpoint::Served,
    model_given: bool,
    effort_given: bool,
) -> String {
    if !served.answered {
        return format!(
            "warning: {} does not answer to say what it serves: running {}",
            served.base, settings.model
        );
    }
    let Some(name) = &served.name else {
        return format!(
            "{} names no one model it serves: running {}, or the model \"model\" names \
             under \"endpoint\" in config.json",
            served.base, settings.model
        );
    };
    let room = served.context.map_or(String::new(), |tokens| {
        format!(", with room for {tokens} tokens")
    });
    match served.model {
        Some(model) if model != settings.model && model_given => format!(
            "warning: {} serves {name}, which is {model}, but runs it as {} as --model says",
            served.base, settings.model
        ),
        Some(model) => {
            settings.model = model;
            if !effort_given {
                settings.effort = model.default_effort();
            }
            format!("{} serves {name}: running it as {model}{room}", served.base)
        }
        None => format!(
            "{} serves {name}, which is none of dwim's models: running it as {}{room}; \
             --model names the one it is",
            served.base, settings.model
        ),
    }
}

/// What a session's model runs on, as the transcript names it.
fn device(session: &mut Session) -> String {
    session.provider().target()
}

/// Opens a session where the model runs, with the system prompt for the
/// directory the agent works in, which it returns with the session: on
/// the server, reached, or started if none is running, or on the engine in
/// this program, as the settings have it, with `on_status` told what that
/// is doing meanwhile, and after, when the session waits for
/// another's request; or at a host, where there is nothing to wait for.
pub fn open(
    settings: &Settings,
    on_status: impl FnMut(Status) + Send + 'static,
) -> Result<(Session, String), Box<dyn Error>> {
    tools::distinct(&settings.custom)?;
    let Some(kind) = provider(settings.provider, settings.model, &settings.places)? else {
        let nowhere = nowhere(settings.model, &settings.places);
        // By signing in where the provider has OAuth, and with a key in
        // the environment at any.
        let ways: Vec<String> = cloud_providers(settings.model)
            .map(|kind| match kind.auth() {
                Auth::OAuth { env_var } => format!(
                    "at {} by signing in with /login in dwim, or by setting {env_var}",
                    kind.name()
                ),
                Auth::ApiKey { env_var, .. } => {
                    format!("at {} by setting {env_var}", kind.name())
                }
                Auth::None | Auth::Endpoint => unreachable!(),
            })
            .collect();
        return Err(format!("{nowhere}: run it {}", ways.join(", or ")).into());
    };
    // A remote provider writes the effort's line into the prompt itself, as
    // the model's chat template does, so the line is written here only for
    // the local dwim server.
    let effort = settings.effort;
    let system = harness::system_prompt(
        &settings.dir,
        settings.model,
        kind.is_local().then_some(effort),
        settings.tools,
        &settings.custom,
        settings.instructions.as_deref(),
    );
    if !kind.is_local() {
        let params = Params {
            model: settings.model,
            effort,
            context: settings.context,
            temperature: settings.temperature,
        };
        let client = providers::open_openai(kind, params, settings.served.as_ref())?;
        let mut session = Conversation::new(client);
        session.start(&system, |_, _| {})?;
        return Ok((session, system));
    }
    let on_status = Arc::new(Mutex::new(on_status));
    let mut notify = |status| (on_status.lock().unwrap())(status);
    let connection = match &settings.engine {
        Engine::Server { program } => server::connect(&settings.server(program), &mut notify)?,
        Engine::Embedded(embedded) => embedded.connect(settings)?,
    };
    let mut client = server::open(
        connection,
        settings.temperature,
        settings.speculate,
        &mut notify,
    )?;
    let busy = on_status.clone();
    client.on_status(move |status| (busy.lock().unwrap())(status));
    let mut session = Conversation::new(client);
    session.start(&system, |read, total| {
        notify(Status::Prompting { read, total })
    })?;
    Ok((session, system))
}

#[cfg(test)]
mod tests {
    use std::{env, ops::ControlFlow};

    use crate::harness::Event;

    use super::*;

    #[test]
    fn a_session_at_the_users_server_asks_for_the_model_it_runs_as_the_server_named_it() {
        let served = endpoint::Served {
            base: "http://localhost:8000/v1".to_string(),
            answered: true,
            name: Some("Qwen/Qwen4-35B-A3B".to_string()),
            model: Some(Model::Qwen35b),
            context: Some(32_768),
            parses_tools: false,
            warning: None,
        };
        let mut settings = endpoint_settings(Model::InklingMini);
        follow(&mut settings, &served, false, false);
        let client = endpoint::open(
            &served,
            Params {
                model: settings.model,
                effort: settings.effort,
                context: settings.context,
                temperature: settings.temperature,
            },
        );

        assert_eq!(settings.model, Model::Qwen35b);
        assert_eq!(settings.effort, Model::Qwen35b.default_effort());
        assert_eq!(client.model_id(), "Qwen/Qwen4-35B-A3B");
        assert_eq!(crate::providers::Provider::capacity(&client), 32_768);
    }

    #[test]
    #[ignore = "needs servers at DWIM_TEST_ENDPOINT and DWIM_TEST_SECOND_ENDPOINT"]
    fn real_endpoints_switch_without_losing_the_conversation() {
        let (Ok(first), Ok(second)) = (
            env::var("DWIM_TEST_ENDPOINT"),
            env::var("DWIM_TEST_SECOND_ENDPOINT"),
        ) else {
            eprintln!("skipped: set DWIM_TEST_ENDPOINT and DWIM_TEST_SECOND_ENDPOINT");
            return;
        };
        let settings_at = |url| {
            let served = endpoint::served(&endpoint::Address { url, model: None });
            assert!(served.answered, "{} did not answer /models", served.base);
            let mut settings = endpoint_settings(Model::Qwen35b);
            follow(&mut settings, &served, false, false);
            settings.temperature = Some(0.0);
            settings.served = Some(served);
            settings
        };
        let first = settings_at(first);
        let second = settings_at(second);
        assert_ne!(
            first.served.as_ref().unwrap().base,
            second.served.as_ref().unwrap().base,
            "use two distinct endpoints"
        );

        let mut ready = Agent::open(first.clone(), Transcript::none(), |_| {}).unwrap();
        let harness = ready.harness();
        let ask = |harness: &mut Harness<Session>, prompt| {
            let mut text = String::new();
            harness
                .send(prompt, |event| {
                    match event {
                        Event::Text(piece) => text.push_str(&piece),
                        Event::Call { name, .. } => panic!("unexpected tool call: {name}"),
                        _ => {}
                    }
                    ControlFlow::Continue(())
                })
                .unwrap();
            text
        };
        ask(
            harness,
            "Remember the label spruce-417 for my next question. Reply with OK.",
        );
        for (settings, prompt, label) in [
            (
                &second,
                "What label did I ask you to remember? Also remember the new label amber-826 for my next question.",
                "spruce-417",
            ),
            (
                &first,
                "What new label did I ask you to remember?",
                "amber-826",
            ),
        ] {
            switch(settings, harness, |_| {}).unwrap();
            let provider = harness.session().provider();
            assert_eq!(provider.kind(), Kind::Endpoint);
            let served = settings.served.as_ref().unwrap();
            assert_eq!(
                provider.target(),
                format!(
                    "{} · {}",
                    Kind::Endpoint.name(),
                    served.name.as_deref().unwrap_or(settings.model.name())
                )
            );
            let text = ask(harness, prompt);
            assert!(text.contains(label), "{text:?}");
        }
    }

    #[test]
    fn inkling_2_small_runs_at_cerebras_and_the_other_models_do_not() {
        assert!(Kind::Cerebras.supports(Model::InklingSmall));
        for model in [Model::Qwen35b, Model::Qwen4Max, Model::InklingMini] {
            assert!(
                !Kind::Cerebras.supports(model),
                "{model} does not run at Cerebras"
            );
        }
    }

    fn endpoint_settings(model: Model) -> Settings {
        Settings {
            model_given: false,
            provider: Some(Kind::Endpoint),
            device: Device::Cpu,
            thinking_budget: None,
            speculate: 0,
            ..Settings::new(&env::temp_dir(), model)
        }
    }
}
