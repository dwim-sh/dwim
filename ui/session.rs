//! A session with the model, shared by the terminal and graphical interfaces:
//! the settings it runs with, opening it on the server that has the model,
//! and the harness around it.

use std::{
    env,
    error::Error,
    path::PathBuf,
    time::{Duration, Instant},
};

use crate::{
    harness::{self, Harness, Journal, Steering, Transcript},
    inference::{self, Loaded, Progress},
    model::{Device, Effort, Model, Tally},
    providers::{
        Any, Conversation, Kind, cerebras,
        dwim::{self as server},
        endpoint,
        hosted::{self, Host},
        openrouter, vercel,
    },
    sys::memory,
    tools::Toolset,
    ui::config::{self, Config},
};

pub use crate::server::protocol::Status;

/// How the model runs, as the command line sets it.
#[derive(Clone)]
pub struct Settings {
    /// The model to run.
    pub model: Model,
    /// Where it runs, if the command line says.
    pub provider: Option<Kind>,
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
    /// What the user's own server said it serves when last asked.
    pub served: Option<endpoint::Served>,
}

impl Settings {
    /// The server the settings ask for.
    fn server(&self) -> server::Options {
        server::Options {
            model: self.model.name().to_string(),
            device: self.device,
            context: self.context,
            sessions: self.sessions,
        }
    }
}

/// A thinking budget as the command line and the `/thinking-budget`
/// command give it: a number of tokens, or 0 for no limit.
pub fn budget(tokens: usize) -> Option<usize> {
    (tokens > 0).then_some(tokens)
}

/// The session the harness runs on: a conversation at whichever provider
/// the model runs at.
pub type Session = Conversation<Any>;

/// The harness around the model, ready for a message.
pub struct Ready {
    pub harness: Harness<Session>,
    /// How long getting the model ready took: reaching the server, the
    /// loading if it was loading, and the system prompt.
    pub loading: Duration,
}

/// Where `model` runs: at `provider` if the command line named one, or
/// `/model` picked one that is kept, and otherwise at the user's own server if `/login` kept its address, or
/// else on this machine if it can, or at a host there is a key to:
/// OpenRouter, or else Vercel's AI Gateway, or else Cerebras, leaving out
/// the providers the configuration disables. Nowhere, if the command line
/// named no provider and the model can run neither here nor at a host
/// without a key: the shell starts without a model then, for `/login` to
/// sign in. A provider the command line names is only returned if the
/// model can run there: a local one needs this machine to have the memory
/// for it.
pub fn provider(provider: Option<Kind>, model: Model) -> Result<Option<Kind>, Box<dyn Error>> {
    match provider {
        Some(kind) if !runs(kind, model) => {
            let place = match kind.host() {
                None => "on this machine".to_string(),
                Some(host) => format!("at {}", host.name),
            };
            let named: Vec<String> = KINDS
                .into_iter()
                .filter(|&kind| kind != Kind::Endpoint && runs(kind, model))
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
            let config = Config::load()?;
            Ok(KINDS
                .into_iter()
                .find(|&kind| !config.disabled(kind) && ready(kind, model)))
        }
    }
}

/// The model `/model` last picked and where it runs, as `config` keeps
/// them, which a session starts on when the command line names neither:
/// nothing if the provider is disabled since, or the model can no longer
/// run there, as at a host signed out of.
pub fn kept(config: &Config) -> Option<(Kind, Model)> {
    config
        .model()
        .filter(|&(kind, model)| !config.disabled(kind) && ready(kind, model))
}

/// Whether dwim is used for the first time, as far as what it keeps
/// tells: there is no configuration yet, and no key from signing in to a
/// host. The shell then asks where the model is to run, and does not
/// pick a provider by itself.
pub fn first_run() -> bool {
    let signed_in = |kind: Kind| {
        kind.host()
            .is_some_and(|host| hosted::key::kept(host).is_some())
    };
    config::path().is_some_and(|path| !path.exists()) && !KINDS.into_iter().any(signed_in)
}

/// The providers, in the order a model is run at the first that can run
/// it.
const KINDS: [Kind; 5] = [
    Kind::Endpoint,
    Kind::Local,
    Kind::OpenRouter,
    Kind::Vercel,
    Kind::Cerebras,
];

/// Whether `model` can run at `kind` as things are: on this machine with
/// the memory for it, at a host that runs it with a key to the host, at
/// the user's own server once its address is kept.
pub fn ready(kind: Kind, model: Model) -> bool {
    runs(kind, model)
        && match kind {
            Kind::Local => memory::check().is_ok(),
            Kind::OpenRouter => openrouter::key().is_some(),
            Kind::Vercel => vercel::key().is_some(),
            Kind::Cerebras => cerebras::key().is_some(),
            Kind::Endpoint => server_address().is_some(),
        }
}

/// Whether `kind` is a provider of `model`: on this machine the ones with
/// weights, at Cerebras the preview Inkling 2 Small, and
/// on the user's own server and at the other hosts any.
pub fn runs(kind: Kind, model: Model) -> bool {
    match kind {
        Kind::Local => model.weights().is_some(),
        Kind::Cerebras => model == Model::InklingSmall,
        Kind::OpenRouter | Kind::Vercel | Kind::Endpoint => true,
    }
}

/// Why `model` has nowhere to run, when [`provider`] finds none: providers
/// of it are disabled in `config`, or else it does not run on this
/// machine, which leaves the hosts, without a key.
pub fn nowhere(model: Model, config: &Config) -> String {
    let disabled: Vec<&str> = KINDS
        .into_iter()
        .filter(|&kind| runs(kind, model) && config.disabled(kind))
        .map(name)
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
            let hosts: Vec<&str> = hosts(model).map(|host| host.name).collect();
            format!("{model} runs only at {}", either(&hosts))
        }
    }
}

/// The hosts `model` runs at, in the order it is run at the first there
/// is a key to.
fn hosts(model: Model) -> impl Iterator<Item = &'static Host> {
    KINDS
        .into_iter()
        .filter(move |&kind| kind != Kind::Endpoint && runs(kind, model))
        .filter_map(Kind::host)
}

/// `names` as a choice among them: "a", "a or b", "a, b or c".
fn either<T: AsRef<str>>(names: &[T]) -> String {
    let names: Vec<&str> = names.iter().map(AsRef::as_ref).collect();
    match names.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} or {last}", rest.join(", ")),
        _ => names.concat(),
    }
}

/// What `kind` is called in a sentence.
fn name(kind: Kind) -> &'static str {
    kind.host().map_or("Local", |host| host.name)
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

/// Reaches the server, starting one if none is running, opens a session
/// with the system prompt for the working directory, and builds the
/// harness around it with `settings`, keeping the session in `transcript`
/// and its conversation in `journal`, and going on with the conversation
/// the journal takes up, if it does. `on_status` is told what the server
/// is doing meanwhile, and after, when the session waits for another's
/// request.
pub fn load(
    settings: &Settings,
    transcript: Transcript,
    journal: Journal,
    on_status: impl FnMut(Status) + Send + 'static,
) -> Result<Ready, Box<dyn Error>> {
    let loading = Instant::now();
    let (session, system) = open(settings, on_status)?;
    let harness = harness(settings, session, system, transcript, journal)?;
    Ok(Ready {
        harness,
        loading: loading.elapsed(),
    })
}

/// Builds the harness around `session`, opened with the system prompt
/// `system`, with `settings`, keeping the session in `transcript` and its
/// conversation in `journal`, and going on with the conversation the
/// journal takes up, if it does.
pub fn harness(
    settings: &Settings,
    mut session: Session,
    system: String,
    transcript: Transcript,
    journal: Journal,
) -> Result<Harness<Session>, Box<dyn Error>> {
    let device = device(&mut session);
    let cwd = env::current_dir()?;
    let mut harness = Harness::new(session, &cwd, {
        let system = system.clone();
        move |session: &mut Session| session.start(&system, |_, _| {})
    })?;
    harness.set_steering(settings.steering);
    harness.set_thinking_budget(settings.thinking_budget);
    harness.set_model(settings.model);
    harness.set_toolset(settings.tools);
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
    harness.keep_journal(journal)?;
    Ok(harness)
}

/// Opens the session over on a server, starting one if none is running,
/// after the one it was on stopped, and reads the conversation so far
/// back into it. `on_status` is told what the server is doing, as with
/// [`load`].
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
/// the server is doing, as with [`load`].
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
/// keeps the answer in `settings` and runs that model. Returns what to tell
/// the user.
pub fn follow_server(
    settings: &mut Settings,
    model_given: bool,
    effort_given: bool,
) -> Option<String> {
    if provider(settings.provider, settings.model).ok()?? != Kind::Endpoint {
        return None;
    }
    let served = endpoint::served(&server_address()?);
    let mut note = follow(settings, &served, model_given, effort_given);
    if let Some(warning) = served.warning {
        note.push_str(&format!("\nwarning: {} {warning}", served.base));
    }
    settings.served = Some(served);
    Some(note)
}

pub fn server_address() -> Option<endpoint::Address> {
    Config::load().ok()?.endpoint()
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
             under \"endpoint\" in {}",
            served.base,
            settings.model,
            crate::ui::config::path()
                .map_or("config.json".into(), |path| path.display().to_string())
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
    match session.provider() {
        Any::Dwim(remote) => remote.device().to_string(),
        Any::Hosted(hosted) => format!("{} · {}", hosted.host().name, hosted.model()),
    }
}

/// Opens a session where the model runs, with the system prompt for the
/// working directory, which it returns with the session: on the server,
/// reached, or started if none is running, with `on_status` told what the
/// server is doing meanwhile, and after, when the session waits for
/// another's request; or at a host, where there is nothing to wait for.
pub fn open(
    settings: &Settings,
    mut on_status: impl FnMut(Status) + Send + 'static,
) -> Result<(Session, String), Box<dyn Error>> {
    let Some(kind) = provider(settings.provider, settings.model)? else {
        let nowhere = nowhere(settings.model, &Config::load()?);
        // By signing in where the host has a sign-in, and with a key in
        // the environment at any.
        let ways: Vec<String> = hosts(settings.model)
            .map(|host| match host.kind {
                Kind::OpenRouter => format!(
                    "at {} by signing in with /login in dwim, or by setting {}",
                    host.name, host.key
                ),
                _ => format!("at {} by setting {}", host.name, host.key),
            })
            .collect();
        return Err(format!("{nowhere}: run it {}", ways.join(", or ")).into());
    };
    // A host writes the effort's line into the prompt itself, as the
    // model's chat template does, so the line is written here only for
    // the model run here.
    let effort = settings.effort;
    let system = harness::system_prompt(
        &env::current_dir()?,
        settings.model,
        (kind == Kind::Local).then_some(effort),
        settings.tools,
    );
    let (model, context, temperature) = (settings.model, settings.context, settings.temperature);
    let hosted = match kind {
        Kind::Local => None,
        Kind::OpenRouter => Some(openrouter::open(model, effort, context, temperature)?),
        Kind::Vercel => Some(vercel::open(model, effort, context, temperature)?),
        Kind::Cerebras => Some(cerebras::open(model, effort, context, temperature)?),
        Kind::Endpoint => {
            let served = settings.served.as_ref().ok_or_else(endpoint::nowhere)?;
            Some(endpoint::open(served, model, effort, context, temperature))
        }
    };
    if let Some(hosted) = hosted {
        let mut session = Conversation::new(Any::Hosted(hosted));
        session.start(&system, |_, _| {})?;
        return Ok((session, system));
    }
    let connection = server::connect(&settings.server(), &mut on_status)?;
    on_status(Status::Opening);
    // A session that connects once the model is loaded, or part way
    // through, is told of the device and the size afterwards instead.
    let (mut device_told, mut size_told) = (false, false);
    let remote = connection.open(settings.temperature, settings.speculate, |status| {
        match status {
            Status::Device(_) => device_told = true,
            Status::Sized(_) => size_told = true,
            _ => {}
        }
        on_status(status)
    })?;
    if !device_told {
        on_status(Status::Device(remote.device().to_string()));
    }
    if !size_told {
        on_status(Status::Sized(remote.size()));
    }
    let mut session = Conversation::new(Any::Dwim(remote));
    session.start(&system, |read, total| {
        on_status(Status::Prompting { read, total })
    })?;
    if let Some(remote) = session.provider().dwim() {
        remote.on_status(on_status);
    }
    Ok((session, system))
}

/// Where `stats` say a session's time has gone, as lines, given how long loading the model took and
/// how long everything took: what is left over is the time outside the
/// model and the tools.
pub fn accounting(stats: &harness::Stats, loading: Duration, total: Duration) -> Vec<String> {
    let m = &stats.model;
    let row = |name: &str, count: String, seconds: f64, rate: String| {
        format!("{name:<8}{count:>13}{seconds:>8.1} s{rate:>11}")
    };
    let tokens = |name: &str, tally: &Tally| {
        row(
            name,
            format!("{} tokens", tally.tokens),
            tally.seconds,
            format!("{:.0} tok/s", tally.rate()),
        )
    };
    let accounted = loading.as_secs_f64()
        + m.cached.seconds
        + m.prompt.seconds
        + m.thought.seconds
        + m.answer.seconds
        + stats.tool_seconds;
    let mut lines = vec![
        row(
            "loading",
            String::new(),
            loading.as_secs_f64(),
            String::new(),
        ),
        row(
            "cached",
            format!("{} tokens", m.cached.tokens),
            m.cached.seconds,
            String::new(),
        ),
        tokens("prompt", &m.prompt),
        tokens("thought", &m.thought),
        tokens("answer", &m.answer),
        row(
            "tools",
            format!("{} calls", stats.calls),
            stats.tool_seconds,
            String::new(),
        ),
        row(
            "other",
            String::new(),
            (total.as_secs_f64() - accounted).max(0.0),
            String::new(),
        ),
        row("total", String::new(), total.as_secs_f64(), String::new()),
    ];
    // Drafting, after the tokens generated, where the model drafted.
    if m.drafted > 0 {
        lines.insert(
            5,
            format!(
                "{:<8}{:>13}{:>10}{:>11}",
                "drafts",
                format!("{} tokens", m.drafted),
                "",
                format!("{:.0}% kept", 100.0 * m.accepted as f64 / m.drafted as f64)
            ),
        );
    }
    // What a provider charged, where the model runs at one.
    if m.cost > 0.0 {
        lines.push(format!("{:<8}{:>13}", "cost", format!("${:.4}", m.cost)));
    }
    lines
        .into_iter()
        .map(|line| line.trim_end().to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use std::ops::ControlFlow;

    use crate::harness::Event;

    use super::*;

    #[test]
    fn a_session_does_not_start_on_the_model_kept_at_a_provider_disabled_since() {
        let mut config = Config::default();
        config.set_model(Kind::OpenRouter, Model::InklingSmall);
        config.set_disabled(Kind::OpenRouter, true);

        assert_eq!(kept(&config), None);
    }

    #[test]
    fn a_session_at_the_users_server_asks_for_the_model_it_runs_as_the_server_named_it() {
        let served = endpoint::Served {
            base: "http://localhost:8000/v1".to_string(),
            answered: true,
            name: Some("Qwen/Qwen4-35B-A3B".to_string()),
            model: Some(Model::Qwen35b),
            context: Some(32_768),
            host: &endpoint::HOST,
            warning: None,
        };
        let mut settings = endpoint_settings(Model::InklingMini);
        follow(&mut settings, &served, false, false);
        let hosted = endpoint::open(
            &served,
            settings.model,
            settings.effort,
            settings.context,
            settings.temperature,
        );

        assert_eq!(settings.model, Model::Qwen35b);
        assert_eq!(settings.effort, Model::Qwen35b.default_effort());
        assert_eq!(hosted.model(), "Qwen/Qwen4-35B-A3B");
        assert_eq!(crate::providers::Provider::capacity(&hosted), 32_768);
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

        let mut ready = load(&first, Transcript::none(), Journal::none(), |_| {}).unwrap();
        let harness = &mut ready.harness;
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
            let Any::Hosted(hosted) = harness.session().provider() else {
                panic!("the session did not switch to a hosted model");
            };
            let served = settings.served.as_ref().unwrap();
            assert_eq!(
                hosted.model(),
                served.name.as_deref().unwrap_or(settings.model.name())
            );
            let text = ask(harness, prompt);
            assert!(text.contains(label), "{text:?}");
        }
    }

    #[test]
    fn inkling_2_small_runs_at_cerebras_and_the_other_models_do_not() {
        assert!(runs(Kind::Cerebras, Model::InklingSmall));
        for model in [Model::Qwen35b, Model::Qwen4Max, Model::InklingMini] {
            assert!(
                !runs(Kind::Cerebras, model),
                "{model} does not run at Cerebras"
            );
        }
    }

    fn endpoint_settings(model: Model) -> Settings {
        Settings {
            model,
            provider: Some(Kind::Endpoint),
            device: Device::Cpu,
            context: None,
            sessions: None,
            thinking_budget: None,
            steering: Steering::default(),
            effort: model.default_effort(),
            temperature: None,
            speculate: 0,
            shell: None,
            tools: Toolset::Separate,
            time_limit: None,
            served: None,
        }
    }
}
