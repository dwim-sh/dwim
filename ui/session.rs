//! The agent with the user's configuration in its settings, for every
//! interface alike, and where a session's time has gone.

use std::{error::Error, time::Duration};

use crate::{
    agent,
    harness::{self, Harness, Transcript},
    model::{Model, Tally},
    providers::{Kind, endpoint, keys},
    ui::config::{self, Config},
};

pub use crate::agent::{
    Agent, Engine, Places, Session, Settings, Status, fetch_model, harness, load_model,
};

/// A thinking budget as the command line and the `/thinking-budget`
/// command give it: a number of tokens, or 0 for no limit.
pub fn budget(tokens: usize) -> Option<usize> {
    (tokens > 0).then_some(tokens)
}

/// Where `model` runs, as [`agent::provider`] finds with the places the
/// configuration has. Nowhere, if the command line named no provider and
/// the model can run neither here nor at a host without a key: the shell
/// starts without a model then, for `/login` to sign in.
pub fn provider(provider: Option<Kind>, model: Model) -> Result<Option<Kind>, Box<dyn Error>> {
    agent::provider(provider, model, &places(&Config::load()?))
}

/// Whether `model` can run at `kind` as things are, as [`agent::ready`]
/// says with the places the configuration has.
pub fn ready(kind: Kind, model: Model) -> bool {
    let config = Config::load().unwrap_or_default();
    agent::ready(kind, model, &places(&config))
}

/// Why `model` has nowhere to run, with the places `config` has.
pub fn nowhere(model: Model, config: &Config) -> String {
    agent::nowhere(model, &places(config))
}

/// The model `/model` last picked and where it runs, as `config` keeps
/// them, which a session starts on when the command line names neither:
/// nothing if the provider is disabled since, or the model can no longer
/// run there, as at a host signed out of.
pub fn kept(config: &Config) -> Option<(Kind, Model)> {
    config.model().filter(|&(kind, model)| {
        !config.disabled(kind) && agent::ready(kind, model, &places(config))
    })
}

/// Whether dwim is used for the first time, as far as what it keeps
/// tells: there is no configuration yet, and no key from signing in to a
/// host. The shell then asks where the model is to run, and does not
/// pick a provider by itself.
pub fn first_run() -> bool {
    let signed_in = |kind: Kind| !kind.is_local() && keys::stored(kind).is_some();
    config::path().is_some_and(|path| !path.exists()) && !agent::priority().any(signed_in)
}

/// Opens an agent, as [`Agent::open`] does, with the places the
/// configuration has.
pub fn load(
    settings: &Settings,
    transcript: Transcript,
    on_status: impl FnMut(Status) + Send + 'static,
) -> Result<Agent, Box<dyn Error>> {
    Agent::open(configured(settings)?, transcript, on_status)
}

/// Opens a session where the model runs, as [`agent::open`] does, with
/// the places the configuration has.
pub fn open(
    settings: &Settings,
    on_status: impl FnMut(Status) + Send + 'static,
) -> Result<(Session, String), Box<dyn Error>> {
    agent::open(&configured(settings)?, on_status)
}

/// Opens the session over, as [`agent::reopen`] does, with the places the
/// configuration has.
pub fn reopen(
    settings: &Settings,
    harness: &mut Harness<Session>,
    on_status: impl FnMut(Status) + Send + 'static,
) -> Result<(), Box<dyn Error>> {
    agent::reopen(&configured(settings)?, harness, on_status)
}

/// Goes on with the conversation on the model `settings` now name, as
/// [`agent::switch`] does, with the places the configuration has.
pub fn switch(
    settings: &Settings,
    harness: &mut Harness<Session>,
    on_status: impl FnMut(Status) + Send + 'static,
) -> Result<Kind, Box<dyn Error>> {
    agent::switch(&configured(settings)?, harness, on_status)
}

/// Asks the user's own server what it serves, as [`agent::follow_server`]
/// does, with the places the configuration has.
pub fn follow_server(settings: &mut Settings) -> Option<String> {
    settings.places = places(&Config::load().ok()?);
    agent::follow_server(settings)
}

pub fn server_address() -> Option<endpoint::Address> {
    Config::load().ok()?.endpoint()
}

/// `settings` with the places the configuration has as it is now: the
/// shell changes it while a session runs.
fn configured(settings: &Settings) -> Result<Settings, Box<dyn Error>> {
    Ok(Settings {
        places: places(&Config::load()?),
        ..settings.clone()
    })
}

/// Where a model may run, as `config` has it.
fn places(config: &Config) -> Places {
    Places {
        disabled: config.disabled_providers(),
        endpoint: config.endpoint(),
    }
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
    use super::*;

    #[test]
    fn a_session_does_not_start_on_the_model_kept_at_a_provider_disabled_since() {
        let mut config = Config::default();
        config.set_model(Kind::OpenRouter, Model::InklingSmall);
        config.set_disabled(Kind::OpenRouter, true);

        assert_eq!(kept(&config), None);
    }
}
