//! The server that has the model: `dwim --serve`.
//!
//! It speaks the OpenAI chat completions API over HTTP, to dwim's own
//! sessions and to any other program that speaks it. A session starts one
//! itself when none is listening, detached from its terminal with its
//! standard error in a log file, so this is for running the server by
//! hand: in the foreground, with what it reports on standard error. It
//! listens before it loads the model, so that the sessions that open
//! meanwhile see the loading, and exits once it has gone a while without
//! a session or a request.

use std::error::Error;

use dwim::{
    inference::Loaded,
    server::{self, Hello, Server},
};

use crate::{
    session::{self, Settings},
    stderr::Stderr,
};

/// Runs the server with the model as `settings` have it, until it exits.
pub fn run(settings: &Settings) -> Result<(), Box<dyn Error>> {
    let address = server::address();
    let sessions = settings.sessions.unwrap_or(Loaded::SESSIONS);
    if sessions == 0 {
        return Err("a server needs room for one session at least".into());
    }
    let hello = Hello {
        model: settings.model.name().to_string(),
        device: settings.device.to_string(),
        context: settings.context,
        room: sessions,
    };
    let server = Server::bind(&address, hello)?;
    eprintln!("listening on http://{}", server.address());
    let mut stderr = Stderr::new();
    let model = match session::load_model(settings, sessions, |status| {
        stderr.report(&status);
        server.status(&status);
    }) {
        Ok(model) => model,
        Err(e) => {
            server.fail(&e.to_string());
            return Err(e);
        }
    };
    let format = model.format().clone();
    let (device, size) = (model.device().to_string(), model.size());
    let temperature = settings.temperature;
    let sampler = model.sampler();
    server.run(Box::new(model), format, device, size, move |asked| {
        sampler(asked.or(temperature))
    })
}
