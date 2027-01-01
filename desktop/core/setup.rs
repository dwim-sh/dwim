//! Model setup outside the project and its sandbox. Secrets come over
//! standard input and are never part of the reply.

use std::{error::Error, io};

use dwim::{
    model::Model,
    providers::{
        Kind,
        endpoint::{self, Address},
        keys,
    },
    ui::{
        config::Config,
        session::{self, Status},
    },
};
use serde::Deserialize;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Deserialize)]
struct Request {
    action: String,
    #[serde(default)]
    provider: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    key: String,
    #[serde(default)]
    reuse: bool,
}

pub fn run() -> Result<()> {
    let request = serde_json::from_reader(io::stdin())?;
    match answer(request) {
        Ok(reply) => println!("{reply}"),
        Err(error) => println!("{}", json!({"error": error.to_string()})),
    }
    Ok(())
}

fn answer(request: Request) -> Result<Value> {
    let mut config = Config::load()?;
    if request.action == "status" {
        return Ok(status(&config));
    }
    let kind: Kind = request.provider.parse()?;
    if request.reuse && kind != Kind::Endpoint {
        return Err("Only a server can reuse an endpoint key.".into());
    }
    let mut key = request.key.trim().to_owned();
    let model = if kind == Kind::Endpoint {
        let address = Address {
            url: request.url.trim().to_owned(),
            model: Some(request.model.clone()),
        };
        if request.reuse {
            if config
                .endpoint()
                .is_none_or(|saved| saved.base() != address.base())
            {
                return Err("Enter a new key for this address.".into());
            }
            key = keys::stored(kind).ok_or("The saved key is missing.")?;
        }
        let names = endpoint::discover(&address, (!key.is_empty()).then_some(key.as_str()))?;
        if request.action == "discover" {
            return Ok(json!({"models": names}));
        }
        if !names.contains(&request.model) {
            return Err("That model is no longer listed. Find models again.".into());
        }
        config.set_endpoint(Some(address));
        endpoint::recognize(&request.model).unwrap_or_default()
    } else {
        request.model.parse()?
    };
    if request.action != "save" || !kind.supports(model) {
        return Err("Choose a supported model.".into());
    }
    if kind == Kind::Local {
        session::fetch_model(model, |status| {
            if let Status::Downloading { done, total, .. } = status {
                println!("{}", json!({"done":done, "total":total}));
            }
        })?;
        // The shell may have changed unrelated settings during the download.
        config = Config::load()?;
    } else if kind != Kind::Endpoint {
        if key.is_empty() && keys::find(kind).is_none() {
            return Err("Enter an API key.".into());
        }
        if !key.is_empty() && keys::from_env(kind).is_some() {
            return Err(
                "An environment key takes precedence. Leave the key field empty to use it.".into(),
            );
        }
    }
    config.set_disabled(kind, false);
    config.set_model(kind, model);
    let old = keys::stored(kind);
    let change =
        kind != Kind::Local && !request.reuse && (kind == Kind::Endpoint || !key.is_empty());
    if change {
        replace(kind, &key)?;
    }
    if let Err(error) = config.save() {
        if change {
            replace(kind, old.as_deref().unwrap_or_default())?;
        }
        return Err(error);
    }
    Ok(status(&config))
}

fn replace(kind: Kind, key: &str) -> Result<()> {
    if key.is_empty() {
        keys::remove(kind)?;
    } else {
        keys::store(kind, key)?;
    }
    Ok(())
}

fn status(config: &Config) -> Value {
    let saved = config.endpoint();
    // Existing CLI users may have an endpoint but no explicit /model
    // choice. Show the same default the agent would use. Don't start a
    // download implicitly just because a configuration file exists.
    let picked = session::kept(config).or_else(|| {
        let model = Model::default();
        let kind = session::provider(None, model).ok()??;
        Some((kind, model))
    });
    let (kind, model) = picked.unwrap_or((Kind::Local, Model::default()));
    let first = session::first_run()
        || picked.is_none()
        || (kind.is_local() && remaining(model) != Some(0));
    let choices: Vec<_> = [Kind::Local, Kind::Endpoint]
        .into_iter()
        .chain(Kind::CLOUD)
        .map(|provider| {
            let models: Vec<_> = Model::ALL
                .into_iter()
                .filter(|&m| provider.supports(m))
                .map(|m| {
                    let bytes = if provider.is_local() {
                        remaining(m)
                    } else {
                        None
                    };
                    json!({"name": m.name(), "title": m.title(), "bytes": bytes})
                })
                .collect();
            json!({"id": provider.to_string(), "name": provider.name(), "models":models,
                   "hasKey": keys::find(provider).is_some()})
        })
        .collect();
    json!({"choices": choices, "provider":kind.to_string(), "model":model.name(),
           "url":saved.as_ref().map(|a| &a.url), "served":saved.and_then(|a| a.model),
           "first":first})
}

fn remaining(model: Model) -> Option<u64> {
    let weights = model.weights()?;
    let found = weights.dir().map_or(0, |dir| weights.on_disk(&dir).bytes);
    Some(weights.size().saturating_sub(found))
}
