//! The providers as the shell's pickers list them: for `/model`, the
//! models each runs; for `/provider`, whether each is disabled; and for
//! `/login`, the remote providers and the keys to them.

use crate::{
    model::{Model, OnDisk, Weights},
    providers::{Auth, Kind, keys},
    sys::memory,
    ui::{
        config::Config,
        session::{self, ready},
    },
};

use super::{
    picker::{Account, Choice, Group},
    welcome::{Fetched, Offer, Standing, Welcome},
};

/// The providers a model can run at, each with the models it runs, for
/// the model picker, and whether there are more that it cannot: one that
/// is disabled in `config`, this machine without the memory for a model,
/// a cloud provider without a key to it. They are this machine first, then
/// the remote providers by name. Where the session's model runs, `current`,
/// is among them whatever is said of it, since the model does run there.
/// The user's own server lists only what it `served`, if known.
pub fn providers(
    config: &Config,
    current: Option<Kind>,
    served: Option<Model>,
) -> (Vec<Group>, bool) {
    let usable = |&kind: &Kind| {
        Some(kind) == current
            || (!config.disabled(kind) && Model::ALL.iter().any(|&model| ready(kind, model)))
    };
    let all = shown();
    let total = all.len();
    let groups: Vec<Group> = all
        .into_iter()
        .filter(usable)
        .map(|kind| Group {
            provider: kind,
            name: label(kind),
            models: match (kind, served) {
                (Kind::Endpoint, Some(model)) => vec![model],
                _ => Model::ALL
                    .into_iter()
                    .filter(|&model| kind.supports(model))
                    .collect(),
            },
        })
        .collect();
    let more = groups.len() < total;
    (groups, more)
}

/// The providers, for the provider picker: this machine first, then the
/// remote providers by name, each with whether it is disabled in `config`,
/// and what keeps a model from running there if anything does: this machine
/// wants the memory for a model, and a cloud provider a key to it.
pub fn provider_choices(config: &Config) -> Vec<Choice> {
    shown()
        .into_iter()
        .map(|kind| Choice {
            provider: kind,
            name: label(kind),
            problem: match kind {
                Kind::Endpoint => session::server_address()
                    .is_none()
                    .then(|| "no server · /login takes its address".to_string()),
                Kind::Local => memory::check().err().map(|e| e.to_string()),
                _ => keys::find(kind)
                    .is_none()
                    .then(|| "no key · /login signs in".to_string()),
            },
            disabled: config.disabled(kind),
        })
        .collect()
}

/// The welcome of the first run: this machine, the cloud providers in the
/// order a model is run at the first there is a key to, and the user's own
/// server, each with the model `model_at` says would run there, and how
/// things stand: on this machine whether it has the memory for the
/// model, and how much of the model's weights are downloaded; at a cloud
/// provider whether there is a key to it; at the server whether its address
/// is kept.
pub fn welcome(model_at: impl Fn(Kind) -> Model) -> Welcome {
    let offer = |kind: Kind| {
        let model = model_at(kind);
        let standing = match kind {
            Kind::Endpoint if session::server_address().is_some() => Standing::Ready,
            Kind::Endpoint => Standing::Wanted,
            Kind::Local => match (memory::check(), model.weights()) {
                (Err(e), _) => Standing::Unsupported(e.to_string()),
                (Ok(()), None) => {
                    Standing::Unsupported(format!("{model} does not run on this machine"))
                }
                (Ok(()), Some(weights)) => Standing::Weights(fetched(weights)),
            },
            _ if keys::find(kind).is_some() => Standing::Ready,
            _ => Standing::Wanted,
        };
        Offer {
            provider: kind,
            name: label(kind),
            model,
            standing,
        }
    };
    Welcome::new(
        offer(Kind::Local),
        Kind::CLOUD.into_iter().map(offer).collect(),
        offer(Kind::Endpoint),
    )
}

/// How much of `weights` is downloaded.
pub fn fetched(weights: &Weights) -> Fetched {
    match weights.dir().map(|dir| weights.on_disk(&dir)) {
        Some(OnDisk { files, of, .. }) if files == of => Fetched::Here,
        Some(OnDisk { files, .. }) if files > 0 => Fetched::Partial,
        _ => Fetched::Missing(weights.size()),
    }
}

/// The remote providers, each with what there is of a key to it, for the
/// sign-in picker: the environment's, which is used ahead of one kept and
/// is not the shell's to change, or one kept from signing in, or none;
/// then the user's own server.
pub fn accounts() -> Vec<Account> {
    let mut accounts: Vec<Account> = cloud_by_name()
        .into_iter()
        .map(|provider| {
            let kept = keys::stored(provider).is_some();
            let browser = matches!(provider.auth(), Auth::OAuth { .. });
            let note = if keys::from_env(provider).is_some() {
                format!("key in {}", provider.env_var().unwrap_or(""))
            } else if kept && browser {
                "signed in · enter signs in again".to_string()
            } else if kept {
                "signed in · enter takes another key".to_string()
            } else if browser {
                "sign in with your browser".to_string()
            } else {
                "paste a key".to_string()
            };
            Account {
                provider,
                note,
                kept,
            }
        })
        .collect();
    accounts.push(server_account());
    accounts
}

/// The providers in the order the pickers show them: this machine, then
/// the cloud providers by name, then the user's own server.
fn shown() -> Vec<Kind> {
    let mut kinds = Vec::with_capacity(Kind::CLOUD.len() + 2);
    kinds.push(Kind::Local);
    kinds.extend(cloud_by_name());
    kinds.push(Kind::Endpoint);
    kinds
}

/// The cloud providers sorted alphabetically by display name.
fn cloud_by_name() -> Vec<Kind> {
    let mut cloud = Kind::CLOUD.to_vec();
    cloud.sort_by_key(|kind| kind.name());
    cloud
}

/// What `kind` is called in a picker: this machine with a house by it.
fn label(kind: Kind) -> &'static str {
    if kind.is_local() {
        "Local 🏠"
    } else {
        kind.name()
    }
}

fn server_account() -> Account {
    let provider = Kind::Endpoint;
    let configured = Config::load().ok().and_then(|config| config.endpoint());
    let kept = configured.is_some() || keys::stored(provider).is_some();
    let note = match configured {
        Some(address) => format!("{} · enter changes it", address.url),
        None => "give the address of your llama.cpp or vLLM server".to_string(),
    };
    Account {
        provider,
        note,
        kept,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::tui::picker::Picker;

    #[test]
    fn the_users_own_server_offers_the_model_it_serves_alone() {
        let current = Some(Kind::Endpoint);
        let (groups, more) = providers(&Config::default(), current, Some(Model::Qwen35b));
        let endpoint = groups.iter().find(|group| group.provider == Kind::Endpoint);
        assert_eq!(endpoint.unwrap().models, [Model::Qwen35b]);

        let picker = Picker::new(groups, more, current, Model::Qwen35b);
        assert_eq!(picker.picked(), Some((Kind::Endpoint, Model::Qwen35b)));
    }
}
