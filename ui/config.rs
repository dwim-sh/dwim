//! What the `dwim` command keeps from one run to the next: the model
//! picked and where it runs, the providers that are disabled, where the
//! user's own server is, and whether the dwim server is stopped when the
//! shell exits. It is a JSON file in the user's configuration directory,
//! written by the shell's `/model`, `/provider`, `/login` and `/server
//! on-exit` and fit to edit by hand:
//!
//! ```json
//! {
//!   "model": { "name": "inkling2-mini", "provider": "openrouter" },
//!   "disabled_providers": ["local"],
//!   "endpoint": { "url": "http://localhost:8080", "model": "Qwen/Qwen4-35B-A3B" },
//!   "stop_server_on_exit": true
//! }
//! ```

use std::{
    error::Error,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    harness::Steering,
    model::Model,
    providers::{Kind, endpoint::Address},
    sys,
};

/// The configuration, as the file has it.
#[derive(Default, Deserialize, Serialize)]
pub struct Config {
    /// The model `/model` last picked, which a session starts on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model: Option<Picked>,
    /// The providers that are disabled, by the names `--provider` takes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    disabled_providers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    endpoint: Option<Endpoint>,
    #[serde(default, skip_serializing_if = "Steering::is_default")]
    steering_off: Steering,
    /// Whether the dwim server is stopped when the shell exits, which the
    /// shell asks the first time it is quit with the server running.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stop_server_on_exit: Option<bool>,
    /// What else the file has, which is another version's to read.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

impl Config {
    /// The user's configuration, which is empty where there is no file.
    pub fn load() -> Result<Self, Box<dyn Error>> {
        match path() {
            Some(path) => Self::read(&path),
            None => Ok(Self::default()),
        }
    }

    /// The configuration in the file at `path`, which is empty if there is
    /// no such file.
    pub fn read(path: &Path) -> Result<Self, Box<dyn Error>> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(format!("{}: {e}", path.display()).into()),
        };
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    /// The model `/model` last picked and the provider it was picked at,
    /// if this version of dwim knows both by name.
    pub fn model(&self) -> Option<(Kind, Model)> {
        let picked = self.model.as_ref()?;
        Some((picked.provider.parse().ok()?, picked.name.parse().ok()?))
    }

    /// Keeps `model` at `provider` as what a session starts on.
    pub fn set_model(&mut self, provider: Kind, model: Model) {
        self.model = Some(Picked {
            name: model.name().to_string(),
            provider: provider.to_string(),
        });
    }

    /// Whether `provider` is disabled: a model runs there only when the
    /// command line names it.
    pub fn disabled(&self, provider: Kind) -> bool {
        let name = provider.to_string();
        self.disabled_providers.contains(&name)
    }

    /// The providers that are disabled: those of the names the file has
    /// that are a provider's.
    pub fn disabled_providers(&self) -> Vec<Kind> {
        self.disabled_providers
            .iter()
            .filter_map(|name| name.parse().ok())
            .collect()
    }

    /// Disables `provider`, or enables it again.
    pub fn set_disabled(&mut self, provider: Kind, disabled: bool) {
        let name = provider.to_string();
        self.disabled_providers.retain(|other| *other != name);
        if disabled {
            self.disabled_providers.push(name);
        }
    }

    pub fn endpoint(&self) -> Option<Address> {
        let endpoint = self.endpoint.as_ref()?;
        Some(Address {
            url: endpoint.url.clone(),
            model: endpoint.model.clone(),
        })
    }

    pub fn steering(&self) -> Steering {
        self.steering_off
    }

    /// Whether the dwim server is stopped when the shell exits, if it was
    /// said yet.
    pub fn stop_server_on_exit(&self) -> Option<bool> {
        self.stop_server_on_exit
    }

    /// Keeps whether the dwim server is stopped when the shell exits.
    pub fn set_stop_server_on_exit(&mut self, stop: bool) {
        self.stop_server_on_exit = Some(stop);
    }

    pub fn set_endpoint(&mut self, address: Option<Address>) {
        self.endpoint = address.map(|address| Endpoint {
            url: address.url,
            model: address.model,
        });
    }

    /// Keeps the configuration for the runs to come.
    pub fn save(&self) -> Result<(), Box<dyn Error>> {
        let path = path().ok_or("there is no directory to keep the configuration in")?;
        self.write(&path)
    }

    /// Writes the configuration to the file at `path`, in a directory
    /// made for it if there is none: to a file beside it first, which
    /// then takes its place, so that the file is never half written.
    pub fn write(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        let failed = |e: io::Error| format!("{}: {e}", path.display());
        if let Some(dir) = path.parent() {
            sys::fs::create_private_dir(dir).map_err(failed)?;
        }
        let text = serde_json::to_string_pretty(self)?;
        let partial = path.with_extension("json.partial");
        let mut file = sys::fs::create_private(&partial).map_err(failed)?;
        writeln!(file, "{text}").map_err(failed)?;
        fs::rename(&partial, path).map_err(failed)?;
        Ok(())
    }
}

/// A model and where it runs, by the names `--model` and `--provider`
/// take.
#[derive(Deserialize, Serialize)]
struct Picked {
    name: String,
    provider: String,
}

#[derive(Deserialize, Serialize)]
struct Endpoint {
    url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model: Option<String>,
}

/// Where the configuration is kept: in the user's configuration directory
/// (`~/.config`, or on macOS `~/Library/Application Support`).
pub fn path() -> Option<PathBuf> {
    Some(sys::dirs::config()?.join("dwim").join("config.json"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_server_given_to_login_is_kept_when_a_provider_is_disabled() {
        let dir = std::env::temp_dir().join(format!("dwim-config-{}", std::process::id()));
        let path = dir.join("config.json");
        let server = Address {
            url: "http://localhost:8080".to_string(),
            model: Some("Qwen/Qwen4-35B-A3B".to_string()),
        };
        let mut config = Config::default();
        config.set_endpoint(Some(server.clone()));
        config.write(&path).unwrap();

        let mut config = Config::read(&path).unwrap();
        config.set_disabled(Kind::Local, true);
        config.write(&path).unwrap();
        let config = Config::read(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        assert_eq!(config.endpoint(), Some(server));
        assert!(config.disabled(Kind::Local));
    }

    #[test]
    fn the_model_picked_is_kept_when_a_provider_is_disabled() {
        let dir = std::env::temp_dir().join(format!("dwim-picked-{}", std::process::id()));
        let path = dir.join("config.json");
        let mut config = Config::default();
        config.set_model(Kind::OpenRouter, Model::InklingSmall);
        config.write(&path).unwrap();

        let mut config = Config::read(&path).unwrap();
        config.set_disabled(Kind::Local, true);
        config.write(&path).unwrap();
        let config = Config::read(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        assert_eq!(
            config.model(),
            Some((Kind::OpenRouter, Model::InklingSmall))
        );
    }

    #[test]
    fn the_stop_server_on_exit_answer_is_kept_when_a_provider_is_disabled() {
        let dir = std::env::temp_dir().join(format!("dwim-stop-server-{}", std::process::id()));
        let path = dir.join("config.json");
        let mut config = Config::default();
        config.set_stop_server_on_exit(true);
        config.write(&path).unwrap();

        let mut config = Config::read(&path).unwrap();
        config.set_disabled(Kind::Local, true);
        config.write(&path).unwrap();
        let config = Config::read(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        assert_eq!(config.stop_server_on_exit(), Some(true));
        assert!(config.disabled(Kind::Local));
    }

    #[test]
    fn a_model_picked_that_this_version_does_not_know_is_no_pick() {
        let config: Config =
            serde_json::from_str(r#"{"model": {"name": "inkling9", "provider": "openrouter"}}"#)
                .unwrap();

        assert_eq!(config.model(), None);
    }

    #[test]
    fn names_the_file_with_an_unknown_steering_feature() {
        let dir = std::env::temp_dir().join(format!("dwim-steering-{}", std::process::id()));
        let path = dir.join("config.json");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&path, r#"{"steering_off": ["nudge", "goon"]}"#).unwrap();
        let error = Config::read(&path).err().unwrap().to_string();
        fs::remove_dir_all(&dir).unwrap();

        assert!(error.contains(&path.display().to_string()), "{error}");
        assert!(error.contains("goon"), "{error}");
    }
}
