//! Probing a user-run chat completions server: discovering its base URL,
//! served model, context length, and whether it parses tool calls and
//! reasoning fields itself.

use std::time::Duration;

use serde_json::{Value, json};
use ureq::Agent;

use crate::{
    model::{Effort, Model},
    providers::{
        Kind, keys,
        openai::{Dialect, RequestMeta},
    },
};

use super::Endpoint;

const THOUGHT_IN_TEXT: &str = "reads the tool calls of a reply but sends its thought in the \
     text, and may make a call the model only thought of: start it with a --reasoning-parser for the model";

const UNANSWERED: &str = "did not answer whether it reads the tool calls of a reply, so dwim reads them \
     from the text, which a server started with a --tool-call-parser leaves out";

const ASKING: Duration = Duration::from_secs(5);

const PROBING: Duration = Duration::from_secs(120);

/// Enough tokens for a thought to begin.
const PROBE_TOKENS: usize = 8;

/// Where the user's server is, and the model's name there if it serves several.
#[derive(Clone, Debug, PartialEq)]
pub struct Address {
    pub url: String,
    pub model: Option<String>,
}

impl Address {
    pub fn base(&self) -> String {
        base_of(&self.url)
    }
}

/// What the server says it serves.
#[derive(Clone, Debug)]
pub struct Served {
    pub base: String,
    pub answered: bool,
    /// The model's name at the server.
    pub name: Option<String>,
    /// Which of dwim's models that is, if any.
    pub model: Option<Model>,
    pub context: Option<usize>,
    /// Whether the server parses tool calls itself.
    pub parses_tools: bool,
    /// What the user is warned of.
    pub warning: Option<&'static str>,
}

/// Lists choices before signing in. Only the key supplied for this address
/// may go to it. Discovery does not generate a completion.
pub fn discover(address: &Address, key: Option<&str>) -> Result<Vec<String>, String> {
    let base = address.base();
    let host = base
        .strip_prefix("https://")
        .or_else(|| base.strip_prefix("http://"));
    if host.is_none_or(|s| s.starts_with('/')) || base.contains(['@', '?', '#']) {
        return Err(
            "Enter an http:// or https:// server address without credentials or a query.".into(),
        );
    }
    let agent: Agent = Agent::config_builder()
        .timeout_global(Some(ASKING))
        .max_redirects(0)
        .build()
        .into();
    let mut request = agent.get(format!("{base}/models"));
    if let Some(key) = key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let mut response = request.call().map_err(|error| match error {
        ureq::Error::StatusCode(401 | 403) => "Check the API key for this server.".to_string(),
        _ => format!("Could not list models at {base}/models. Check the address and server."),
    })?;
    let list: Value = response
        .body_mut()
        .read_to_string()
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .ok_or("Expected a JSON model list. Check the server’s API base URL.")?;
    let mut names: Vec<_> = list["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| entry["id"].as_str())
        .filter(|id| !id.trim().is_empty())
        .map(str::to_owned)
        .collect();
    names.sort();
    names.dedup();
    if names.is_empty() {
        return Err("No models found. Load a model on the server and try again.".into());
    }
    Ok(names)
}

/// Asks the server at `address` what it serves.
pub fn served(address: &Address) -> Served {
    let key = keys::stored(Kind::Endpoint);
    ask_server(address.base(), address.model.clone(), key.as_deref())
}

/// Which of dwim's models a server's name for one is, ignoring case and punctuation.
pub fn recognize(name: &str) -> Option<Model> {
    let name = letters(name);
    Model::ALL
        .into_iter()
        .filter(|model| name.contains(&letters(model.name())))
        .max_by_key(|model| model.name().len())
}

/// `url` without the chat completions path, or with `/v1` added to a bare host.
pub fn base_of(url: &str) -> String {
    let url = url.trim_end_matches('/');
    let url = url.strip_suffix("/chat/completions").unwrap_or(url);
    let path = url.split_once("://").map_or(url, |(_, rest)| rest);
    if path.contains('/') {
        url.to_string()
    } else {
        format!("{url}/v1")
    }
}

fn ask_server(base: String, named: Option<String>, key: Option<&str>) -> Served {
    let agent: Agent = Agent::config_builder()
        .timeout_global(Some(ASKING))
        .build()
        .into();
    let get = |url: String| -> Option<Value> {
        let mut request = agent.get(url);
        if let Some(key) = key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let text = request.call().ok()?.into_body().read_to_string().ok()?;
        serde_json::from_str(&text).ok()
    };
    let Some(listing) = get(format!("{base}/models")) else {
        let name = named;
        let model = name.as_deref().and_then(recognize);
        return Served {
            base,
            answered: false,
            name,
            model,
            context: None,
            parses_tools: false,
            warning: None,
        };
    };
    let (name, listed) = listed(&listing, named);
    let context = listed
        .and_then(|model| model["max_model_len"].as_u64())
        .or_else(|| {
            let props = get(format!("{}/props", base.strip_suffix("/v1")?))?;
            props["default_generation_settings"]["n_ctx"].as_u64()
        })
        .map(|tokens| tokens as usize);
    let probing: Agent = Agent::config_builder()
        .timeout_global(Some(PROBING))
        .build()
        .into();
    let answer = name
        .as_deref()
        .map(|name| reading_calls(&probing, &base, name, key));
    let (parses_tools, warning) = match &answer {
        Some(Ok(events)) if thought_apart(events) => (true, None),
        Some(Ok(_)) => (true, Some(THOUGHT_IN_TEXT)),
        Some(Err(ureq::Error::StatusCode(_))) | None => (false, None),
        Some(Err(_)) => (false, Some(UNANSWERED)),
    };
    Served {
        model: name.as_deref().and_then(recognize),
        base,
        answered: true,
        name,
        context,
        parses_tools,
        warning,
    }
}

/// The server's answer to a short request that leaves the calls to it, if
/// it takes one.
fn reading_calls(
    agent: &Agent,
    base: &str,
    name: &str,
    key: Option<&str>,
) -> Result<String, ureq::Error> {
    let mut body = json!({
        "model": name,
        "messages": [{ "role": "user", "content": "Hi." }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "noop",
                "description": "Does nothing.",
                "parameters": { "type": "object", "properties": {} },
            },
        }],
        "stream": true,
        "max_tokens": PROBE_TOKENS,
    });
    let model = recognize(name).unwrap_or_default();
    let sampling = model.sampling();
    Endpoint::new(true).prepare_request(
        &mut body,
        RequestMeta {
            sampling: &sampling,
            effort: Some(Effort::Low),
            continuing: false,
        },
    );
    let mut request = agent.post(format!("{base}/chat/completions"));
    if let Some(key) = key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    request
        .header("Content-Type", "application/json")
        .send(body.to_string())?
        .into_body()
        .read_to_string()
}

/// Whether a streamed reply sends its thought apart from the text.
fn thought_apart(events: &str) -> bool {
    events
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .filter_map(|data| serde_json::from_str::<Value>(data.trim()).ok())
        .any(|event| {
            let delta = &event["choices"][0]["delta"];
            ["reasoning", "reasoning_content"].iter().any(|field| {
                delta[field]
                    .as_str()
                    .is_some_and(|thought| !thought.is_empty())
            })
        })
}

/// The model named, or else the only one listed, and its entry.
fn listed(listing: &Value, named: Option<String>) -> (Option<String>, Option<&Value>) {
    let models = listing["data"].as_array().map_or(&[][..], Vec::as_slice);
    match named {
        Some(name) => {
            let entry = models.iter().find(|model| model["id"] == name.as_str());
            (Some(name), entry)
        }
        None => match models {
            [model] => (model["id"].as_str().map(str::to_string), Some(model)),
            _ => (None, None),
        },
    }
}

fn letters(text: &str) -> String {
    text.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        thread,
    };

    use super::*;

    #[test]
    fn the_server_alone_is_asked_under_v1_and_any_other_address_as_given() {
        for (given, base) in [
            ("http://192.168.1.122:8080", "http://192.168.1.122:8080/v1"),
            ("localhost:11434/", "localhost:11434/v1"),
            ("http://localhost:8000/v1/", "http://localhost:8000/v1"),
            (
                "https://example.com/api/v1/chat/completions",
                "https://example.com/api/v1",
            ),
        ] {
            assert_eq!(base_of(given), base, "{given}");
        }
    }

    #[test]
    fn a_model_is_recognized_by_the_name_a_server_or_a_repository_gives_it() {
        for (name, model) in [
            (
                "/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf",
                Some(Model::Qwen35b),
            ),
            ("unsloth/Qwen4-35B-A3B-GGUF", Some(Model::Qwen35b)),
            ("qwen/qwen4-max", Some(Model::Qwen4Max)),
            ("thinkingmachines/inkling-2-mini", Some(Model::InklingMini)),
            ("unsloth/Inkling-2-Small-GGUF", Some(Model::InklingSmall)),
            ("llama3.3:70b", None),
        ] {
            assert_eq!(recognize(name), model, "{name}");
        }
    }

    #[test]
    fn the_name_and_room_come_from_the_one_model_listed_or_the_one_named() {
        let vllm = json!({ "data": [{ "id": "Qwen/Qwen4-35B-A3B", "max_model_len": 32768 }] });
        let (name, entry) = listed(&vllm, None);
        assert_eq!(name.as_deref(), Some("Qwen/Qwen4-35B-A3B"));
        assert_eq!(entry.unwrap()["max_model_len"], 32768);

        let ollama = json!({ "data": [{ "id": "qwen4:35b" }, { "id": "llama3.3:70b" }] });
        assert_eq!(listed(&ollama, None), (None, None));
        let (name, entry) = listed(&ollama, Some("llama3.3:70b".to_string()));
        assert_eq!(name.as_deref(), Some("llama3.3:70b"));
        assert_eq!(entry, Some(&ollama["data"][1]));
    }

    #[test]
    fn a_server_reads_the_calls_if_it_can_and_the_user_is_warned_if_it_sends_the_thought_in_the_text()
     {
        let apart = json!({ "reasoning_content": "The" });
        let in_text = json!({ "content": "The" });
        for (server, parses_tools, warning) in [
            (Server::Parsing(apart.clone()), true, None),
            (Server::Parsing(in_text), true, Some(THOUGHT_IN_TEXT)),
            (Server::NotParsing(apart.clone()), false, None),
            (Server::Slow(apart), true, None),
        ] {
            let served = served(&Address {
                url: server.clone().start(),
                model: None,
            });
            assert!(served.answered, "{served:?}");
            assert_eq!(served.parses_tools, parses_tools, "{server:?}: {served:?}");
            assert_eq!(served.warning, warning, "{server:?}");
        }
    }

    /// A server that lists one model and streams `delta` for a reply.
    #[derive(Clone, Debug)]
    enum Server {
        /// Takes `"auto"`.
        Parsing(Value),
        /// Refuses `"auto"`.
        NotParsing(Value),
        Slow(Value),
    }

    impl Server {
        /// Starts the server, and returns its address.
        fn start(self) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            thread::spawn(move || {
                for stream in listener.incoming() {
                    let mut reader = BufReader::new(stream.unwrap());
                    let (first, asked) = request(&mut reader);
                    let answer = self.answer(&first, &asked);
                    let _ = reader.get_mut().write_all(answer.as_bytes());
                }
            });
            url
        }

        /// The answer to a request whose first line is `first`.
        fn answer(&self, first: &str, asked: &Value) -> String {
            let (Server::Parsing(delta) | Server::NotParsing(delta) | Server::Slow(delta)) = self;
            let parsing = asked["tool_choice"] == "auto";
            let (status, kind, body) = match self {
                _ if first.starts_with("GET /v1/models") => (
                    "200 OK",
                    "application/json",
                    json!({ "data": [{ "id": "Qwen/Qwen4-35B-A3B", "max_model_len": 32768 }] })
                        .to_string(),
                ),
                Server::NotParsing(_) if parsing => (
                    "400 Bad Request",
                    "application/json",
                    json!({ "error": { "message": "\"auto\" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set" } })
                        .to_string(),
                ),
                _ => {
                    if let Server::Slow(_) = self {
                        thread::sleep(ASKING + Duration::from_secs(1));
                    }
                    (
                        "200 OK",
                        "text/event-stream",
                        format!(
                            "data: {}\n\ndata: [DONE]\n\n",
                            json!({ "choices": [{ "delta": delta }] })
                        ),
                    )
                }
            };
            format!(
                "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
        }
    }

    /// The first line of a request, and its body.
    fn request(reader: &mut BufReader<std::net::TcpStream>) -> (String, Value) {
        let mut first = String::new();
        reader.read_line(&mut first).unwrap();
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let line = line.trim().to_ascii_lowercase();
            if let Some(value) = line.strip_prefix("content-length:") {
                length = value.trim().parse().unwrap();
            }
            if line.is_empty() {
                break;
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        (first, serde_json::from_slice(&body).unwrap_or_default())
    }
}
