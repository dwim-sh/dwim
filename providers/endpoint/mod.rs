//! The user's own chat completions server, such as llama.cpp's or vLLM's.

use std::{
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use ureq::Agent;

use crate::{
    model::{Effort, Model},
    providers::{
        Kind, Params,
        completions::{Client, Config, Dialect, RequestMeta},
        keys,
    },
};

const THOUGHT_IN_TEXT: &str = "reads the tool calls of a reply but sends its thought in the \
     text, and may make a call the model only thought of: start it with a --reasoning-parser for the model";

const UNANSWERED: &str = "did not answer whether it reads the tool calls of a reply, so dwim reads them \
     from the text, which a server started with a --tool-call-parser leaves out";

/// Dialect for a user-run chat completions server (such as llama.cpp or vLLM).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Endpoint {
    /// Whether the server parses tool calls itself (`tool_choice: "auto"`),
    /// rather than leaving `<tool_call>` blocks in the text for dwim to parse.
    pub parses_tools: bool,
    /// Whether to poll llama.cpp `/slots` before continuing a cut thought.
    pub settle_slots: bool,
}

impl Endpoint {
    /// Creates an endpoint dialect with slot settling enabled.
    pub const fn new(parses_tools: bool) -> Self {
        Self {
            parses_tools,
            settle_slots: true,
        }
    }
}

impl Dialect for Endpoint {
    fn kind(&self) -> Kind {
        Kind::Endpoint
    }

    fn prepare_request(&self, body: &mut Value, meta: RequestMeta<'_>) {
        body["stream_options"] = json!({ "include_usage": true });
        body["reasoning_format"] = json!("deepseek");
        // When dwim parses calls from the text, vLLM refuses tools without a
        // tool parser unless told not to parse them.
        if body.get("tools").is_some() {
            body["tool_choice"] = json!(if self.parses_tools { "auto" } else { "none" });
        }
        if meta.sampling.top_k > 0 {
            body["top_k"] = json!(meta.sampling.top_k);
        }
        body["chat_template_kwargs"] = match meta.effort {
            Some(effort) => json!({ "reasoning_effort": effort.name() }),
            None => json!({ "enable_thinking": false }),
        };
        match meta.effort.filter(|&effort| effort != Effort::Xhigh) {
            Some(effort) => body["reasoning_effort"] = json!(effort.name()),
            None => {
                if let Some(body) = body.as_object_mut() {
                    body.remove("reasoning_effort");
                }
            }
        }
        for message in body["messages"].as_array_mut().into_iter().flatten() {
            if let Some(thought) = message.get("reasoning").cloned() {
                message["reasoning_content"] = thought;
            }
        }
        match (meta.continuing, body.as_object_mut()) {
            (true, _) => {
                body["continue_final_message"] = json!(true);
                body["add_generation_prompt"] = json!(false);
            }
            (false, Some(fields)) => {
                fields.remove("continue_final_message");
                fields.remove("add_generation_prompt");
            }
            (false, None) => {}
        }
    }

    fn auth_refused_hint(&self) -> &'static str {
        "/login takes a key the server takes"
    }

    fn inline_thinking(&self) -> bool {
        true
    }

    fn supports_continuation(&self) -> bool {
        true
    }

    fn before_continue(&self, agent: &Agent, url: &str, api_key: Option<&str>) {
        if self.settle_slots {
            settle(agent, url, api_key);
        }
    }
}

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

const ASKING: Duration = Duration::from_secs(5);

const PROBING: Duration = Duration::from_secs(120);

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

pub fn nowhere() -> String {
    "there is no server to ask: /login takes its address, as http://localhost:8080".to_string()
}

/// Asks the server at `address` what it serves.
pub fn served(address: &Address) -> Served {
    let key = keys::stored(Kind::Endpoint);
    ask_server(address.base(), address.model.clone(), key.as_deref())
}

/// Opens a client at the server `served` describes, without probing it again.
pub fn open(served: &Served, mut params: Params) -> Client {
    params.context = match (params.context, served.context) {
        (Some(asked), Some(room)) => Some(asked.min(room)),
        (asked, room) => asked.or(room),
    };
    let api_key = keys::stored(Kind::Endpoint);
    let model_id = served
        .name
        .clone()
        .unwrap_or_else(|| params.model.name().to_string());
    let url = format!("{}/chat/completions", served.base);
    Client::new(
        Endpoint::new(served.parses_tools),
        Config::new(url, api_key, model_id, params),
    )
}

/// `url` without the chat completions path, or with `/v1` added to a bare host.
fn base_of(url: &str) -> String {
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

/// Enough tokens for a thought to begin.
const PROBE_TOKENS: usize = 8;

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

/// Which of dwim's models a server's name for one is, ignoring case and punctuation.
pub fn recognize(name: &str) -> Option<Model> {
    let name = letters(name);
    Model::ALL
        .into_iter()
        .filter(|model| name.contains(&letters(model.name())))
        .max_by_key(|model| model.name().len())
}

fn letters(text: &str) -> String {
    text.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Most time [`settle`] waits in all, its requests to the server too.
const SETTLING: Duration = Duration::from_secs(3);

/// How long [`settle`] waits between its first two looks at the server's
/// slots; it waits twice as long each time after, up to [`LOOKS_APART`].
const FIRST_LOOK: Duration = Duration::from_millis(50);

/// The longest [`settle`] waits between two looks at the server's slots.
const LOOKS_APART: Duration = Duration::from_millis(400);

/// Waits until a llama.cpp server has let go of the request dropped when a
/// thought was cut at its budget: such a server goes on with a request
/// whose stream was closed until it next writes to it, and the slot that
/// has the prompt cached is not free for the continuation until then. It
/// asks the server's `/slots`, with `key` if there is one, for the slots
/// at work, and waits for the one at work to let go, for [`SETTLING`] in
/// all at most. It does not wait where no slot is at work, or where
/// several are, since it cannot tell which of them is this session's;
/// nor at a server with no `/slots`, which is not llama.cpp's.
fn settle(agent: &Agent, url: &str, key: Option<&str>) {
    let deadline = Instant::now() + SETTLING;
    let base = base_of(url);
    let root = base.strip_suffix("/v1").unwrap_or(&base);
    let slots = format!("{root}/slots");
    let busy = || -> Option<Vec<(u64, u64)>> {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return None;
        }
        let mut request = agent.get(&slots);
        if let Some(key) = key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let response = request
            .config()
            .timeout_global(Some(left))
            .build()
            .call()
            .ok()
            .filter(|response| response.status().is_success())?;
        let text = response.into_body().read_to_string().ok()?;
        let slots: Value = serde_json::from_str(&text).ok()?;
        Some(
            slots
                .as_array()?
                .iter()
                .filter(|slot| slot["is_processing"] == true)
                .filter_map(|slot| Some((slot["id"].as_u64()?, slot["id_task"].as_u64()?)))
                .collect(),
        )
    };
    let Some(&[dropped]) = busy().as_deref() else {
        return;
    };
    let mut wait = FIRST_LOOK;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        thread::sleep(wait.min(left));
        wait = (wait * 2).min(LOOKS_APART);
        match busy() {
            Some(now) if now.contains(&dropped) => {}
            _ => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        env,
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        ops::ControlFlow,
        thread,
    };

    use super::*;
    use crate::{
        harness,
        model::{Chat, Chunk, Generation, Session, Turn},
        providers::{Conversation, Provider},
        tools::ToolCall,
    };

    /// A server that answers every request with `slots`, until it has
    /// answered `times` of them or a second past [`SETTLING`], and says
    /// what each request's `Authorization` was.
    fn slots_server(slots: Value, times: usize) -> (String, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!(
            "http://{}/v1/chat/completions",
            listener.local_addr().unwrap()
        );
        let serving = thread::spawn(move || {
            let mut keys = Vec::new();
            listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + SETTLING + Duration::from_secs(1);
            while keys.len() < times && Instant::now() < until {
                let Ok((stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream);
                let mut key = String::new();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("authorization")
                    {
                        key = value.trim().to_string();
                    }
                    if line.trim().is_empty() {
                        break;
                    }
                }
                keys.push(key);
                let body = slots.to_string();
                let answer = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = reader.get_mut().write_all(answer.as_bytes());
            }
            keys
        });
        (url, serving)
    }

    #[test]
    fn waits_for_the_slot_at_work_at_most_its_time_in_all_and_with_the_key() {
        let busy = json!([{ "id": 0, "id_task": 7, "is_processing": true }]);
        let (url, serving) = slots_server(busy, 100);
        let agent = Agent::new_with_defaults();
        let start = Instant::now();
        settle(&agent, &url, Some("secret"));
        let waited = start.elapsed();
        assert!(
            waited >= SETTLING - Duration::from_millis(500),
            "{waited:?}"
        );
        assert!(waited < SETTLING + Duration::from_millis(500), "{waited:?}");
        let keys = serving.join().unwrap();
        assert!(keys.len() > 2 && keys.len() < 20, "{keys:?}");
        assert!(keys.iter().all(|key| key == "Bearer secret"), "{keys:?}");
    }

    #[test]
    fn does_not_wait_where_it_cannot_tell_which_slot_is_its_own() {
        let busy = json!([
            { "id": 0, "id_task": 7, "is_processing": true },
            { "id": 1, "id_task": 8, "is_processing": true },
        ]);
        let (url, serving) = slots_server(busy, 1);
        let start = Instant::now();
        settle(&Agent::new_with_defaults(), &url, None);
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(serving.join().unwrap(), vec![String::new()]);
    }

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
    fn a_reply_asked_again_without_reasoning_drops_the_effort_asked_before() {
        let sampling = Model::Qwen35b.sampling();
        let dialect = Endpoint::new(false);
        let mut body = json!({});
        dialect.prepare_request(
            &mut body,
            RequestMeta {
                sampling: &sampling,
                effort: Some(Effort::Medium),
                continuing: false,
            },
        );
        assert_eq!(body["reasoning_effort"], "medium");
        dialect.prepare_request(
            &mut body,
            RequestMeta {
                sampling: &sampling,
                effort: None,
                continuing: false,
            },
        );
        assert_eq!(body.get("reasoning_effort"), None);
        assert_eq!(
            body["chat_template_kwargs"],
            json!({ "enable_thinking": false })
        );
        // vLLM refuses a `reasoning_effort` the API does not name.
        dialect.prepare_request(
            &mut body,
            RequestMeta {
                sampling: &sampling,
                effort: Some(Effort::Xhigh),
                continuing: false,
            },
        );
        assert_eq!(body.get("reasoning_effort"), None);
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
    fn a_thought_goes_back_where_the_servers_read_it() {
        let mut body = json!({ "messages": [
            { "role": "user", "content": "Fix it." },
            { "role": "assistant", "content": "", "reasoning": "First, the test." },
        ] });
        let sampling = Model::Qwen35b.sampling();
        Endpoint::new(false).prepare_request(
            &mut body,
            RequestMeta {
                sampling: &sampling,
                effort: Some(Effort::Low),
                continuing: false,
            },
        );
        assert_eq!(body["messages"][1]["reasoning_content"], "First, the test.");
        assert_eq!(body["messages"][0].get("reasoning_content"), None);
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

    const TEST_SERVER: &str = "DWIM_TEST_ENDPOINT";

    /// The model at the server in `DWIM_TEST_ENDPOINT`, run as `DWIM_TEST_MODEL` or Qwen4-35B-A3B.
    fn real_endpoint() -> Option<(Client, Model)> {
        let Some(url) = env::var(TEST_SERVER).ok().filter(|url| !url.is_empty()) else {
            eprintln!("skipped: {TEST_SERVER} is not set");
            return None;
        };
        let address = Address { url, model: None };
        let model =
            env::var("DWIM_TEST_MODEL").map_or(Model::Qwen35b, |name| name.parse().unwrap());
        let served = served(&address);
        let client = open(
            &served,
            Params {
                model,
                effort: Effort::Low,
                context: None,
                temperature: None,
            },
        );
        Some((client, model))
    }

    fn chat(model: Model, message: &str) -> Chat {
        Chat {
            system: harness::system_prompt(
                &env::current_dir().unwrap(),
                model,
                None,
                crate::tools::Toolset::Separate,
            ),
            turns: vec![Turn::User(message.to_string())],
        }
    }

    #[test]
    #[ignore = "needs a server at DWIM_TEST_ENDPOINT"]
    fn real_endpoint_answers_and_counts_the_tokens() {
        let Some((mut provider, model)) = real_endpoint() else {
            return;
        };
        let chat = chat(model, "What is 17 * 23? Reply with the number alone.");
        let mut streamed = String::new();
        let completion = provider
            .reply(&chat, &Generation::default(), &mut |chunk| {
                if let Chunk::Text(text) = chunk {
                    streamed.push_str(text);
                }
                ControlFlow::Continue(())
            })
            .unwrap();

        assert!(completion.text.contains("391"), "{completion:?}");
        assert_eq!(completion.text.trim(), streamed.trim());
        assert!(completion.reply.calls.is_empty(), "{completion:?}");
        assert!(completion.state.tokens > 1000, "{completion:?}");
    }

    #[test]
    #[ignore = "needs a server at DWIM_TEST_ENDPOINT"]
    fn real_endpoint_calls_a_tool_and_uses_its_result() {
        let Some((provider, model)) = real_endpoint() else {
            return;
        };
        let system = harness::system_prompt(
            &env::current_dir().unwrap(),
            model,
            None,
            crate::tools::Toolset::Separate,
        );
        let mut session = Conversation::new(provider);
        session.start(&system, |_, _| {}).unwrap();
        let reply = session
            .send(
                "Use the bash tool to run `wc -l Cargo.toml`, then report the line count from its output.",
                |_| ControlFlow::Continue(()),
            )
            .unwrap();

        assert_eq!(reply.calls.len(), 1, "{reply:?}");
        let call = ToolCall::parse(&reply.calls[0]).unwrap();
        assert_eq!(call.name, "bash");
        assert!(
            call.arguments["command"]
                .as_str()
                .is_some_and(|command| command.contains("wc -l Cargo.toml")),
            "{call:?}"
        );

        let mut text = String::new();
        let reply = session
            .respond(&["137 Cargo.toml".to_string()], |chunk| {
                if let Chunk::Text(piece) = chunk {
                    text.push_str(piece);
                }
                ControlFlow::Continue(())
            })
            .unwrap();
        assert!(reply.calls.is_empty(), "{reply:?}");
        assert!(text.contains("137"), "{text:?}");
    }

    #[test]
    #[ignore = "needs a server at DWIM_TEST_ENDPOINT"]
    fn real_endpoint_reads_the_thought_behind_a_reply_since_the_last_message() {
        let read = |thought: &str| {
            let (mut provider, model) = real_endpoint()?;
            let mut chat = chat(model, "How many lines has Cargo.toml?");
            chat.turns.push(Turn::Reply {
                text: String::new(),
                calls: vec![
                    json!({ "name": "bash", "arguments": { "command": "wc -l Cargo.toml" } })
                        .to_string(),
                ],
                thought: thought.to_string(),
            });
            chat.turns
                .push(Turn::Results(vec!["42 Cargo.toml".to_string()]));
            let completion = provider
                .reply(&chat, &Generation::default(), &mut |_| {
                    ControlFlow::Continue(())
                })
                .unwrap();
            let stats = completion.state.stats;
            Some(stats.prompt.tokens + stats.cached.tokens)
        };
        let thought =
            "The manifest says what the package is, so I count its lines first. ".repeat(20);
        let (Some(with), Some(without)) = (read(&thought), read("")) else {
            return;
        };

        // The thought is about 270 tokens.
        assert!(
            with >= without + 200,
            "{with} tokens with the thought, {without} without"
        );
    }

    #[test]
    #[ignore = "needs a server at DWIM_TEST_ENDPOINT"]
    fn real_endpoint_ends_a_thought_at_its_limit_and_answers_without_one() {
        let Some((mut provider, model)) = real_endpoint() else {
            return;
        };
        let chat = chat(
            model,
            "Think it through step by step: which is larger, 2^100 or 3^60? Then reply \
             with the larger one alone.",
        );
        let generation = Generation {
            reserve: 0,
            thought_limit: Some(32),
            closing: Some("I have to answer now.".to_string()),
        };
        let completion = provider
            .reply(&chat, &generation, &mut |_| ControlFlow::Continue(()))
            .unwrap();

        assert!(completion.reply.thought_ended, "{completion:?}");
        assert!(completion.thought.contains("I have to answer now."));
        // What comes of the thought may be a call as well as an answer.
        let acted = !completion.text.trim().is_empty() || !completion.reply.calls.is_empty();
        assert!(acted, "{completion:?}");
    }
}
