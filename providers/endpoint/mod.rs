//! The user's own chat completions server, such as llama.cpp's or vLLM's.

mod probe;

use std::{
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use ureq::Agent;

use crate::{
    model::Effort,
    providers::{
        Kind, Params, keys,
        openai::{Client, Config, Dialect, RequestMeta},
    },
};

pub use probe::{Address, Served, discover, recognize, served};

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

pub fn nowhere() -> String {
    "there is no server to ask: /login takes its address, as http://localhost:8080".to_string()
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
    let base = probe::base_of(url);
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
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        ops::ControlFlow,
        thread,
    };

    use super::*;
    use crate::{
        harness,
        model::{Chat, Chunk, Generation, Model, Session, Turn},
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
                &[],
                None,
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
            &[],
            None,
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
