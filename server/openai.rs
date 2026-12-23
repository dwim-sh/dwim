//! The OpenAI chat completions API as the server speaks it: a request's
//! messages read as the conversation they are, and a reply written as the
//! chunks of a stream, or as one message.
//!
//! The model reads a conversation as its chat format writes it, and the
//! format takes a system prompt as dwim's harness writes one: with the
//! tools declared in it, after the line for the effort. A request that
//! declares its tools, or names an effort, has them written into its
//! system prompt that way; one that does neither is read as it is, which
//! is how a session of dwim's own sends its prompt.
//!
//! What is not read: images and sound, `tool_choice`, `stop`, `n`, a
//! response format, and how to sample but for the temperature.

use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::{
    model::{Chat, Effort, Format, Model, Turn},
    server::protocol::Asked,
    tools::{self, ToolCall},
};

/// A request for a reply, as the server takes it.
#[derive(Debug)]
pub struct Request {
    /// The conversation: its replies without their thoughts, and their
    /// calls as the model's format writes them.
    pub chat: Chat,
    /// Whether the reply is streamed, and whether the stream ends with
    /// what the reply used.
    pub stream: bool,
    pub usage: bool,
    /// Most tokens the reply may run to, if they are limited: none reads
    /// the conversation without a reply to it.
    pub limit: Option<usize>,
    pub temperature: Option<f32>,
    /// The tools the request declares.
    pub tools: Vec<Value>,
    /// What a session of dwim's own asks beside.
    pub dwim: Option<Asked>,
}

impl Request {
    /// Reads a request from its `body`, for a model of `format`, which is
    /// `model` if it is one of dwim's.
    pub fn read(body: &Value, format: &dyn Format, model: Option<Model>) -> Result<Self, String> {
        let messages = body["messages"]
            .as_array()
            .ok_or("a request has its conversation as messages")?;
        let mut system: Vec<String> = Vec::new();
        let mut turns: Vec<Turn> = Vec::new();
        // The calls of the last reply by their ids, and the results that
        // have come for them so far, each with the id it answers.
        let mut ids: Vec<String> = Vec::new();
        let mut results: Vec<(Option<String>, String)> = Vec::new();
        for message in messages {
            let role = message["role"].as_str().unwrap_or("");
            if !matches!(role, "tool" | "function") && !results.is_empty() {
                turns.push(Turn::Results(ordered(std::mem::take(&mut results), &ids)));
            }
            match role {
                "system" | "developer" => system.push(text(&message["content"])?),
                "user" => turns.push(Turn::User(text(&message["content"])?)),
                "assistant" => {
                    let calls = message["tool_calls"].as_array();
                    ids = calls
                        .into_iter()
                        .flatten()
                        .map(|call| call["id"].as_str().unwrap_or("").to_string())
                        .collect();
                    turns.push(Turn::Reply {
                        text: text(&message["content"])?,
                        calls: calls
                            .into_iter()
                            .flatten()
                            .map(|call| written(call, format))
                            .collect(),
                        thought: String::new(),
                    });
                }
                "tool" | "function" => results.push((
                    message["tool_call_id"].as_str().map(str::to_string),
                    text(&message["content"])?,
                )),
                other => return Err(format!("a message is from '{other}', which is no one")),
            }
        }
        if !results.is_empty() {
            turns.push(Turn::Results(ordered(results, &ids)));
        }
        let tools = body["tools"].as_array().cloned().unwrap_or_default();
        let effort = [
            &body["reasoning_effort"],
            &body["chat_template_kwargs"]["reasoning_effort"],
        ]
        .into_iter()
        .find_map(|effort| effort.as_str()?.parse::<Effort>().ok());
        let dwim = match &body["dwim"] {
            Value::Null => None,
            asked => Some(
                serde_json::from_value(asked.clone())
                    .map_err(|e| format!("the request's dwim field is not as expected: {e}"))?,
            ),
        };
        let limit = [&body["max_completion_tokens"], &body["max_tokens"]]
            .into_iter()
            .find_map(Value::as_u64);
        Ok(Self {
            chat: Chat {
                system: prompt(&system.join("\n\n"), &tools, model.zip(effort)),
                turns,
            },
            stream: body["stream"].as_bool().unwrap_or(false),
            usage: body["stream_options"]["include_usage"]
                .as_bool()
                .unwrap_or(false),
            limit: limit.map(|limit| limit as usize),
            temperature: body["temperature"].as_f64().map(|t| t as f32),
            tools,
            dwim,
        })
    }
}

/// The system prompt a request comes to: the line for the effort it asks
/// of the model, if the model's template has one, the tools it declares,
/// and what its system messages say, as the harness lays a prompt out.
fn prompt(system: &str, tools: &[Value], effort: Option<(Model, Effort)>) -> String {
    let mut parts = Vec::new();
    if let Some(line) = effort.and_then(|(model, effort)| model.effort_line(effort)) {
        parts.push(line.to_string());
    }
    if !tools.is_empty() {
        let signatures: Vec<String> = tools.iter().map(signature).collect();
        parts.push(tools::declaration(&signatures.join("\n")));
    }
    if !system.is_empty() || parts.is_empty() {
        parts.push(system.to_string());
    }
    parts.join("\n\n")
}

/// What a message says: its text, or the text of its parts. A part that
/// is not text is refused, since the model would not see it.
fn text(content: &Value) -> Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(
                |part| match (part["type"].as_str(), part["text"].as_str()) {
                    (Some("text") | None, Some(text)) => Ok(text),
                    (kind, _) => Err(format!(
                        "a message has a part of type '{}': only text is read",
                        kind.unwrap_or("")
                    )),
                },
            )
            .collect::<Result<Vec<_>, _>>()
            .map(|parts| parts.concat()),
        _ => Err("a message's content is text, or parts of text".to_string()),
    }
}

/// The results of a reply's calls in the order of the calls, whose `ids`
/// these are, where each result says which call it answers; as they came
/// otherwise.
fn ordered(mut results: Vec<(Option<String>, String)>, ids: &[String]) -> Vec<String> {
    let place = |id: &Option<String>| ids.iter().position(|call| Some(call) == id.as_ref());
    if results.iter().all(|(id, _)| place(id).is_some()) {
        results.sort_by_key(|(id, _)| place(id));
    }
    results.into_iter().map(|(_, output)| output).collect()
}

/// A call a message carries, as the model's `format` writes one.
fn written(call: &Value, format: &dyn Format) -> String {
    let function = &call["function"];
    let arguments = match &function["arguments"] {
        // The API carries the arguments as JSON in text.
        Value::String(text) => serde_json::from_str(text).unwrap_or(Value::String(text.clone())),
        other => other.clone(),
    };
    format.call(function["name"].as_str().unwrap_or(""), &arguments)
}

/// A call the model made, as the API carries one and as `format` writes
/// it: the tool's name and its arguments, which are of the types `tools`
/// declares them with where the model wrote them as text. Nothing, if what
/// the model wrote cannot be read as a call.
pub fn call(written: &str, tools: &[Value], format: &dyn Format) -> Option<(Value, String)> {
    let call = ToolCall::parse(written).ok()?;
    if call.name.trim().is_empty() {
        return None;
    }
    let mut arguments = call.arguments;
    typed(&mut arguments, &call.name, tools);
    let carried = json!({ "name": call.name, "arguments": arguments.to_string() });
    Some((carried, format.call(&call.name, &arguments)))
}

/// A call that could not be read, as `format` writes the call of no tool
/// that stands for it, with what was written as its argument: what a
/// client that sends such a call back sends.
pub fn unread(written: &str, format: &dyn Format) -> String {
    format.call("invalid", &json!({ "written": written }))
}

/// Has `arguments` to the tool `name` be of the types `tools` declares
/// them with: a model that writes every value as text, as Qwen4 does,
/// writes a number as its digits.
fn typed(arguments: &mut Value, name: &str, tools: &[Value]) {
    let declared = tools.iter().find_map(|tool| {
        let function = tool.get("function").unwrap_or(tool);
        (function["name"] == name).then(|| &function["parameters"]["properties"])
    });
    let (Some(declared), Some(arguments)) = (declared, arguments.as_object_mut()) else {
        return;
    };
    for (key, value) in arguments {
        let Value::String(text) = value else {
            continue;
        };
        let Ok(read) = serde_json::from_str::<Value>(text) else {
            continue;
        };
        let fits = match declared[key.as_str()]["type"].as_str() {
            Some("integer") => read.is_i64() || read.is_u64(),
            Some("number") => read.is_number(),
            Some("boolean") => read.is_boolean(),
            Some("array") => read.is_array(),
            Some("object") => read.is_object(),
            _ => false,
        };
        if fits {
            *value = read;
        }
    }
}

/// What names a reply in its chunks: an id, the model, and when it was
/// made.
pub struct Named {
    id: String,
    model: String,
    created: u64,
}

impl Named {
    /// The names of reply number `n` of `model`'s.
    pub fn new(n: usize, model: &str) -> Self {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_secs());
        Self {
            id: format!("chatcmpl-{created}-{n}"),
            model: model.to_string(),
            created,
        }
    }

    /// A chunk of the reply's stream: what it adds, and why the reply
    /// ended, in the chunk that ends it.
    pub fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
        })
    }

    /// The chunk that says what the reply used, which is of no choice.
    pub fn used(&self, usage: &Usage) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [],
            "usage": usage.json(),
        })
    }

    /// The reply whole, as a request that asks for no stream is answered.
    pub fn whole(&self, message: Value, finish: &str, usage: &Usage) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [{ "index": 0, "message": message, "finish_reason": finish }],
            "usage": usage.json(),
        })
    }

    /// The reply's calls as a message or a chunk carries them, each with
    /// an id for its result to answer to.
    pub fn calls(&self, calls: &[Value]) -> Value {
        calls
            .iter()
            .enumerate()
            .map(|(i, call)| {
                json!({
                    "index": i,
                    "id": format!("call_{}_{i}", self.id),
                    "type": "function",
                    "function": call,
                })
            })
            .collect()
    }
}

/// What a reply used: the tokens of the conversation it was made to, how
/// many of them the model had read before, the tokens it generated, and
/// how many of those were thought.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    pub prompt: usize,
    pub cached: usize,
    pub completion: usize,
    pub reasoning: usize,
}

impl Usage {
    fn json(&self) -> Value {
        json!({
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "total_tokens": self.prompt + self.completion,
            "prompt_tokens_details": { "cached_tokens": self.cached },
            "completion_tokens_details": { "reasoning_tokens": self.reasoning },
        })
    }
}

/// The models the server has, as `GET /v1/models` lists them: the one,
/// with the tokens a conversation with it has room for once it is loaded.
pub fn models(model: &str, capacity: Option<usize>) -> Value {
    let mut entry = json!({ "id": model, "object": "model", "owned_by": "dwim" });
    if let Some(capacity) = capacity {
        entry["max_model_len"] = json!(capacity);
    }
    json!({ "object": "list", "data": [entry] })
}

/// The keys a tool's signature has, in the order a chat template's
/// `tojson` writes them, which is the order they are declared in.
const ORDER: [&str; 7] = [
    "type",
    "function",
    "name",
    "description",
    "parameters",
    "properties",
    "required",
];

/// A tool's signature as the system prompt lists one: JSON as Python
/// writes it, with a space after each colon and comma, and its keys in
/// the order a signature has them, since a request's are not kept.
fn signature(tool: &Value) -> String {
    match tool {
        Value::Object(fields) => {
            let fields: Vec<String> = in_order(fields)
                .map(|(key, value)| format!("{}: {}", Value::String(key.clone()), signature(value)))
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(signature).collect();
            format!("[{}]", items.join(", "))
        }
        other => other.to_string(),
    }
}

/// The fields of an object, the ones [`ORDER`] names first and in its
/// order.
fn in_order(fields: &Map<String, Value>) -> impl Iterator<Item = (&String, &Value)> {
    let place = |key: &String| ORDER.iter().position(|known| known == key);
    let known = ORDER.iter().filter_map(|key| fields.get_key_value(*key));
    known.chain(fields.iter().filter(move |(key, _)| place(key).is_none()))
}

#[cfg(test)]
mod tests {
    use crate::model::{Tokenizer, qwen::ChatMl};

    use super::*;

    fn format() -> ChatMl {
        ChatMl::new(Tokenizer::tiny()).unwrap()
    }

    #[test]
    fn a_conversation_is_read_from_its_messages() {
        let body = json!({
            "messages": [
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": [{ "type": "text", "text": "What is here?" }] },
                { "role": "assistant", "content": null, "reasoning_content": "Look.", "tool_calls": [
                    { "id": "a", "type": "function", "function": { "name": "bash", "arguments": "{\"command\":\"ls\"}" } },
                    { "id": "b", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"x\"}" } },
                ] },
                { "role": "tool", "tool_call_id": "b", "content": "second" },
                { "role": "tool", "tool_call_id": "a", "content": "first" },
                { "role": "user", "content": "And now?" },
            ],
            "max_tokens": 64,
            "stream": true,
        });
        let request = Request::read(&body, &format(), None).unwrap();
        assert_eq!(request.chat.system, "Be brief.");
        assert_eq!(
            request.chat.turns,
            [
                Turn::User("What is here?".to_string()),
                Turn::Reply {
                    text: String::new(),
                    calls: vec![
                        "\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
                            .to_string(),
                        "\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n"
                            .to_string(),
                    ],
                    thought: String::new(),
                },
                // In the order of the calls, not the order they came in.
                Turn::Results(vec!["first".to_string(), "second".to_string()]),
                Turn::User("And now?".to_string()),
            ]
        );
        assert_eq!(
            (request.limit, request.stream, request.usage),
            (Some(64), true, false)
        );
    }

    #[test]
    fn a_picture_is_refused_and_not_dropped() {
        let body = json!({ "messages": [{ "role": "user", "content": [
            { "type": "image_url", "image_url": { "url": "data:" } },
        ] }] });
        let refused = Request::read(&body, &format(), None).unwrap_err();
        assert!(refused.contains("image_url"), "{refused}");
    }

    #[test]
    fn declared_tools_are_written_into_the_prompt_where_the_format_finds_them() {
        // The harness's own prompt, taken apart as a host is sent it, is
        // put together again as a prompt that comes apart the same way:
        // the effort's line first, then the tools, then the rest.
        let line = Model::Qwen35b.effort_line(Effort::Low).unwrap();
        let harness = format!(
            "{line}\n\n{}\n\nBe brief.",
            tools::declaration(&tools::signatures(tools::Toolset::Separate)),
        );
        let (rest, declared) = tools::declared(&harness);
        let body = json!({
            "messages": [{ "role": "system", "content": "Be brief." }],
            "tools": declared,
            "reasoning_effort": "low",
        });
        let request = Request::read(&body, &format(), Some(Model::Qwen35b)).unwrap();
        assert!(
            request
                .chat
                .system
                .starts_with(&format!("{line}\n\n# Tools\n"))
        );
        assert_eq!(tools::declared(&request.chat.system), (rest, declared));
        // A signature is a line, with its keys as a signature has them.
        assert!(request.chat.system.contains(
            "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"bash\", \"description\": "
        ));
    }

    #[test]
    fn a_call_goes_out_with_its_arguments_as_declared() {
        let tools = [json!({ "type": "function", "function": {
            "name": "read",
            "parameters": { "type": "object", "properties": {
                "path": { "type": "string" },
                "limit": { "type": "integer" },
                "all": { "type": "boolean" },
            } },
        } })];
        let wrote = "\n<function=read>\n<parameter=path>\n10\n</parameter>\n<parameter=limit>\n10\n</parameter>\n<parameter=all>\ntrue\n</parameter>\n</function>\n";
        let (carried, _) = call(wrote, &tools, &format()).unwrap();
        assert_eq!(carried["name"], "read");
        let arguments: Value =
            serde_json::from_str(carried["arguments"].as_str().unwrap()).unwrap();
        // A path that is all digits stays the text it is declared as.
        assert_eq!(arguments, json!({ "path": "10", "limit": 10, "all": true }));
        assert!(call("not a call", &tools, &format()).is_none());
    }

    #[test]
    fn a_call_sent_back_is_the_call_that_went_out() {
        // What the server keeps of a reply it made, and what a client
        // sends back of it, are the same turn, so that the conversation
        // goes on from what the model has read.
        let format = format();
        let wrote = "\n<function=bash>\n<parameter=command>\nls -l\n</parameter>\n</function>\n";
        let (carried, kept) = call(wrote, &[], &format).unwrap();
        let back = json!({ "id": "x", "type": "function", "function": carried });
        assert_eq!(written(&back, &format), kept);
        let back = json!({ "function": {
            "name": "invalid", "arguments": "{\"written\":\"gibberish\"}",
        } });
        assert_eq!(written(&back, &format), unread("gibberish", &format));
    }
}
