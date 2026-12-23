//! Translating a [`Chat`] into chat completions API messages and tool
//! declarations, and estimating token counts between server reports.

use serde_json::{Value, json};

use crate::{
    model::{Chat, Turn},
    tools::{ToolCall, declared},
};

/// Tokens a turn's framing takes, about: the tags around it, and its role.
pub const FRAMING: usize = 8;

/// Encodes `chat` as the messages and tool declarations of a chat completions
/// request: the system prompt without its inline tool declaration, and a
/// message for each turn. A reply's calls go as `tool_calls`, each with an ID
/// for its result to answer to, and a turn of results as `tool` messages. A
/// reply made since the user's last message carries its thought as `reasoning`.
pub fn encode(chat: &Chat) -> (Vec<Value>, Vec<Value>) {
    let (system, tools) = declared(&chat.system);
    (messages(&system, &chat.turns), tools)
}

/// The messages of the conversation that opens with `system`, as it is,
/// and goes on with `turns`, as [`encode`] writes them.
pub fn messages(system: &str, turns: &[Turn]) -> Vec<Value> {
    let asked = turns.iter().rposition(|turn| matches!(turn, Turn::User(_)));
    let mut messages = vec![json!({ "role": "system", "content": system })];
    // The IDs of the calls of the last reply, for their results.
    let mut ids: Vec<String> = Vec::new();
    for (n, turn) in turns.iter().enumerate() {
        match turn {
            Turn::User(message) => {
                messages.push(json!({ "role": "user", "content": message }));
            }
            Turn::Reply {
                text,
                calls,
                thought,
            } => {
                ids = (0..calls.len()).map(|i| format!("call_{n}_{i}")).collect();
                let mut message = json!({ "role": "assistant", "content": text });
                if !thought.is_empty() && asked.is_none_or(|asked| n > asked) {
                    message["reasoning"] = Value::String(thought.clone());
                }
                if !calls.is_empty() {
                    let calls: Vec<Value> = calls.iter().zip(&ids).map(tool_call).collect();
                    message["tool_calls"] = Value::Array(calls);
                }
                messages.push(message);
            }
            Turn::Results(outputs) => {
                for (i, output) in outputs.iter().enumerate() {
                    messages.push(match ids.get(i) {
                        Some(id) => {
                            json!({ "role": "tool", "tool_call_id": id, "content": output })
                        }
                        // A result of no call the reply made goes as the
                        // model's chat template would have written it.
                        None => json!({
                            "role": "user",
                            "content": format!("<tool_response>\n{output}\n</tool_response>"),
                        }),
                    });
                }
                ids.clear();
            }
        }
    }
    messages
}

/// About how many tokens `turn` takes: its text at three bytes a token,
/// which code and prose both come in under, so that room is run out of
/// early rather than late.
pub fn estimate(turn: &Turn) -> usize {
    FRAMING
        + match turn {
            Turn::User(message) => tokens_of(message),
            Turn::Reply {
                text,
                calls,
                thought,
            } => {
                tokens_of(thought)
                    + tokens_of(text)
                    + calls.iter().map(|call| tokens_of(call) + 2).sum::<usize>()
            }
            Turn::Results(outputs) => outputs.iter().map(|output| tokens_of(output) + 4).sum(),
        }
}

/// Rough token estimate for `text`.
pub fn tokens_of(text: &str) -> usize {
    text.len().div_ceil(3)
}

/// Reminder appended when a thought reaches its budget on a provider that
/// does not support partial assistant continuation.
pub fn ended_thought(thought: &str) -> String {
    format!(
        "<system-reminder>Your thinking for this reply reached its limit and was ended. This is what you thought:\n\n{thought}\n\nDo not think it over again. Act on it now: call a tool, or reply.</system-reminder>"
    )
}

/// A call the model made, as a message carries one, answered to as `id`.
/// One that cannot be read as a call, or names no tool, goes as a call of
/// no tool, with what was written as its argument, so that its result
/// still has a call to answer to: providers refuse a call with an empty name.
fn tool_call((written, id): (&String, &String)) -> Value {
    let (name, arguments) = match ToolCall::parse(written) {
        Ok(call) if !call.name.trim().is_empty() => (call.name, call.arguments),
        _ => ("invalid".to_string(), json!({ "written": written })),
    };
    json!({
        "id": id,
        "type": "function",
        "function": { "name": name, "arguments": arguments.to_string() },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A system prompt that declares a tool as the harness does.
    const SYSTEM: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"bash\", \"description\": \"Run.\", \"parameters\": {\"type\": \"object\", \"properties\": {}, \"required\": []}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format:\n\n<tool_call>\n</tool_call>\n\n<IMPORTANT>\nReminder\n</IMPORTANT>\n\nBe brief.";

    #[test]
    fn a_reply_goes_with_its_thought_until_the_user_says_more() {
        let reply = |thought: &str| Turn::Reply {
            text: String::new(),
            calls: vec![r#"{"name": "bash", "arguments": {"command": "ls"}}"#.to_string()],
            thought: thought.to_string(),
        };
        let mut chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![
                Turn::User("What is here?".to_string()),
                reply("I will list the files, then read the first."),
                Turn::Results(vec!["a.rs".to_string()]),
            ],
        };
        let (messages, _) = encode(&chat);
        assert_eq!(
            messages[2]["reasoning"],
            "I will list the files, then read the first."
        );

        chat.turns.extend([
            Turn::User("And there?".to_string()),
            reply("The same again, elsewhere."),
            Turn::Results(vec!["b.rs".to_string()]),
        ]);
        let (messages, _) = encode(&chat);
        assert_eq!(messages[2]["role"], "assistant");
        assert!(messages[2].get("reasoning").is_none());
        assert_eq!(messages[5]["reasoning"], "The same again, elsewhere.");
    }

    #[test]
    fn the_tools_are_declared_to_the_provider_and_not_twice() {
        let chat = Chat {
            system: SYSTEM.to_string(),
            turns: Vec::new(),
        };
        let (messages, tools) = encode(&chat);
        assert_eq!(messages[0]["content"], "Be brief.");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], "bash");
    }

    #[test]
    fn a_reply_goes_with_its_calls_and_each_result_answers_its_call() {
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![
                Turn::User("What is here?".to_string()),
                Turn::Reply {
                    text: "Looking.".to_string(),
                    calls: vec![
                        "\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
                            .to_string(),
                        r#"{"name": "read", "arguments": {"path": "a.rs"}}"#.to_string(),
                    ],
                    thought: String::new(),
                },
                Turn::Results(vec!["a.rs".to_string(), "fn main() {}".to_string()]),
            ],
        };
        let (messages, tools) = encode(&chat);
        assert!(tools.is_empty());
        assert_eq!(messages[0]["content"], "Be brief.");
        assert_eq!(messages[2]["content"], "Looking.");
        let calls = messages[2]["tool_calls"].as_array().unwrap();
        let said: Vec<(&str, Value)> = calls
            .iter()
            .map(|call| {
                let function = &call["function"];
                let arguments = function["arguments"].as_str().unwrap();
                (
                    function["name"].as_str().unwrap(),
                    serde_json::from_str(arguments).unwrap(),
                )
            })
            .collect();
        assert_eq!(
            said,
            [
                ("bash", json!({ "command": "ls" })),
                ("read", json!({ "path": "a.rs" })),
            ]
        );
        for (result, call) in messages[3..].iter().zip(calls) {
            assert_eq!(result["role"], "tool");
            assert_eq!(result["tool_call_id"], call["id"]);
        }
        assert_eq!(messages[4]["content"], "fn main() {}");
    }

    #[test]
    fn a_call_that_names_no_tool_goes_with_a_name() {
        let written = r#"{"name": "", "arguments": {"command": "ls"}}"#.to_string();
        let chat = Chat {
            system: "Be brief.".to_string(),
            turns: vec![
                Turn::User("What is here?".to_string()),
                Turn::Reply {
                    text: String::new(),
                    calls: vec![written.clone()],
                    thought: String::new(),
                },
                Turn::Results(vec!["error: unknown tool".to_string()]),
            ],
        };
        let (messages, _) = encode(&chat);
        let function = &messages[2]["tool_calls"][0]["function"];
        assert_eq!(function["name"], "invalid");
        let arguments: Value =
            serde_json::from_str(function["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments, json!({ "written": written }));
    }
}
