//! The slash commands: what the user can ask of the shell itself.

use crate::{
    skills::Skill,
    ui::{session::budget, worker::ServerAction},
};

/// A slash command, as the user types it after the slash.
pub enum Command {
    Model,
    Provider,
    Login,
    Stats,
    Transcript,
    Details,
    Verbose,
    Compact,
    /// Ask what the thinking budget is, or set it.
    ThinkingBudget,
    SetThinkingBudget(Option<usize>),
    /// Ask whether auto mode is on, or set it.
    Auto,
    SetAuto(bool),
    Server(ServerAction),
    /// Ask whether the dwim server is stopped when the shell exits, or
    /// say whether it is to be.
    ServerOnExit,
    SetServerOnExit(bool),
    /// List the project's skills.
    Skills,
    /// Invoke a skill by name, with the arguments that follow it.
    Skill(String, String),
    Help,
}

impl Command {
    /// The command `text` names, with `skills` to name a skill, or what is
    /// wrong with it.
    pub fn parse(text: &str, skills: &[Skill]) -> Result<Self, String> {
        let (name, argument) = text
            .trim()
            .split_once(char::is_whitespace)
            .map_or((text.trim(), None), |(name, rest)| {
                (name, Some(rest.trim()))
            });
        match (name, argument) {
            ("model", None) => Ok(Command::Model),
            ("provider", None) => Ok(Command::Provider),
            ("login", None) => Ok(Command::Login),
            ("stats", None) => Ok(Command::Stats),
            ("transcript", None) => Ok(Command::Transcript),
            ("steps" | "details", None) => Ok(Command::Details),
            ("verbose", None) => Ok(Command::Verbose),
            ("compact", None) => Ok(Command::Compact),
            ("help", None) => Ok(Command::Help),
            ("thinking-budget", None) => Ok(Command::ThinkingBudget),
            ("thinking-budget", Some(tokens)) => tokens
                .parse()
                .map(|tokens| Command::SetThinkingBudget(budget(tokens)))
                .map_err(|_| {
                    "/thinking-budget takes a number of tokens, or 0 for no cap".to_string()
                }),
            ("auto", None) => Ok(Command::Auto),
            ("auto", Some("on")) => Ok(Command::SetAuto(true)),
            ("auto", Some("off")) => Ok(Command::SetAuto(false)),
            ("auto", Some(_)) => Err("/auto takes on or off".to_string()),
            ("server", None) => Ok(Command::Server(ServerAction::Show)),
            ("server", Some("stop")) => Ok(Command::Server(ServerAction::Stop)),
            ("server", Some("start")) => Ok(Command::Server(ServerAction::Start)),
            ("server", Some("restart")) => Ok(Command::Server(ServerAction::Restart)),
            ("server", Some("on-exit")) => Ok(Command::ServerOnExit),
            ("server", Some("on-exit stop")) => Ok(Command::SetServerOnExit(true)),
            ("server", Some("on-exit keep")) => Ok(Command::SetServerOnExit(false)),
            ("server", Some(_)) => {
                Err("/server takes stop, start, restart, or on-exit stop or keep".to_string())
            }
            ("skills", None) => Ok(Command::Skills),
            ("skills", Some(_)) => Err("/skills takes nothing".to_string()),
            (name, arguments)
                if !is_command(name) && skills.iter().any(|skill| skill.name == name) =>
            {
                Ok(Command::Skill(
                    name.to_string(),
                    arguments.unwrap_or_default().to_string(),
                ))
            }
            _ => Err(format!("Unknown command /{text} · /help lists them")),
        }
    }
}

/// The slash commands, each with the line `/help` says of it.
pub const COMMANDS: [(&str, &str); 15] = [
    ("/model", "pick the model, and where it runs"),
    ("/provider", "enable or disable the providers of the model"),
    ("/login", "sign in to a provider, or sign out of it"),
    ("/stats", "where this session's time has gone"),
    ("/transcript", "where this session's transcript is"),
    ("/details", "expand the work, its steps and commands"),
    ("/verbose", "show or hide thinking and expand new calls"),
    ("/compact", "compact the conversation now"),
    (
        "/thinking-budget N",
        "cap the model's thinking at N tokens, 0 for no cap",
    ),
    (
        "/auto on|off",
        "go on by itself until it says it is done, or ask",
    ),
    (
        "/server stop|start|restart",
        "the dwim server the model runs in; stop, start or restart it",
    ),
    (
        "/server on-exit stop|keep",
        "stop the dwim server when the shell exits, or keep it",
    ),
    ("/skills", "the project's skills, and any files skipped"),
    (
        "/<skill> [arguments]",
        "send a skill's instructions, with the arguments after them",
    ),
    ("/help", "this list"),
];

/// Whether `name` is a built-in command, which a skill of its name yields
/// to, given arguments or not.
fn is_command(name: &str) -> bool {
    name == "steps"
        || COMMANDS
            .iter()
            .filter(|(usage, _)| !usage.starts_with("/<"))
            .any(|(usage, _)| usage[1..].split(' ').next() == Some(name))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn parses_the_commands() {
        let skill = |name: &str| Skill {
            name: name.into(),
            description: "Desc.".into(),
            dir: PathBuf::from(format!(".agents/skills/{name}")),
        };
        let demo = skill("demo");
        assert!(matches!(
            Command::parse("compact", &[]),
            Ok(Command::Compact)
        ));
        assert!(matches!(Command::parse("help ", &[]), Ok(Command::Help)));
        assert!(matches!(
            Command::parse("thinking-budget", &[]),
            Ok(Command::ThinkingBudget)
        ));
        assert!(matches!(
            Command::parse("thinking-budget 100", &[]),
            Ok(Command::SetThinkingBudget(Some(100)))
        ));
        assert!(matches!(
            Command::parse("thinking-budget 0", &[]),
            Ok(Command::SetThinkingBudget(None))
        ));
        assert!(Command::parse("thinking-budget lots", &[]).is_err());
        assert!(matches!(
            Command::parse("auto on", &[]),
            Ok(Command::SetAuto(true))
        ));
        assert!(matches!(Command::parse("auto", &[]), Ok(Command::Auto)));
        assert!(Command::parse("auto maybe", &[]).is_err());
        assert!(matches!(
            Command::parse("server on-exit stop", &[]),
            Ok(Command::SetServerOnExit(true))
        ));
        assert!(matches!(
            Command::parse("server on-exit", &[]),
            Ok(Command::ServerOnExit)
        ));
        assert!(Command::parse("server on-exit maybe", &[]).is_err());
        assert!(Command::parse("model now", &[]).is_err());
        assert!(
            Command::parse("nothing", &[])
                .is_err_and(|e| e.starts_with("Unknown command /nothing"))
        );
        assert!(matches!(Command::parse("skills", &[]), Ok(Command::Skills)));
        assert!(Command::parse("skills x", &[]).is_err());
        assert!(matches!(
            Command::parse("demo fix it", std::slice::from_ref(&demo)),
            Ok(Command::Skill(name, args)) if name == "demo" && args == "fix it"
        ));
        assert!(Command::parse("demo", &[]).is_err());
        // Built-in commands (including /steps) keep precedence with or without arguments.
        assert!(matches!(
            Command::parse("help", &[skill("help")]),
            Ok(Command::Help)
        ));
        assert!(
            Command::parse("help me", &[skill("help")])
                .is_err_and(|e| e.starts_with("Unknown command"))
        );
        assert!(
            Command::parse("steps more", &[skill("steps")])
                .is_err_and(|e| e.starts_with("Unknown command"))
        );
    }
}
