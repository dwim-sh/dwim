//! What the shell says, as lines and words: each of these takes values and
//! returns text, and draws nothing itself.

use std::{fmt::Write, path::Path, time::Duration};

use dwim::{
    model::{Device, Model, OnDisk, Size},
    providers::{Kind, hosted::Host},
    sys,
};
use ratatui::style::Stylize;

use crate::{
    cmd::shell::slash::COMMANDS,
    tui::{self, Line, span},
    units,
};

/// What the `/help` command says: the commands, and the keys.
pub fn help(columns: usize) -> Vec<Line> {
    let width = COMMANDS
        .iter()
        .map(|(name, _)| name.len())
        .max()
        .unwrap_or(0)
        + 2;
    let mut lines: Vec<String> = COMMANDS
        .iter()
        .map(|(name, what)| format!("{name:<width$}{what}"))
        .collect();
    lines.push("enter while it works changes its course · esc interrupts".to_string());
    lines.push("ctrl+o opens work details · ctrl+t opens the current command".to_string());
    lines.push("click a row to expand · ↑↓ selects · enter opens or closes".to_string());
    lines.push("esc closes details before stopping · /verbose shows thinking".to_string());
    lines.push("pgup/pgdn scroll the focused area · ctrl+d quits".to_string());
    lines.push(
        "mouse wheel scrolls under the pointer · ctrl+home/end goes to the start/end".to_string(),
    );
    lines.push("drag selects and copies text · shift+drag uses terminal selection".to_string());
    report(vec![span("● "), span("Commands").bold()], lines, columns)
}

/// The model, for the `/model` command: its source and its weights on
/// disk, the device it runs on and the memory the model takes there, and
/// how much conversation it has room for and the memory that takes, as a
/// table of labels and values.
pub fn model_listing(
    model: Model,
    device: Device,
    device_name: Option<&str>,
    size: Option<&Size>,
    columns: usize,
) -> Vec<Line> {
    let header = vec![span("● "), span(model.name().to_string()).bold()];
    let weights = model.weights();
    let on_disk = match weights.map(|weights| (weights, weights.dir())) {
        Some((weights, Some(dir))) => {
            let OnDisk { files, of, bytes } = weights.on_disk(&dir);
            match files {
                0 => "not fetched".to_string(),
                n if n == of => {
                    format!("{} in {}", units::bytes(bytes), tilde(&dir))
                }
                n => format!("{n}/{of} files, {} in {}", units::bytes(bytes), tilde(&dir)),
            }
        }
        Some((_, None)) => "cannot determine the home directory".to_string(),
        None => "none for this machine".to_string(),
    };
    let mut on = match (device, device_name) {
        (Device::Cpu, _) => "CPU".to_string(),
        (Device::Gpu(_), None) => "GPU".to_string(),
        (Device::Gpu(_), Some(name)) => format!("GPU · {name}"),
    };
    if let Some(size) = size {
        on.push_str(&format!(" · {}", units::bytes(size.model)));
    }
    let mut rows = Vec::new();
    if let Some(weights) = weights {
        rows.push((
            "source",
            format!("{} at {}", weights.repo, &weights.revision[..7]),
        ));
    }
    rows.push(("weights", on_disk));
    rows.push(("device", on));
    if let Some(size) = size {
        rows.push((
            "context",
            format!(
                "{} tokens ({})",
                size.context,
                units::bytes(size.conversation)
            ),
        ));
        rows.push((
            "sessions",
            format!("room for {} at once, sharing the model", size.sessions),
        ));
    }
    report(header, table(rows), columns)
}

/// The model at `host`, for the `/model` command: what the host calls
/// it, and how much conversation the session has room for, as a table of
/// labels and values.
pub fn hosted_listing(host: &Host, model: Model, context: usize, columns: usize) -> Vec<Line> {
    let header = vec![span("● "), span(model.name().to_string()).bold()];
    let rows = vec![
        ("provider", host.name.to_string()),
        ("model", (host.model)(model).to_string()),
        ("context", format!("{context} tokens")),
    ];
    report(header, table(rows), columns)
}

/// Where the model runs, for the provider picked that the session is on.
pub fn provider_notice(provider: Kind, model: Model) -> String {
    match provider.host() {
        None => format!("{model} runs on this machine, in the dwim server · /server shows it"),
        Some(host) if host.kind == Kind::Endpoint => {
            format!("{} runs at {}", model.name(), host.name)
        }
        Some(host) => format!(
            "{} runs at {}, as {}",
            model.name(),
            host.name,
            (host.model)(model)
        ),
    }
}

/// What the shell says on starting where the model has nowhere to run:
/// why, under `reason`, and what to do about it, whether or not there is
/// a key to OpenRouter.
pub fn nowhere(reason: &str, key: bool, columns: usize) -> Vec<Line> {
    let mut reason = reason.to_string();
    if let Some(first) = reason.get(..1) {
        reason.replace_range(..1, &first.to_uppercase());
    }
    report(
        vec![span("● "), span("No model to run yet").bold()],
        vec![reason, connect_hint(key)],
        columns,
    )
}

/// What to do to have a model where none runs, whether or not there is a
/// key to OpenRouter.
pub fn connect_hint(key: bool) -> String {
    if key {
        "/model picks where the model runs · /provider enables more providers".to_string()
    } else {
        "/login signs in to OpenRouter, which runs the model for you".to_string()
    }
}

/// What a command that needs a model says while there is none, whether
/// or not there is a key to OpenRouter.
pub fn no_provider(key: bool) -> String {
    format!("No model to answer yet · {}", connect_hint(key))
}

/// How moving the conversation to another model is acknowledged.
pub fn switched(model: Model, provider: Kind) -> String {
    match provider.host() {
        None => format!("Switched to {model}, on this machine"),
        Some(host) => format!("Switched to {model}, at {}", host.name),
    }
}

/// How a download is going: how much of the file has arrived, out of how
/// much, at what speed, and the time left once the file's size is known.
/// The fields are padded to fixed widths, as the status line's are.
pub fn download_details(done: u64, total: Option<u64>, elapsed: Duration) -> String {
    let mut details = format!("{:>8}", units::bytes(done));
    if let Some(total) = total {
        details.push_str(&format!(
            " / {:>8} ({:>3}%)",
            units::bytes(total),
            done * 100 / total.max(1)
        ));
    }
    let rate = rate(done as f64, elapsed);
    let speed = rate.map_or(String::new(), |rate| {
        format!("{}/s", units::bytes(rate as u64))
    });
    write!(details, " · {speed:>10}").expect("a String takes any write");
    if let Some(total) = total {
        let left = match rate {
            Some(rate) if done < total => {
                let left = ((total - done) as f64 / rate).round() as u64;
                match left {
                    0..60 => format!("{left}s"),
                    60..3600 => format!("{}m {:02}s", left / 60, left % 60),
                    _ => format!("{}h {:02}m", left / 3600, left % 3600 / 60),
                }
            }
            _ => String::new(),
        };
        write!(details, " · {left:>7} left").expect("a String takes any write");
    }
    details
}

/// How the thinking budget reads when asked.
pub fn budget_notice(tokens: Option<usize>) -> String {
    match tokens {
        Some(tokens) => format!("Thinking budget: {tokens} tokens"),
        None => "No thinking budget".to_string(),
    }
}

/// How setting the thinking budget is acknowledged.
pub fn budget_set(tokens: Option<usize>) -> String {
    match tokens {
        Some(tokens) => format!("Thinking budget set to {tokens} tokens"),
        None => "Thinking budget lifted".to_string(),
    }
}

/// What the `/auto` command says of auto mode, and how setting it is
/// acknowledged.
pub fn auto_notice(auto: bool) -> String {
    if auto {
        "Auto mode on: the model goes on by itself until it says it is done".to_string()
    } else {
        "Auto mode off: the model asks when it has something to ask".to_string()
    }
}

/// One line said in place of a reply.
pub fn notice(text: impl Into<String>) -> Vec<Line> {
    vec![vec![span(format!("● {}", text.into()))]]
}

/// A report: its header, then its details under `⎿`, dimmed and wrapped to
/// the terminal's `columns`, the way a tool's output follows its call.
pub fn report(
    header: Line,
    details: impl IntoIterator<Item = String>,
    columns: usize,
) -> Vec<Line> {
    let mut lines = vec![header];
    let mut first = true;
    for detail in details {
        for text in tui::wrap(&detail, columns.saturating_sub(4)) {
            let prefix = if first { "  ⎿ " } else { "    " };
            first = false;
            lines.push(vec![span(format!("{prefix}{text}")).dark_gray()]);
        }
    }
    lines
}

/// Rows of a label and a value as lines, with the values aligned.
fn table(rows: Vec<(&str, String)>) -> Vec<String> {
    let width = rows.iter().map(|(label, _)| label.len()).max().unwrap_or(0) + 2;
    rows.into_iter()
        .map(|(label, value)| format!("{label:<width$}{value}"))
        .collect()
}

/// What part of the reply is being generated.
#[derive(Clone, Copy, PartialEq)]
pub enum Segment {
    /// The model's thought, before it replies.
    Thought,
    /// The reply itself.
    Text,
    /// The note the model goes on from after the conversation is compacted.
    Note,
}

/// A reply aligned with the user's text. Thoughts and compaction notes
/// are marked and dimmed so the reply stands out from them.
pub fn reply_line(segment: Segment, (i, text): (usize, &str)) -> Line {
    match segment {
        Segment::Thought | Segment::Note => {
            let bullet = if i == 0 { span("✻ ") } else { span("  ") };
            vec![bullet.dark_gray(), span(text).dark_gray().italic()]
        }
        Segment::Text => vec![span("  "), span(text)],
    }
}

/// How fast `done` of something went in `elapsed`, per second; nothing
/// before a second has passed, or before anything was done, since it is
/// too early to tell.
pub fn rate(done: f64, elapsed: Duration) -> Option<f64> {
    (elapsed >= Duration::from_secs(1) && done > 0.0).then(|| done / elapsed.as_secs_f64())
}

/// A path, with the home directory as `~`.
pub fn tilde(path: &Path) -> String {
    match sys::dirs::home().and_then(|home| path.strip_prefix(home).ok()) {
        Some(rest) if rest.as_os_str().is_empty() => "~".to_string(),
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}
