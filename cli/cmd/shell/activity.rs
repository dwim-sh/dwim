//! Tool calls in the conversation: a short live tail, then a folded result.

use std::time::Instant;

use dwim::tools::bash::Progress;
use ratatui::style::Stylize;

use crate::tui::{self, Line, Screen, span};

const TAIL: usize = 5;

pub struct Tool {
    entry: usize,
    name: String,
    title: String,
    started: Instant,
}

impl Tool {
    pub fn new(
        screen: &mut Screen,
        pending: &[Line],
        name: &str,
        detail: &str,
        expanded: bool,
    ) -> Self {
        let detail = tui::sanitize(detail).replace('\n', " ");
        let title = match name {
            "bash" => format!("$ {detail}"),
            "job" if !detail.is_empty() => detail,
            _ => format!("{name} {detail}").trim_end().to_string(),
        };
        let heading = vec![span(format!("{title} · running")).light_yellow()];
        let entry = screen.tool(pending, heading, expanded);
        Self {
            entry,
            name: name.to_string(),
            title,
            started: Instant::now(),
        }
    }

    pub fn progress(&self, screen: &mut Screen, progress: &Progress) {
        let preview: Vec<_> = progress
            .tail
            .iter()
            .map(|line| {
                let text = span(format!("    {}", tui::sanitize(&line.text)));
                vec![if line.stderr {
                    text.yellow()
                } else {
                    text.dark_gray()
                }]
            })
            .collect();
        screen.update_tool(
            self.entry,
            vec![
                span(format!(
                    "{} · {}s",
                    self.title,
                    self.started.elapsed().as_secs()
                ))
                .light_yellow(),
            ],
            preview.clone(),
            preview,
        );
    }

    pub fn finish(self, screen: &mut Screen, output: &str) {
        let output = tui::sanitize(output);
        let (status, failed) = outcome(&self.name, &output);
        let title = span(format!("{}{status}", self.title));
        let heading = vec![if failed {
            title.light_red()
        } else {
            title.dark_gray()
        }];
        let preview = if failed {
            failure_preview(&output)
        } else {
            Vec::new()
        };
        let body = output
            .lines()
            .map(|line| vec![span(format!("    {line}")).dark_gray()])
            .collect();
        screen.finish_tool(self.entry, heading, preview, body);
    }
}

/// Command exit status takes precedence over words in its output.
fn outcome(name: &str, output: &str) -> (String, bool) {
    let last = output.lines().last().unwrap_or_default();
    if name == "bash" || name == "job" {
        if let Some(code) = last
            .strip_prefix("[exit code ")
            .and_then(|code| code.strip_suffix(']'))
        {
            return match code {
                "0" => (" · ok".to_string(), false),
                _ => (format!(" · exit {code}"), true),
            };
        }
        if last.starts_with("[killed by signal ") || last.contains("interrupted") {
            return (" · interrupted".to_string(), true);
        }
        if last.starts_with("[still running ")
            || last.starts_with("[job ") && last.contains("running")
        {
            return (" · running in background".to_string(), false);
        }
    }
    if output.starts_with("error:") {
        (" · failed".to_string(), true)
    } else {
        (String::new(), false)
    }
}

/// Keeps an error near the start as well as the end of a failed result.
fn failure_preview(output: &str) -> Vec<Line> {
    let lines: Vec<_> = output
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let start = lines.len().saturating_sub(TAIL);
    let error = lines[..start]
        .iter()
        .find(|line| line.trim_start().starts_with("error:"));
    let mut preview = Vec::new();
    if let Some(error) = error {
        preview.push(vec![span(format!("    {error}")).light_red()]);
    }
    let start = lines.len().saturating_sub(TAIL - preview.len());
    preview.extend(
        lines[start..]
            .iter()
            .map(|line| vec![span(format!("    {line}")).light_red()]),
    );
    preview
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_failure_comes_from_exit_status_not_output_words() {
        assert!(!outcome("bash", "error: an example in a source file\n[exit code 0]").1);
        assert!(outcome("bash", "all done\n[exit code 7]").1);
        assert!(outcome("read", "error: file not found").1);
        assert!(outcome("bash", "[killed by signal 9 (KILL)]").1);
        assert!(!outcome("bash", "[still running after 1 s, goes on as job 1]").1);
    }

    #[test]
    fn failed_output_keeps_the_error_after_a_long_trailing_log() {
        let output = format!(
            "error: missing input\n{}\n[exit code 1]",
            "cleanup\n".repeat(100)
        );
        let preview = failure_preview(&output);
        assert!(preview.len() <= TAIL);
        assert!(
            preview
                .iter()
                .flatten()
                .any(|span| span.content.contains("missing input"))
        );
        assert!(
            preview
                .iter()
                .flatten()
                .any(|span| span.content.contains("exit code 1"))
        );
    }
}
