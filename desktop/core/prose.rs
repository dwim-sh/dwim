//! What the agent writes, read as the Markdown it is, for an app to show
//! in the colours and letters of its own. It takes the Markdown that
//! models write, not all there is; what it does not know is text.

use serde::Serialize;

use crate::project::{Kind, paint};

/// A part of a text that stands on its own lines.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Block {
    Heading {
        level: usize,
        spans: Vec<Span>,
    },
    Text {
        spans: Vec<Span>,
    },
    /// Of a list: how many lists it is in beside its own, and its number or
    /// the dot before it.
    Item {
        depth: usize,
        mark: String,
        spans: Vec<Span>,
    },
    Quote {
        spans: Vec<Span>,
    },
    Code {
        lines: Vec<Vec<(Kind, String)>>,
    },
    /// The first row is what the columns are called.
    Table {
        rows: Vec<Vec<Vec<Span>>>,
    },
    Rule,
}

/// A piece of a line, and how it is written.
pub type Span = (Style, String);

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Style {
    Plain,
    Strong,
    Emphasis,
    Code,
    Link,
}

/// The blocks of `text`, which may still be being written.
pub fn read(text: &str) -> Vec<Block> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks: Vec<Block> = Vec::new();
    // The lines of the paragraph, item or quote that is being read.
    let mut open: Option<(Block, String)> = None;
    let mut at = 0;
    while at < lines.len() {
        let line = lines[at];
        let inner = line.trim();
        at += 1;
        if let Some(fence) = ["```", "~~~"]
            .into_iter()
            .find(|fence| inner.starts_with(fence))
        {
            close(&mut blocks, &mut open);
            let indent = line.len() - line.trim_start().len();
            let body: Vec<&str> = lines[at..]
                .iter()
                .take_while(|line| !line.trim().starts_with(fence))
                .map(|line| {
                    let blank = line.len() - line.trim_start().len();
                    &line[indent.min(blank)..]
                })
                .collect();
            at += body.len() + 1;
            blocks.push(Block::Code {
                lines: paint(ending(inner.trim_matches(['`', '~'])), &body),
            });
        } else if inner.is_empty() {
            close(&mut blocks, &mut open);
        } else if let Some((level, title)) = heading(inner) {
            close(&mut blocks, &mut open);
            blocks.push(Block::Heading {
                level,
                spans: spans(title),
            });
        } else if inner.len() > 2
            && ["-", "*", "_"]
                .iter()
                .any(|c| inner.replace(c, "").is_empty())
        {
            close(&mut blocks, &mut open);
            blocks.push(Block::Rule);
        } else if inner.starts_with('|') && lines.get(at).is_some_and(|next| is_divider(next)) {
            close(&mut blocks, &mut open);
            let body = lines[at + 1..]
                .iter()
                .take_while(|line| line.trim().starts_with('|'));
            let rows: Vec<_> = body.map(|line| row(line)).collect();
            at += 1 + rows.len();
            blocks.push(Block::Table {
                rows: [vec![row(inner)], rows].concat(),
            });
        } else if let Some((mark, text)) = item(inner) {
            close(&mut blocks, &mut open);
            let indent = line.len() - line.trim_start().len();
            let block = Block::Item {
                depth: indent.div_ceil(4).min(5),
                mark,
                spans: Vec::new(),
            };
            open = Some((block, text.to_string()));
        } else if let Some(text) = inner.strip_prefix('>') {
            if !matches!(open, Some((Block::Quote { .. }, _))) {
                close(&mut blocks, &mut open);
            }
            let quote = || (Block::Quote { spans: Vec::new() }, String::new());
            join(&mut open.get_or_insert_with(quote).1, text.trim());
        } else {
            let text = || (Block::Text { spans: Vec::new() }, String::new());
            join(&mut open.get_or_insert_with(text).1, inner);
        }
    }
    close(&mut blocks, &mut open);
    blocks
}

fn join(text: &mut String, more: &str) {
    if !text.is_empty() {
        text.push(' ');
    }
    text.push_str(more);
}

fn close(blocks: &mut Vec<Block>, open: &mut Option<(Block, String)>) {
    if let Some((mut block, text)) = open.take() {
        if let Block::Text { spans: to }
        | Block::Item { spans: to, .. }
        | Block::Quote { spans: to } = &mut block
        {
            *to = spans(&text);
        }
        blocks.push(block);
    }
}

fn heading(line: &str) -> Option<(usize, &str)> {
    let title = line.trim_start_matches('#');
    let level = line.len() - title.len();
    ((1..=6).contains(&level) && title.starts_with(' '))
        .then(|| (level, title.trim().trim_end_matches('#').trim_end()))
}

fn item(line: &str) -> Option<(String, &str)> {
    if let Some(text) = ["- ", "* ", "+ "].iter().find_map(|m| line.strip_prefix(m)) {
        return Some(("•".to_string(), text.trim_start()));
    }
    let digits = line.find(|c: char| !c.is_ascii_digit())?;
    let text = line[digits..].strip_prefix(". ")?;
    (1..=3)
        .contains(&digits)
        .then(|| (format!("{}.", &line[..digits]), text.trim_start()))
}

/// Whether `line` is the one under what the columns of a table are called.
fn is_divider(line: &str) -> bool {
    let line = line.trim();
    line.starts_with('|') && line.contains('-') && line.chars().all(|c| "|-: ".contains(c))
}

fn row(line: &str) -> Vec<Vec<Span>> {
    let line = line.trim();
    let line = line.strip_prefix('|').unwrap_or(line);
    let line = line.strip_suffix('|').unwrap_or(line);
    line.split('|').map(|cell| spans(cell.trim())).collect()
}

/// The ending that files in the language a block of code names have.
fn ending(language: &str) -> &str {
    match language.split_whitespace().next().unwrap_or_default() {
        "rust" => "rs",
        "python" => "py",
        "javascript" => "js",
        "typescript" => "ts",
        "bash" | "shell" | "zsh" | "console" => "sh",
        "golang" => "go",
        "kotlin" => "kt",
        "ruby" => "rb",
        "c++" => "cpp",
        other => other,
    }
}

/// The pieces of a line.
fn spans(text: &str) -> Vec<Span> {
    let mut spans: Vec<Span> = Vec::new();
    let mut plain = String::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let after_word = plain.chars().last().is_some_and(char::is_alphanumeric);
        if let Some((style, inside, length)) = styled(rest, after_word) {
            if !plain.is_empty() {
                spans.push((Style::Plain, std::mem::take(&mut plain)));
            }
            spans.push((style, inside.to_string()));
            rest = &rest[length..];
            continue;
        }
        let escaped = rest.chars().nth(1);
        if first == '\\' && escaped.is_some_and(|c| c.is_ascii_punctuation()) {
            plain.extend(escaped);
            rest = &rest[2..];
            continue;
        }
        plain.push(first);
        rest = &rest[first.len_utf8()..];
    }
    if !plain.is_empty() {
        spans.push((Style::Plain, plain));
    }
    spans
}

/// What `text` starts with, if that is not plain: how it is written, what
/// is in it, and how long it is with its marks.
fn styled(text: &str, after_word: bool) -> Option<(Style, &str, usize)> {
    if text.starts_with('`') {
        let ticks = text.len() - text.trim_start_matches('`').len();
        let mark = &text[..ticks];
        let inside = &text[ticks..][..text[ticks..].find(mark)?];
        return Some((Style::Code, inside.trim(), inside.len() + 2 * ticks));
    }
    if let Some(inside) = text.strip_prefix('[') {
        let (name, rest) = inside.split_once("](")?;
        let end = rest.find(')')?;
        return (!name.contains(['[', '\n'])).then_some((
            Style::Link,
            name.trim_matches('`'),
            name.len() + end + 4,
        ));
    }
    for (mark, style) in [
        ("**", Style::Strong),
        ("__", Style::Strong),
        ("*", Style::Emphasis),
        ("_", Style::Emphasis),
    ] {
        let Some(rest) = text.strip_prefix(mark) else {
            continue;
        };
        if after_word || rest.starts_with(char::is_whitespace) {
            return None;
        }
        let end = rest.find(mark).filter(|end| *end > 0)?;
        let inside = &rest[..end];
        let goes_on = rest[end + mark.len()..].starts_with(char::is_alphanumeric);
        if goes_on || inside.ends_with(char::is_whitespace) {
            return None;
        }
        return Some((style, inside.trim_matches('`'), end + 2 * mark.len()));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(text: &str) -> Span {
        (Style::Plain, text.to_string())
    }

    #[test]
    fn reads_lists_code_and_tables_between_paragraphs() {
        let text = "Two\nlines.\n\n1. **One** of `a_b_c`\n   goes on\n    - in it\n\
                    ```rust\nlet a = 1;\n```\n| a | b |\n|---|:-:|\n| 1 | 2 |\n## End";
        let blocks = read(text);
        let text = Block::Text {
            spans: vec![plain("Two lines.")],
        };
        assert_eq!(blocks[0], text);
        let one = Block::Item {
            depth: 0,
            mark: "1.".to_string(),
            spans: vec![
                (Style::Strong, "One".to_string()),
                plain(" of "),
                (Style::Code, "a_b_c".to_string()),
                plain(" goes on"),
            ],
        };
        assert_eq!(blocks[1], one);
        assert!(matches!(&blocks[2], Block::Item { depth: 1, .. }));
        let Block::Code { lines } = &blocks[3] else {
            panic!("{:?}", blocks[3]);
        };
        assert_eq!(lines[0][0], (Kind::Keyword, "let".to_string()));
        assert!(matches!(&blocks[4], Block::Table { rows } if rows.len() == 2));
        assert!(matches!(&blocks[5], Block::Heading { level: 2, .. }));
    }

    #[test]
    fn what_only_looks_like_a_mark_is_text() {
        for text in [
            "2 * 3 * 4",
            "snake_case_name",
            "an open `tick",
            "**half",
            "a [b] c",
            "é\\",
        ] {
            assert_eq!(spans(text), [plain(text)]);
        }
        assert_eq!(spans("\\*a\\*"), [plain("*a*")]);
        assert!(matches!(&read("```\nnot closed")[..], [Block::Code { .. }]));
    }
}
