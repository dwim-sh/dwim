//! What is in a file, a line at a time: which lines were added and
//! removed, and what each piece of a line is, for an app to colour.

use std::fs;

use serde::Serialize;

use crate::project::{Result, Source};

/// A file, with what changed in it.
#[derive(Serialize)]
pub struct Code {
    /// Its path in the project.
    pub path: String,
    pub lines: Vec<Line>,
    /// Whether it is longer than what is here.
    pub cut: bool,
}

/// A line of a file.
#[derive(Debug, PartialEq, Serialize)]
pub struct Line {
    /// Its number in the file as it is now; none for one that was removed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub number: Option<usize>,
    pub mark: Mark,
    /// Its text, in pieces of one kind each.
    pub pieces: Vec<(Kind, String)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mark {
    Same,
    Added,
    Removed,
}

/// What a piece of code is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Text,
    Comment,
    String,
    Keyword,
    Number,
}

/// Most lines that are shown of a file: more was not written by hand.
const MOST: usize = 20_000;

/// Most characters that are shown of a line.
const WIDEST: usize = 1_000;

/// The file at `path` of the project at `source`.
pub fn code(source: &Source, path: &str) -> Result<Code> {
    let git = source.git()?;
    let full = git.root().join(path);
    let text = match git.diff(&source.since, path)? {
        Some(changed) => changed,
        None => {
            let mark = if git.has(path)? { ' ' } else { '+' };
            let found = fs::symlink_metadata(&full)?;
            let text = if found.is_symlink() {
                format!("A link to {}", fs::read_link(&full)?.display())
            } else {
                let bytes = fs::read(&full)?;
                if bytes.contains(&0) {
                    "Not a text file".to_string()
                } else {
                    String::from_utf8_lossy(&bytes).into_owned()
                }
            };
            text.lines().map(|line| format!("{mark}{line}\n")).collect()
        }
    };

    let ending = path.rsplit_once('.').map_or("", |(_, ending)| ending);
    // What was removed may have left a comment or a string open that what
    // came for it does not, so each is read on its own.
    let (mut now, mut before) = (Reader::new(ending), Reader::new(ending));
    let mut number = 0;
    let mut lines = Vec::new();
    let mut cut = false;
    for line in text.lines() {
        let (mark, line) = match line.split_at_checked(1) {
            Some(("+", line)) => (Mark::Added, line),
            Some(("-", line)) => (Mark::Removed, line),
            Some((" ", line)) => (Mark::Same, line),
            // That the last line has no end.
            Some(("\\", _)) => continue,
            _ => (Mark::Same, line),
        };
        if lines.len() == MOST {
            cut = true;
            break;
        }
        let shown: String = line.chars().take(WIDEST).collect();
        let pieces = match mark {
            Mark::Added => now.read(&shown),
            Mark::Removed => before.read(&shown),
            Mark::Same => {
                before.read(&shown);
                now.read(&shown)
            }
        };
        number += usize::from(mark != Mark::Removed);
        lines.push(Line {
            number: (mark != Mark::Removed).then_some(number),
            mark,
            pieces,
        });
    }
    Ok(Code {
        path: path.to_string(),
        lines,
        cut,
    })
}

/// Lines of code that are in no file, in the language of files that end in
/// `ending`.
pub fn paint(ending: &str, lines: &[&str]) -> Vec<Vec<(Kind, String)>> {
    let mut reader = Reader::new(ending);
    lines.iter().map(|line| reader.read(line)).collect()
}

/// How a family of languages is written.
struct Style {
    /// The endings of the names of files written in it.
    endings: &'static [&'static str],
    /// What starts a comment that goes on to the end of the line.
    comment: &'static str,
    /// What starts and ends a comment, or a string, that can have several
    /// lines.
    blocks: &'static [(&'static str, &'static str, Kind)],
    quotes: &'static [char],
    keywords: &'static str,
}

const C_COMMENT: (&str, &str, Kind) = ("/*", "*/", Kind::Comment);

static STYLES: [Style; 6] = [
    Style {
        endings: &["rs"],
        comment: "//",
        blocks: &[C_COMMENT],
        quotes: &['"'],
        keywords: "as async await break const continue crate dyn else enum extern false fn for if \
                   impl in let loop match mod move mut pub ref return self Self static struct \
                   super trait true type unsafe use where while",
    },
    Style {
        endings: &["ts", "tsx", "js", "jsx", "mjs", "vue", "svelte"],
        comment: "//",
        blocks: &[C_COMMENT, ("`", "`", Kind::String)],
        quotes: &['"', '\''],
        keywords: "as async await break case catch class const continue default delete do else \
                   enum export extends false finally for from function if implements import in \
                   instanceof interface let new null of private public readonly return static \
                   super switch this throw true try type typeof undefined var void while yield",
    },
    Style {
        endings: &["py"],
        comment: "#",
        blocks: &[
            ("\"\"\"", "\"\"\"", Kind::String),
            ("'''", "'''", Kind::String),
        ],
        quotes: &['"', '\''],
        keywords: "and as assert async await break class continue def del elif else except False \
                   finally for from global if import in is lambda None nonlocal not or pass raise \
                   return True try while with yield match case self",
    },
    Style {
        endings: &["swift", "go", "kt", "java", "cs"],
        comment: "//",
        blocks: &[C_COMMENT, ("\"\"\"", "\"\"\"", Kind::String)],
        quotes: &['"'],
        keywords: "as async await break case catch chan class const continue default defer do \
                   else enum extends extension false final finally for fun func go guard if \
                   implements import in init interface internal is let map new nil null override \
                   package private protocol public range return select self static struct super \
                   switch this throw throws true try type typealias val var void when where while",
    },
    Style {
        endings: &[
            "c", "cc", "cpp", "h", "hpp", "m", "mm", "metal", "cu", "wgsl", "css", "scss",
        ],
        comment: "//",
        blocks: &[C_COMMENT],
        quotes: &['"', '\''],
        keywords: "auto bool break case char class const constexpr continue default delete do \
                   double else enum extern false float fn for if inline int let long namespace \
                   new nullptr operator private public return short signed sizeof static struct \
                   switch template this true typedef typename union unsigned using var virtual \
                   void while",
    },
    Style {
        endings: &["sh", "rb", "toml", "yaml", "yml"],
        comment: "#",
        blocks: &[],
        quotes: &['"', '\''],
        keywords: "begin case class def do done elif else elsif end ensure esac export false fi \
                   for function if in local module nil require rescue return self then true \
                   unless until while yield",
    },
];

/// Reads lines one after the other, and tells what their pieces are. It
/// goes by how a language looks, not by its grammar.
struct Reader {
    style: Option<&'static Style>,
    /// What ends the comment or string that the last line left open.
    open: Option<(&'static str, Kind)>,
}

impl Reader {
    fn new(ending: &str) -> Self {
        Self {
            style: STYLES.iter().find(|style| style.endings.contains(&ending)),
            open: None,
        }
    }

    fn read(&mut self, line: &str) -> Vec<(Kind, String)> {
        let mut pieces: Vec<(Kind, String)> = Vec::new();
        let mut add = |kind: Kind, text: &str| match pieces.last_mut() {
            Some((last, had)) if *last == kind => had.push_str(text),
            _ if text.is_empty() => {}
            _ => pieces.push((kind, text.to_string())),
        };
        let Some(style) = self.style else {
            add(Kind::Text, line);
            return pieces;
        };
        let mut rest = line;
        while !rest.is_empty() {
            if let Some((end, kind)) = self.open {
                let Some(at) = rest.find(end) else {
                    add(kind, rest);
                    break;
                };
                let (inside, after) = rest.split_at(at + end.len());
                add(kind, inside);
                self.open = None;
                rest = after;
                continue;
            }
            if rest.starts_with(style.comment) {
                add(Kind::Comment, rest);
                break;
            }
            if let Some((start, end, kind)) = style
                .blocks
                .iter()
                .find(|(start, ..)| rest.starts_with(start))
            {
                add(*kind, start);
                self.open = Some((end, *kind));
                rest = &rest[start.len()..];
                continue;
            }
            let first = rest.chars().next().unwrap_or_default();
            let (kind, length) = if style.quotes.contains(&first) {
                (Kind::String, quoted(rest, first))
            } else if first.is_alphanumeric() || first == '_' {
                let length = rest
                    .find(|c: char| !c.is_alphanumeric() && c != '_')
                    .unwrap_or(rest.len());
                let word = &rest[..length];
                let kind = if first.is_ascii_digit() {
                    Kind::Number
                } else if style.keywords.split_whitespace().any(|known| known == word) {
                    Kind::Keyword
                } else {
                    Kind::Text
                };
                (kind, length)
            } else {
                (Kind::Text, first.len_utf8())
            };
            add(kind, &rest[..length]);
            rest = &rest[length..];
        }
        pieces
    }
}

/// How long the string that `text` starts with is, to the `quote` that
/// ends it, or to the end of the line.
fn quoted(text: &str, quote: char) -> usize {
    let mut escaped = false;
    for (at, c) in text.char_indices().skip(1) {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            _ if c == quote => return at + c.len_utf8(),
            _ => {}
        }
    }
    text.len()
}

#[cfg(test)]
mod tests {
    use std::{env, path::PathBuf, process::Command};

    use super::*;

    #[test]
    fn a_comment_goes_on_over_lines_and_a_quote_in_a_string_does_not_end_it() {
        let mut reader = Reader::new("rs");
        assert_eq!(
            reader.read(r#"let a = "b\"c"; /* d"#),
            [
                (Kind::Keyword, "let".to_string()),
                (Kind::Text, " a = ".to_string()),
                (Kind::String, r#""b\"c""#.to_string()),
                (Kind::Text, "; ".to_string()),
                (Kind::Comment, "/* d".to_string()),
            ]
        );
        assert_eq!(
            reader.read("e */ 10"),
            [
                (Kind::Comment, "e */".to_string()),
                (Kind::Text, " ".to_string()),
                (Kind::Number, "10".to_string()),
            ]
        );
    }

    #[test]
    fn a_file_has_what_was_added_and_removed_in_its_place() {
        let dir: PathBuf = env::temp_dir().join(format!("dwim-code-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.txt"), "one\ntwo\nthree\n").unwrap();
        fs::write(dir.join("gone.txt"), "it was\n").unwrap();
        for args in [
            &["init", "-q"][..],
            &["add", "-A"],
            &[
                "-c",
                "user.name=a",
                "-c",
                "user.email=a@a",
                "commit",
                "-qm",
                "a",
            ],
        ] {
            let mut git = Command::new("git");
            assert!(
                git.arg("-C")
                    .arg(&dir)
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        fs::write(dir.join("a.txt"), "one\n2\nthree\nfour").unwrap();
        fs::write(dir.join("new [1].txt"), "new\n").unwrap();
        fs::remove_file(dir.join("gone.txt")).unwrap();
        let source = Source {
            dir: dir.clone(),
            since: "HEAD".to_string(),
            ledger: None,
        };
        let shown = |path: &str| -> Vec<(Mark, Option<usize>, String)> {
            let lines = code(&source, path).unwrap().lines;
            let text = |line: &Line| line.pieces.iter().map(|(_, text)| text.as_str()).collect();
            lines
                .iter()
                .map(|line| (line.mark, line.number, text(line)))
                .collect()
        };
        let line = |mark, number, text: &str| (mark, number, text.to_string());
        assert_eq!(
            shown("a.txt"),
            [
                line(Mark::Same, Some(1), "one"),
                line(Mark::Removed, None, "two"),
                line(Mark::Added, Some(2), "2"),
                line(Mark::Same, Some(3), "three"),
                line(Mark::Added, Some(4), "four"),
            ]
        );
        assert_eq!(shown("new [1].txt"), [line(Mark::Added, Some(1), "new")]);
        assert_eq!(shown("gone.txt"), [line(Mark::Removed, None, "it was")]);
        fs::remove_dir_all(&dir).unwrap();
    }
}
