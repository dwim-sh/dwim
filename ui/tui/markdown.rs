//! Markdown in a reply: text is parsed into blocks, and a block is laid
//! out as rows for a width. Nothing here draws.
//!
//! A reply is parsed while it is still arriving, so the parser works a
//! line of the text at a time, and a line that has ended never changes
//! what the lines before it became. That is why each line of text is a
//! paragraph of its own, a `---` under a line does not make it a heading,
//! and a table starts with `|`. What cannot be told yet is held back: a
//! table until a line that is not a row of it, and a line still being
//! written while it could yet turn into a fence, a rule or a table row.
//!
//! Text that is not Markdown stays as it is, and so does a marker that is
//! never closed.

use std::rc::Rc;

use ratatui::{
    style::{Color, Modifier, Style},
    text::Span,
};
use unicode_width::UnicodeWidthStr;

use super::screen::{self, Entry, Line, TextRow, span};

/// A piece of a reply that is laid out by itself.
#[derive(Clone, Debug, PartialEq)]
pub enum Block {
    /// An empty line.
    Blank,
    /// A line of text, as a paragraph, a heading, a list item or a quote
    /// has: `lead` comes before its first row, and `hang`, as wide, before
    /// the rows it wraps onto.
    Text { lead: Line, hang: Line, body: Line },
    /// A rule across the width, which names `label` if there is one: a
    /// horizontal rule, or the head of a code block with its language.
    Rule { indent: usize, label: String },
    /// A line of a code block.
    Code { indent: usize, text: String },
    /// A table, the header first among its rows.
    Table {
        indent: usize,
        aligns: Vec<Align>,
        rows: Vec<Vec<Line>>,
    },
}

/// Where a table's column puts its text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Align {
    Left,
    Center,
    Right,
}

impl Block {
    /// The block as an entry of the conversation, `margin` columns in,
    /// laid out again whenever the width changes.
    pub fn entry(self, margin: usize) -> Entry {
        if self == Block::Blank {
            return Entry::Line(Line::new());
        }
        Entry::Flow(Rc::new(move |columns| {
            let mut rows = layout(&self, columns.saturating_sub(margin));
            for row in &mut rows {
                row.line.insert(0, span(" ".repeat(margin)));
                row.indent += margin;
            }
            rows
        }))
    }
}

/// Parses a reply into blocks. Unless the reply is `done`, its last line
/// is still being written: the number returned is how many of the blocks
/// are finished, and are the same whatever text follows, and the blocks
/// after them are the last line as it stands.
pub fn parse(text: &str, done: bool) -> (Vec<Block>, usize) {
    let mut lines: Vec<&str> = text.split('\n').collect();
    let last = lines.pop().unwrap_or("");
    let mut parser = Parser::default();
    for line in lines {
        parser.line(line);
    }
    if done {
        if !last.is_empty() {
            parser.line(last);
        }
        parser.settle();
        let finished = parser.blocks.len();
        return (parser.blocks, finished);
    }
    if parser.holds(last) {
        let finished = parser.blocks.len();
        return (parser.blocks, finished);
    }
    // The last line is not a row of a table, so a table before it is
    // complete.
    parser.settle();
    let finished = parser.blocks.len();
    parser.line(last);
    (parser.blocks, finished)
}

/// Lays a block out in rows at most `width` columns wide. Text wraps under
/// where it starts, code keeps its lines, wrapping only those wider than
/// the width, and a table's columns narrow, the widest first, until it
/// fits.
pub fn layout(block: &Block, width: usize) -> Vec<TextRow> {
    let width = width.max(1);
    match block {
        Block::Blank => vec![row(Line::new(), 0)],
        Block::Text { lead, hang, body } => {
            // Deep nesting in a narrow terminal leaves half of it for text.
            let lead = screen::truncate(lead, width / 2);
            let hang = screen::truncate(hang, width / 2);
            let room = width - screen::width(&lead).max(screen::width(&hang));
            let mut rows = Vec::new();
            for (i, line) in wrap(body, room).into_iter().enumerate() {
                let prefix = if i == 0 { &lead } else { &hang };
                let mut text = prefix.clone();
                text.extend(line);
                rows.push(TextRow {
                    line: text,
                    wrapped: i > 0,
                    indent: if i == 0 { 0 } else { screen::width(&hang) },
                    ornament: false,
                });
            }
            rows
        }
        Block::Rule { indent, label } => {
            let indent = (*indent).min(width / 2);
            let mut text = if label.is_empty() {
                String::new()
            } else {
                format!("── {label} ")
            };
            let room = width - indent;
            text.push_str(&"─".repeat(room.saturating_sub(text.width())));
            let mut line = vec![span(" ".repeat(indent))];
            line.extend(screen::truncate(&vec![dim(text)], room));
            vec![TextRow {
                line,
                wrapped: false,
                indent,
                ornament: true,
            }]
        }
        Block::Code { indent, text } => {
            let indent = (indent + CODE_INDENT).min(width / 2);
            let mut rows = Vec::new();
            for (i, line) in wrap(&vec![span(text.clone())], width - indent)
                .into_iter()
                .enumerate()
            {
                let mut text = vec![span(" ".repeat(indent))];
                text.extend(line);
                rows.push(TextRow {
                    line: text,
                    wrapped: i > 0,
                    indent,
                    ornament: false,
                });
            }
            rows
        }
        Block::Table {
            indent,
            aligns,
            rows,
        } => table(*indent, aligns, rows, width),
    }
}

/// How far code is indented under the rule at its head.
const CODE_INDENT: usize = 2;

/// The columns between two columns of a table.
const GAP: usize = 2;

/// A table's rows: its columns as wide as their widest cell where there
/// is room, and otherwise the widest of them narrowed alike, with the
/// cells wrapped; a rule under the header; and a line between rows once
/// any of them takes more than one. A table with more columns than
/// the width has room for is shown a row to a line instead.
fn table(indent: usize, aligns: &[Align], rows: &[Vec<Line>], width: usize) -> Vec<TextRow> {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    if columns == 0 {
        return Vec::new();
    }
    let indent = indent.min(width / 2);
    if GAP * (columns - 1) + columns > width - indent {
        // Too many columns to stand side by side: a row to a line.
        let pad = vec![span(" ".repeat(indent))];
        return rows
            .iter()
            .flat_map(|cells| {
                let mut body = Line::new();
                for (at, cell) in cells.iter().enumerate() {
                    if at > 0 {
                        body.push(dim(" | "));
                    }
                    body.extend(cell.clone());
                }
                let text = Block::Text {
                    lead: pad.clone(),
                    hang: pad.clone(),
                    body,
                };
                layout(&text, width)
            })
            .collect();
    }
    let natural: Vec<usize> = (0..columns)
        .map(|column| {
            rows.iter()
                .filter_map(|row| row.get(column))
                .map(screen::width)
                .max()
                .unwrap_or(0)
                .max(1)
        })
        .collect();
    let room = (width - indent)
        .saturating_sub(GAP * (columns - 1))
        .max(columns);
    let mut cap = natural.iter().copied().max().unwrap_or(1);
    while cap > 1 && natural.iter().map(|&n| n.min(cap)).sum::<usize>() > room {
        cap -= 1;
    }
    let widths: Vec<usize> = natural.iter().map(|&n| n.min(cap)).collect();

    let wrapped: Vec<Vec<Vec<Line>>> = rows
        .iter()
        .map(|row| {
            (0..columns)
                .map(|column| match row.get(column) {
                    Some(cell) => wrap(cell, widths[column]),
                    None => vec![Line::new()],
                })
                .collect()
        })
        .collect();
    let height = |cells: &Vec<Vec<Line>>| cells.iter().map(Vec::len).max().unwrap_or(1);
    let tall = wrapped.iter().any(|cells| height(cells) > 1);

    let mut laid = Vec::new();
    for (at, cells) in wrapped.iter().enumerate() {
        if at > 1 && tall {
            laid.push(TextRow {
                line: Line::new(),
                wrapped: false,
                indent: 0,
                ornament: true,
            });
        }
        for part in 0..height(cells) {
            let mut line = vec![span(" ".repeat(indent))];
            for (column, cell) in cells.iter().enumerate() {
                let text = cell.get(part).cloned().unwrap_or_default();
                let space = widths[column].saturating_sub(screen::width(&text));
                let align = aligns.get(column).copied().unwrap_or(Align::Left);
                let before = match align {
                    Align::Left => 0,
                    Align::Center => space / 2,
                    Align::Right => space,
                };
                let last = column + 1 == columns;
                let after = if last { 0 } else { space - before + GAP };
                line.push(span(" ".repeat(before)));
                line.extend(text);
                line.push(span(" ".repeat(after)));
            }
            laid.push(row(line, indent));
        }
        if at == 0 {
            let mut line = vec![span(" ".repeat(indent))];
            for (column, &width) in widths.iter().enumerate() {
                if column > 0 {
                    line.push(span(" ".repeat(GAP)));
                }
                line.push(dim("─".repeat(width)));
            }
            laid.push(TextRow {
                line,
                wrapped: false,
                indent,
                ornament: true,
            });
        }
    }
    laid
}

/// The lines read so far, as blocks, and what the next line depends on.
#[derive(Default)]
struct Parser {
    blocks: Vec<Block>,
    /// The list items the next line may belong to, the outermost first.
    list: Vec<Level>,
    /// The code block the next line is in.
    fence: Option<Fence>,
    /// The table the next line may be a row of.
    table: Option<Table>,
}

/// A list item that lines after it may nest under.
struct Level {
    /// The column of its marker in the text.
    source: usize,
    /// The columns its marker and its text are shown at.
    marker: usize,
    text: usize,
}

/// An open code block: what closes it, the indentation its lines lose,
/// and where they are shown.
struct Fence {
    mark: char,
    length: usize,
    source: usize,
    indent: usize,
}

/// Lines that start with `|`: a table once the line under the first is a
/// delimiter row, which gives `aligns`, and until then one line, `head`,
/// that may be a table's header or only text.
struct Table {
    indent: usize,
    head: String,
    aligns: Option<Vec<Align>>,
    rows: Vec<Vec<Line>>,
}

impl Parser {
    /// Takes a whole line of the text.
    fn line(&mut self, line: &str) {
        let rest = line.trim_start_matches(' ');
        let source = line.len() - rest.len();
        if let Some(fence) = &self.fence {
            let end = rest.trim_end();
            if end.len() >= fence.length && end.chars().all(|c| c == fence.mark) {
                self.fence = None;
            } else {
                self.blocks.push(Block::Code {
                    indent: fence.indent,
                    text: line[source.min(fence.source)..].to_string(),
                });
            }
            return;
        }
        if rest.starts_with('|') {
            self.table_line(source, rest);
            return;
        }
        self.settle();
        if rest.is_empty() {
            if self.blocks.last() != Some(&Block::Blank) {
                self.blocks.push(Block::Blank);
            }
        } else if let Some((mark, length, info)) = fence(rest) {
            let indent = self.place(source).unwrap_or(0);
            self.blocks.push(Block::Rule {
                indent,
                label: info.to_string(),
            });
            self.fence = Some(Fence {
                mark,
                length,
                source,
                indent,
            });
        } else if let Some((level, text)) = heading(rest) {
            self.list.clear();
            self.blocks.push(Block::Text {
                lead: Line::new(),
                hang: Line::new(),
                body: inline(text, heading_style(level)),
            });
        } else if is_rule(rest) {
            self.list.clear();
            self.blocks.push(Block::Rule {
                indent: 0,
                label: String::new(),
            });
        } else if rest.starts_with('>') {
            self.list.clear();
            self.blocks.push(quote(rest));
        } else if let Some((marker, text)) = item(rest) {
            while self.list.last().is_some_and(|top| source < top.source) {
                self.list.pop();
            }
            // Two columns further in than the item above nests under it.
            let at = match self.list.last() {
                Some(top) if source >= top.source + 2 => top.text,
                Some(top) => {
                    let at = top.marker;
                    self.list.pop();
                    at
                }
                None => 0,
            };
            let text_at = at + marker.width() + 1;
            self.list.push(Level {
                source,
                marker: at,
                text: text_at,
            });
            self.blocks.push(Block::Text {
                lead: vec![span(format!("{}{marker} ", " ".repeat(at)))],
                hang: vec![span(" ".repeat(text_at))],
                body: inline(text, Style::default()),
            });
        } else {
            // Outside a list, a line keeps the indentation it was written
            // with.
            let indent = self.place(source).unwrap_or(source);
            self.paragraph(indent, rest);
        }
    }

    /// Whether the line still being written is not to be shown yet,
    /// because what it has so far may be the start of something that
    /// would be shown otherwise, or not at all.
    fn holds(&self, last: &str) -> bool {
        let rest = last.trim();
        match &self.fence {
            Some(fence) => rest.chars().all(|c| c == fence.mark),
            None => {
                rest.starts_with('|')
                    || rest.starts_with("```")
                    || rest.starts_with("~~~")
                    || rest.chars().all(|c| "#>-*+_=`~ ".contains(c))
            }
        }
    }

    /// Ends the table before a line that is not a row of it: the table
    /// becomes a block, and a line that never became one becomes text.
    fn settle(&mut self) {
        match self.table.take() {
            Some(Table {
                indent,
                aligns: Some(aligns),
                rows,
                ..
            }) => self.blocks.push(Block::Table {
                indent,
                aligns,
                rows,
            }),
            Some(table) => self.paragraph(table.indent, &table.head),
            None => {}
        }
    }

    /// Takes a line that starts with `|`: a table's header, the row of
    /// dashes under it, or a row.
    fn table_line(&mut self, source: usize, rest: &str) {
        match &mut self.table {
            Some(Table {
                aligns: Some(_),
                rows,
                ..
            }) => rows.push(cells(rest, Style::default())),
            Some(table) => match delimiter(rest) {
                Some(aligns) => {
                    table.aligns = Some(aligns);
                    table.rows.push(cells(&table.head, bold()));
                }
                None => {
                    self.settle();
                    self.table_line(source, rest);
                }
            },
            None => {
                self.table = Some(Table {
                    indent: self.place(source).unwrap_or(0),
                    head: rest.to_string(),
                    aligns: None,
                    rows: Vec::new(),
                });
            }
        }
    }

    fn paragraph(&mut self, indent: usize, text: &str) {
        let indent = vec![span(" ".repeat(indent))];
        self.blocks.push(Block::Text {
            lead: indent.clone(),
            hang: indent,
            body: inline(text, Style::default()),
        });
    }

    /// Where a line that is not a list item is shown, when it is indented
    /// under one: under that item's text. A line further out ends the
    /// items it is not under.
    fn place(&mut self, source: usize) -> Option<usize> {
        while self.list.last().is_some_and(|top| source < top.source + 2) {
            self.list.pop();
        }
        self.list.last().map(|top| top.text)
    }
}

/// The fence a line opens a code block with, if it does: its character,
/// how many of it, and what the line says after them.
fn fence(rest: &str) -> Option<(char, usize, &str)> {
    let mark = rest.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let length = rest.chars().take_while(|&c| c == mark).count();
    let info = rest[length..].trim();
    (length >= 3 && !(mark == '`' && info.contains('`'))).then_some((mark, length, info))
}

/// A heading's level and its text, if the line is one.
fn heading(rest: &str) -> Option<(usize, &str)> {
    let level = rest.bytes().take_while(|&b| b == b'#').count();
    let text = rest[level..].strip_prefix(' ')?.trim();
    // Hashes after the text close the heading only when set apart from it.
    let open = text.trim_end_matches('#');
    let text = if open.is_empty() || open.ends_with(' ') {
        open.trim_end()
    } else {
        text
    };
    ((1..=6).contains(&level) && !text.is_empty()).then_some((level, text))
}

/// Headings differ by weight: the first level is bold and underlined, the
/// second bold, and the rest underlined.
fn heading_style(level: usize) -> Style {
    match level {
        1 => bold().add_modifier(Modifier::UNDERLINED),
        2 => bold(),
        _ => Style::default().add_modifier(Modifier::UNDERLINED),
    }
}

/// Whether the line is a horizontal rule: three or more of `-`, `*` or
/// `_`, and nothing else but spaces.
fn is_rule(rest: &str) -> bool {
    let mut marks = rest.chars().filter(|&c| c != ' ');
    let Some(mark) = marks.next().filter(|c| matches!(c, '-' | '*' | '_')) else {
        return false;
    };
    let mut count = 1;
    for c in marks {
        if c != mark {
            return false;
        }
        count += 1;
    }
    count >= 3
}

/// A quoted line, behind a bar for each `>` it starts with.
fn quote(rest: &str) -> Block {
    let mut depth = 0;
    let mut inner = rest;
    while let Some(after) = inner.trim_start_matches(' ').strip_prefix('>') {
        depth += 1;
        inner = after.strip_prefix(' ').unwrap_or(after);
    }
    let bar = dim("│ ".repeat(depth));
    let text = inner.trim_start_matches(' ');
    let indent = inner.len() - text.len();
    if let Some((level, text)) = heading(text) {
        Block::Text {
            lead: vec![bar.clone()],
            hang: vec![bar],
            body: inline(text, heading_style(level)),
        }
    } else if let Some((marker, text)) = item(text) {
        let hang = indent + marker.width() + 1;
        Block::Text {
            lead: vec![
                bar.clone(),
                span(format!("{}{marker} ", " ".repeat(indent))),
            ],
            hang: vec![bar, span(" ".repeat(hang))],
            body: inline(text, Style::default()),
        }
    } else {
        Block::Text {
            lead: vec![bar.clone()],
            hang: vec![bar],
            body: inline(inner, Style::default()),
        }
    }
}

/// A list item's marker as it is shown, and its text, if the line is one:
/// a bullet for `-`, `*` and `+`, and a number as it was written.
fn item(rest: &str) -> Option<(String, &str)> {
    let end = if rest.starts_with(['-', '*', '+']) {
        1
    } else {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if !(1..=9).contains(&digits) || !matches!(rest.as_bytes().get(digits), Some(b'.' | b')')) {
            return None;
        }
        digits + 1
    };
    let text = &rest[end..];
    if !text.is_empty() && !text.starts_with(' ') {
        return None;
    }
    let marker = if end == 1 { "•" } else { &rest[..end] };
    Some((marker.to_string(), text.trim_start_matches(' ')))
}

/// The cells of a table's row, which starts with `|`. A `\|` is a `|` in
/// a cell.
fn cells(rest: &str, style: Style) -> Vec<Line> {
    split_cells(rest)
        .iter()
        .map(|cell| inline(cell, style))
        .collect()
}

fn split_cells(rest: &str) -> Vec<String> {
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut chars = rest.chars().peekable();
    chars.next();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                chars.next();
                cell.push('|');
            }
            '|' => cells.push(std::mem::take(&mut cell).trim().to_string()),
            c => cell.push(c),
        }
    }
    if !cell.trim().is_empty() {
        cells.push(cell.trim().to_string());
    }
    cells
}

/// Where each column puts its text, if the line is the row of dashes
/// under a table's header.
fn delimiter(rest: &str) -> Option<Vec<Align>> {
    let cells = split_cells(rest);
    if cells.is_empty() {
        return None;
    }
    cells
        .iter()
        .map(|cell| {
            let dashes = cell.trim_start_matches(':').trim_end_matches(':');
            if dashes.is_empty() || !dashes.chars().all(|c| c == '-') {
                return None;
            }
            Some(match (cell.starts_with(':'), cell.ends_with(':')) {
                (true, true) => Align::Center,
                (false, true) => Align::Right,
                _ => Align::Left,
            })
        })
        .collect()
}

/// A line's text with its inline Markdown as styles on `base`: bold,
/// italic, code, and links. A marker that nothing closes is text.
fn inline(text: &str, base: Style) -> Line {
    let mut pieces = pieces(text, base);
    emphasize(&mut pieces);
    let mut line: Line = Vec::new();
    for piece in pieces {
        let (text, style) = match piece {
            Piece::Text(text, style) => (text, style),
            Piece::Mark {
                mark, count, style, ..
            } => (mark.to_string().repeat(count), style),
        };
        if text.is_empty() {
            continue;
        }
        match line.last_mut() {
            Some(last) if last.style == style => last.content.to_mut().push_str(&text),
            _ => line.push(Span::styled(text, style)),
        }
    }
    line
}

/// A part of a line: text, or a run of `*` or `_` that may open or close
/// emphasis.
enum Piece {
    Text(String, Style),
    Mark {
        mark: char,
        count: usize,
        open: bool,
        close: bool,
        style: Style,
    },
}

/// Splits a line into text and emphasis marks, with code spans, links
/// and escapes already taken.
fn pieces(text: &str, base: Style) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let mut plain = String::new();
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        let rest = &text[at..];
        let taken = match c {
            '\\' => rest[1..]
                .chars()
                .next()
                .filter(char::is_ascii_punctuation)
                .map(|next| {
                    plain.push(next);
                    1 + next.len_utf8()
                }),
            '`' => code_span(rest).map(|(code, length)| {
                flush(&mut plain, &mut pieces, base);
                pieces.push(Piece::Text(code.to_string(), code_style(base)));
                length
            }),
            '*' | '_' => {
                let count = rest.chars().take_while(|&next| next == c).count();
                let before = text[..at].chars().next_back();
                let after = rest[count..].chars().next();
                let (open, close) = flanking(c, before, after);
                flush(&mut plain, &mut pieces, base);
                pieces.push(Piece::Mark {
                    mark: c,
                    count,
                    open,
                    close,
                    style: base,
                });
                Some(count)
            }
            '!' | '[' => {
                let image = usize::from(c == '!');
                link(&rest[image..]).map(|(label, url, length)| {
                    flush(&mut plain, &mut pieces, base);
                    let label = inline(label, base.add_modifier(Modifier::UNDERLINED));
                    let same = label.iter().map(|span| &*span.content).collect::<String>() == url;
                    pieces.extend(
                        label
                            .into_iter()
                            .map(|span| Piece::Text(span.content.into_owned(), span.style)),
                    );
                    if !same {
                        let url = format!(" ({url})");
                        pieces.push(Piece::Text(url, base.fg(Color::DarkGray)));
                    }
                    image + length
                })
            }
            '<' => autolink(rest).map(|url| {
                flush(&mut plain, &mut pieces, base);
                let style = base.add_modifier(Modifier::UNDERLINED);
                pieces.push(Piece::Text(url.to_string(), style));
                url.len() + 2
            }),
            _ => None,
        };
        at += taken.unwrap_or_else(|| {
            plain.push(c);
            c.len_utf8()
        });
    }
    flush(&mut plain, &mut pieces, base);
    pieces
}

fn flush(plain: &mut String, pieces: &mut Vec<Piece>, style: Style) {
    if !plain.is_empty() {
        pieces.push(Piece::Text(std::mem::take(plain), style));
    }
}

/// The code between backticks at the start of `rest`, and how much of
/// `rest` the span takes, if as many backticks close it as open it.
fn code_span(rest: &str) -> Option<(&str, usize)> {
    let ticks = rest.chars().take_while(|&c| c == '`').count();
    let mut at = ticks;
    loop {
        let start = at + rest[at..].find('`')?;
        let run = rest[start..].chars().take_while(|&c| c == '`').count();
        if run == ticks {
            let code = &rest[ticks..start];
            // A space on each side sets apart code that starts or ends
            // with a backtick.
            let inner = code
                .strip_prefix(' ')
                .and_then(|code| code.strip_suffix(' '))
                .filter(|code| !code.trim().is_empty());
            return Some((inner.unwrap_or(code), start + run));
        }
        at = start + run;
    }
}

/// Whether a run of `*` or `_` between two characters may open emphasis
/// and may close it. A `_` inside a word does neither.
fn flanking(mark: char, before: Option<char>, after: Option<char>) -> (bool, bool) {
    let space = |c: Option<char>| c.is_none_or(char::is_whitespace);
    let punctuation =
        |c: Option<char>| c.is_some_and(|c| !c.is_alphanumeric() && !c.is_whitespace());
    let left = !space(after) && (!punctuation(after) || space(before) || punctuation(before));
    let right = !space(before) && (!punctuation(before) || space(after) || punctuation(after));
    if mark == '*' {
        (left, right)
    } else {
        (
            left && (!right || punctuation(before)),
            right && (!left || punctuation(after)),
        )
    }
}

/// The label and address of a link at the start of `rest`, as in
/// `[label](address)`, and how much of `rest` it takes.
fn link(rest: &str) -> Option<(&str, &str, usize)> {
    let label_end = closing(rest, '[', ']')?;
    let target = &rest[label_end + 1..];
    let target_end = closing(target, '(', ')')?;
    // A title after the address is shown with it.
    let url = target[1..target_end].trim();
    (!url.is_empty()).then_some((&rest[1..label_end], url, label_end + 1 + target_end + 1))
}

/// Where the bracket that `text` starts with is closed.
fn closing(text: &str, open: char, close: char) -> Option<usize> {
    if !text.starts_with(open) {
        return None;
    }
    let mut depth = 0;
    let mut escaped = false;
    for (at, c) in text.char_indices() {
        if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return Some(at);
            }
        }
    }
    None
}

/// The address in `<address>` at the start of `rest`.
fn autolink(rest: &str) -> Option<&str> {
    let end = rest.find('>')?;
    let url = &rest[1..end];
    let known = ["http://", "https://", "mailto:"];
    (known.iter().any(|scheme| url.starts_with(scheme)) && !url.contains(' ')).then_some(url)
}

/// Pairs the marks that open emphasis with the ones that close it, and
/// styles what is between them: bold for two of a mark, italic for one.
/// What is left of a mark stays as text.
fn emphasize(pieces: &mut [Piece]) {
    let mut closer = 0;
    while closer < pieces.len() {
        let Piece::Mark {
            mark,
            count,
            open: reopens,
            close: true,
            ..
        } = pieces[closer]
        else {
            closer += 1;
            continue;
        };
        let opener = (0..closer).rev().find(|&at| {
            matches!(pieces[at], Piece::Mark { mark: other, count: opens, open: true, close, .. }
                if other == mark
                    && opens > 0
                    // A mark that could do either pairs with another only
                    // when their lengths do not add up to a multiple of
                    // three, as in `*a**b*`.
                    && !((close || reopens)
                        && (opens + count) % 3 == 0
                        && (opens % 3 != 0 || count % 3 != 0)))
        });
        let Some(opener) = opener.filter(|_| count > 0) else {
            closer += 1;
            continue;
        };
        let Piece::Mark { count: opens, .. } = pieces[opener] else {
            unreachable!("an opener is a mark");
        };
        let used = if opens >= 2 && count >= 2 { 2 } else { 1 };
        let modifier = if used == 2 {
            Modifier::BOLD
        } else {
            Modifier::ITALIC
        };
        for piece in &mut pieces[opener + 1..closer] {
            match piece {
                Piece::Text(_, style) => *style = style.add_modifier(modifier),
                // A mark between the two has nothing left to pair with.
                Piece::Mark {
                    style, open, close, ..
                } => {
                    *style = style.add_modifier(modifier);
                    *open = false;
                    *close = false;
                }
            }
        }
        for at in [opener, closer] {
            if let Piece::Mark { count, .. } = &mut pieces[at] {
                *count -= used;
            }
        }
    }
}

/// Wraps a line into lines at most `width` wide.
fn wrap(line: &Line, width: usize) -> Vec<Line> {
    screen::wrap_indented(line, width.max(1), 0)
        .into_iter()
        .map(|row| row.line)
        .collect()
}

/// A row of text behind `indent` columns of padding.
fn row(line: Line, indent: usize) -> TextRow {
    TextRow {
        line,
        wrapped: false,
        indent,
        ornament: false,
    }
}

fn bold() -> Style {
    Style::default().add_modifier(Modifier::BOLD)
}

/// Inline code is bold: the look has no colour to set it apart with.
fn code_style(base: Style) -> Style {
    base.add_modifier(Modifier::BOLD)
}

fn dim(text: impl Into<String>) -> Span<'static> {
    Span::styled(text.into(), Style::default().fg(Color::DarkGray))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// The text of each row a reply is shown in, when it is done.
    fn render(text: &str, width: usize) -> Vec<String> {
        rows(&parse(text, true).0, width)
    }

    fn rows(blocks: &[Block], width: usize) -> Vec<String> {
        blocks
            .iter()
            .flat_map(|block| layout(block, width))
            .map(|row| row.line.iter().map(|span| &*span.content).collect())
            .collect()
    }

    /// The modifiers a word of a reply is shown with.
    fn modifiers(text: &str, word: &str) -> Modifier {
        parse(text, true)
            .0
            .iter()
            .flat_map(|block| layout(block, 80))
            .flat_map(|row| row.line)
            .find(|span| span.content.contains(word))
            .unwrap_or_else(|| panic!("{word} is not shown"))
            .style
            .add_modifier
    }

    /// Pieces of Markdown, whole and broken, to make replies of.
    fn reply() -> impl Strategy<Value = String> {
        let pieces = prop::sample::select(vec![
            "word",
            "two words",
            " ",
            "  ",
            "\n",
            "\n\n",
            "# ",
            "## ",
            "#",
            "- ",
            "* ",
            "+ ",
            "1. ",
            "12) ",
            "> ",
            ">",
            "**",
            "*",
            "_",
            "__",
            "`",
            "``",
            "```",
            "```rust",
            "~~~",
            "---",
            "***",
            "| a | b |",
            "|---|---|",
            "| :-: | --: |",
            "|",
            "| wide cell here | c |",
            "[label](http://host/path)",
            "[",
            "](",
            ")",
            "![alt](pic.png)",
            "<https://host>",
            "<",
            "\\*",
            "\\",
            "snake_case_name",
            "a*b",
            "x",
        ]);
        prop::collection::vec(pieces, 0..40).prop_map(|pieces| pieces.concat())
    }

    fn letters(text: &str) -> String {
        text.chars().filter(|c| c.is_alphanumeric()).collect()
    }

    proptest! {
        #[test]
        fn a_reply_streamed_ends_as_the_reply_rendered_whole(text in reply()) {
            let whole = parse(&text, true).0;
            let mut before = 0;
            for (end, _) in text.char_indices() {
                let (blocks, finished) = parse(&text[..end], false);
                prop_assert!(finished >= before, "a finished block was taken back");
                prop_assert_eq!(&blocks[..finished], &whole[..finished], "after {:?}", &text[..end]);
                before = finished;
            }
        }

        #[test]
        fn no_text_is_lost_and_every_row_fits(text in reply(), width in 8usize..120) {
            prop_assert_eq!(letters(&render(&text, 10_000).concat()), letters(&text));
            for row in render(&text, width) {
                prop_assert!(row.width() <= width, "{row:?} is wider than {width}");
            }
        }
    }

    #[test]
    fn inline_markers_are_styles_not_text() {
        let text = "some **bold** and *slanted* words, `code_here` and snake_case";
        assert_eq!(
            render(text, 80),
            ["some bold and slanted words, code_here and snake_case"]
        );
        assert!(modifiers(text, "bold").contains(Modifier::BOLD));
        assert!(modifiers(text, "slanted").contains(Modifier::ITALIC));
        assert!(modifiers(text, "some").is_empty());
        assert!(modifiers(text, "snake_case").is_empty());
    }

    #[test]
    fn a_marker_that_never_closes_shows_as_it_was_written() {
        assert_eq!(render("an **unclosed bold", 80), ["an **unclosed bold"]);
        assert_eq!(
            render("a `tick and 2 * 3 * 4", 80),
            ["a `tick and 2 * 3 * 4"]
        );
        // The code of a fence that never closes is still shown.
        let rows = render("```sh\necho hi", 80);
        assert!(rows.iter().any(|row| row.trim() == "echo hi"), "{rows:?}");
    }

    #[test]
    fn a_link_shows_its_text_and_its_address() {
        let rows = render("see [the docs](https://example.com/docs) first", 80);
        assert!(rows[0].contains("the docs") && rows[0].contains("https://example.com/docs"));
        assert!(!rows[0].contains('['));
    }

    #[test]
    fn a_table_is_held_back_until_it_is_complete() {
        let mut text = String::from("Results:\n");
        for line in [
            "| name | value |\n",
            "|---|---|\n",
            "| alpha | 1 |\n",
            "| be",
        ] {
            text.push_str(line);
            let (blocks, finished) = parse(&text, false);
            assert_eq!(blocks.len(), finished);
            assert_eq!(rows(&blocks, 80), ["Results:"], "after {line:?}");
        }
        text.push_str("ta | 22222 |\n\nDone");
        let (blocks, finished) = parse(&text, false);
        let shown = rows(&blocks[..finished], 80);
        // Each row's second cell starts in the same column.
        let column =
            |row: &str, cell: &str| shown.iter().find(|r| r.contains(row)).unwrap().find(cell);
        assert_eq!(column("name", "value"), column("alpha", "1"));
        assert_eq!(column("name", "value"), column("beta", "22222"));
        assert!(!shown.concat().contains('|'));
    }

    #[test]
    fn a_line_with_a_bar_that_is_no_table_is_text() {
        assert_eq!(render("| not a table\nnext", 80), ["| not a table", "next"]);
    }

    #[test]
    fn a_table_wider_than_the_terminal_wraps_its_cells() {
        let text = "| option | what it does |\n|---|---|\n\
                    | --verbose | shows the thinking and expands new tool entries |\n\
                    | -q | quiet |";
        let rows = render(text, 30);
        assert!(rows.iter().all(|row| row.width() <= 30), "{rows:?}");
        let words = |text: &str| -> Vec<String> {
            let mut words: Vec<_> = text.split_whitespace().map(str::to_string).collect();
            words.sort();
            words
        };
        let shown: String = rows.iter().map(|row| row.replace('─', " ") + " ").collect();
        assert_eq!(
            words(&shown),
            words(&text.replace(['|', '\n'], " ").replace("---", ""))
        );
    }

    #[test]
    fn a_list_wraps_under_its_items_text_at_each_level() {
        let text = "- first item that is long enough to wrap\n  - nested item that also wraps around\n10. tenth item wraps here too";
        let rows = render(text, 20);
        let column = |word: &str| {
            let row = rows.iter().find(|row| row.contains(word)).unwrap();
            row[..row.find(word).unwrap()].width()
        };
        let mut under = 0;
        for row in &rows {
            match ["first", "nested", "tenth"]
                .iter()
                .find(|word| row.contains(**word))
            {
                Some(word) => under = column(word),
                None => assert_eq!(row.len() - row.trim_start().len(), under, "{rows:?}"),
            }
        }
        assert!(column("nested") > column("first"), "{rows:?}");
        assert!(rows.len() > 3, "{rows:?}");
    }

    #[test]
    fn code_keeps_its_lines_and_its_spaces_at_any_width() {
        let code = "fn main() {\n    let x  =  1; // two spaces\n\n    println!(\"{x}\");\n}";
        let text = format!("Before **x**\n```rust\n{code}\n```\nafter");
        for width in [80, 16] {
            let (blocks, _) = parse(&text, true);
            let mut shown = String::new();
            for block in blocks
                .iter()
                .filter(|block| matches!(block, Block::Code { .. }))
            {
                for row in layout(block, width) {
                    if !row.wrapped && !shown.is_empty() {
                        shown.push('\n');
                    }
                    let text: String = row.line.iter().map(|span| &*span.content).collect();
                    shown.push_str(&text[row.indent..]);
                }
            }
            assert_eq!(shown, code, "at {width} columns");
        }
        assert!(!render(&text, 80).concat().contains("```"));
    }

    #[test]
    fn a_fence_is_not_shown_while_it_is_being_written() {
        for partial in [
            "`",
            "``",
            "```",
            "```py",
            "text\n```py\nx = 1\n`",
            "text\n```py\nx = 1\n```",
        ] {
            let (blocks, _) = parse(partial, false);
            assert!(!rows(&blocks, 80).concat().contains('`'), "{partial:?}");
        }
    }
}
