//! A fullscreen conversation with scrollable history and an input area
//! anchored to the bottom of the terminal.

use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs::File,
    io::{self, Write},
    mem,
    ops::Range,
    panic,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use base64::{Engine, engine::general_purpose::STANDARD};
use crossterm::{
    cursor::Show,
    event::{
        DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
        KeyboardEnhancementFlags, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
    },
    execute, queue,
    terminal::{
        self, BeginSynchronizedUpdate, EndSynchronizedUpdate, EnterAlternateScreen,
        LeaveAlternateScreen,
    },
};
use dwim::sys;
use ratatui::{
    Terminal,
    backend::{Backend, CrosstermBackend},
    layout::{Position, Rect},
    style::{Style, Stylize},
    text::{Line as TextLine, Span},
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// A line of styled text.
pub type Line = Vec<Span<'static>>;

/// Display width of a line.
pub fn width(line: &Line) -> usize {
    line.iter().map(Span::width).sum()
}

/// Cuts a line down to at most `columns` wide.
pub fn truncate(line: &Line, columns: usize) -> Line {
    let mut left = columns;
    let mut truncated = Line::new();
    for span in line {
        let mut text = String::new();
        for c in span.content.chars() {
            let char_width = c.width().unwrap_or(0);
            if char_width > left {
                left = 0;
                break;
            }
            text.push(c);
            left -= char_width;
        }
        truncated.push(Span::styled(text, span.style));
        if left == 0 {
            break;
        }
    }
    truncated
}

/// `text` cut down to at most `columns` wide, with an ellipsis for what
/// is cut.
pub fn fit(text: &str, columns: usize) -> String {
    if text.width() <= columns {
        return text.to_string();
    }
    let mut left = columns.saturating_sub(1);
    let mut fitted = String::new();
    for c in text.chars() {
        let width = c.width().unwrap_or(0);
        if width > left {
            break;
        }
        fitted.push(c);
        left -= width;
    }
    fitted.truncate(fitted.trim_end().len());
    fitted.push('…');
    fitted
}

/// A row of a box `columns` wide: `content` between its sides, padded or
/// cut to fit.
pub fn boxed(content: Line, columns: usize) -> Line {
    let inner = columns.saturating_sub(4);
    let content = truncate(&content, inner);
    let pad = inner - width(&content);
    let mut line = vec![span("│ ").dark_gray()];
    line.extend(content);
    line.push(span(" ".repeat(pad)));
    line.push(span(" │").dark_gray());
    line
}

/// A styled piece of text.
pub fn span(text: impl Into<String>) -> Span<'static> {
    Span::raw(text.into())
}

/// A fullscreen conversation and a fixed input area.
pub struct Screen {
    renderer: Renderer<CrosstermBackend<Output>>,
    output: File,
    bytes: Rc<RefCell<Vec<u8>>>,
    _modes: Modes,
}

impl Screen {
    pub fn new() -> io::Result<Self> {
        let mut output = sys::terminal::unbuffered(&io::stdout())?;
        let modes = Modes::new(&mut output)?;
        let bytes = Rc::new(RefCell::new(Vec::new()));
        let renderer = Renderer::new(CrosstermBackend::new(Output(bytes.clone())))?;
        Ok(Self {
            renderer,
            output,
            bytes,
            _modes: modes,
        })
    }

    /// Terminal size, in columns and rows.
    pub fn size(&self) -> (usize, usize) {
        let (columns, rows) = terminal::size().unwrap_or((80, 24));
        (columns.max(1) as usize, rows.max(1) as usize)
    }

    /// Scrolls the conversation by rows, with negative values moving up.
    pub fn scroll(&mut self, rows: isize) {
        self.renderer.history.scroll(rows);
    }

    pub fn page(&mut self, down: bool) {
        let rows = self.renderer.history.height.saturating_sub(1).max(1) as isize;
        self.scroll(if down { rows } else { -rows });
    }

    pub fn oldest(&mut self) {
        self.renderer.history.top = Some(0);
    }

    pub fn follow(&mut self) {
        self.renderer.history.top = None;
    }

    pub fn scrolling(&self) -> bool {
        let history = &self.renderer.history;
        history.top.is_some() && history.visible_top < history.total.saturating_sub(history.height)
    }

    /// Adds a tool after the pending conversation lines.
    pub fn tool(&mut self, lines: &[Line], title: Line, expanded: bool) -> usize {
        let columns = self.size().0;
        let history = &mut self.renderer.history;
        history.append(lines, columns);
        let id = history.lines.len();
        history.append(&[title], columns);
        history.tools.insert(
            id,
            Fold {
                expanded,
                running: true,
                ..Fold::default()
            },
        );
        history.invalidate(id);
        id
    }

    /// Finishes a tool and makes its retained output available to unfold.
    pub fn finish_tool(&mut self, id: usize, title: Line, preview: Vec<Line>, output: Vec<Line>) {
        self.update_tool(id, title, preview, output);
        if let Some(tool) = self.renderer.history.tools.get_mut(&id) {
            tool.running = false;
        }
    }

    /// Replaces a tool's summary, short preview, and retained output.
    pub fn update_tool(&mut self, id: usize, title: Line, preview: Vec<Line>, output: Vec<Line>) {
        let history = &mut self.renderer.history;
        if let Some(tool) = history.tools.get_mut(&id) {
            history.lines[id] = title;
            tool.preview = preview;
            tool.output = output;
            history.invalidate(id);
        }
    }

    /// Starts selecting conversation text at a terminal row and column.
    pub fn press(&mut self, row: usize, column: usize) {
        let history = &mut self.renderer.history;
        history.selection = (row < history.height).then(|| {
            let at = (history.visible_top + row, column);
            Selection {
                anchor: at,
                head: at,
            }
        });
    }

    /// Extends the selection to a terminal row and column, scrolling when
    /// the mouse is dragged to the top row or below the conversation.
    pub fn drag(&mut self, row: usize, column: usize) {
        let history = &mut self.renderer.history;
        if history.selection.is_none() || history.height == 0 {
            return;
        }
        if row == 0 {
            history.scroll(-1);
        } else if row >= history.height {
            history.scroll(1);
        }
        let bottom = history.total.saturating_sub(history.height);
        let top = history.top.unwrap_or(bottom).min(bottom);
        let at = (top + row.min(history.height - 1), column);
        if let Some(selection) = &mut history.selection {
            selection.head = at;
        }
    }

    /// Ends a press: one that did not move clicks the row it is on, and a
    /// drag copies the text it selected to the clipboard, and keeps it
    /// highlighted until the next key or click.
    pub fn release(&mut self, row: usize) {
        let history = &mut self.renderer.history;
        match history.selection.take() {
            Some(selection) if selection.anchor != selection.head => {
                let text = history.selected_text(&selection);
                history.selection = Some(selection);
                if !text.is_empty() {
                    self.copy(&text);
                }
            }
            _ => self.click_tool(row),
        }
    }

    /// Whether text selected with the mouse is highlighted.
    pub fn has_selection(&self) -> bool {
        self.renderer.history.selection.is_some()
    }

    pub fn clear_selection(&mut self) {
        self.renderer.history.selection = None;
    }

    /// Puts `text` on the clipboard: through the terminal, with OSC 52,
    /// which also reaches a local clipboard over SSH, and through the
    /// system's clipboard command, for terminals without OSC 52.
    fn copy(&mut self, text: &str) {
        let osc = format!("\x1b]52;c;{}\x07", STANDARD.encode(text));
        let _ = self.output.write_all(osc.as_bytes());
        let _ = sys::clipboard::copy(text);
    }

    /// Expands or folds the tool heading at a terminal row.
    pub fn click_tool(&mut self, row: usize) {
        let history = &mut self.renderer.history;
        history.selected = None;
        if row < history.height {
            let at = history.visible_top + row;
            if let Ok(id) = history.starts.binary_search(&at)
                && history.tools.contains_key(&id)
            {
                history.toggle(id);
            }
        }
    }

    pub fn tools_focused(&self) -> bool {
        self.renderer.history.selected.is_some()
    }

    pub fn leave_tools(&mut self) {
        self.renderer.history.selected = None;
    }

    /// Focuses the last visible tool, or the latest tool if none is in view.
    pub fn focus_tools(&mut self) {
        let history = &mut self.renderer.history;
        let id = history
            .tools
            .keys()
            .rev()
            .copied()
            .find(|&id| {
                let row = history.starts[id];
                (history.visible_top..history.visible_top + history.height).contains(&row)
            })
            .or_else(|| history.tools.keys().next_back().copied());
        if let Some(id) = id {
            history.select(id);
        }
    }

    pub fn step_tool(&mut self, down: bool) {
        let history = &mut self.renderer.history;
        if let Some(selected) = history.selected {
            let next = if down {
                history
                    .tools
                    .range(selected + 1..)
                    .next()
                    .map(|(&id, _)| id)
            } else {
                history
                    .tools
                    .range(..selected)
                    .next_back()
                    .map(|(&id, _)| id)
            };
            if let Some(id) = next {
                history.select(id);
            }
        }
    }

    pub fn toggle_tool(&mut self) {
        let history = &mut self.renderer.history;
        if let Some(id) = history.selected {
            history.toggle(id);
        }
    }

    /// Adds finished lines to history, shows the streaming reply after them,
    /// and draws the input area with its cursor at the given (row, column).
    pub fn draw(
        &mut self,
        lines: &[Line],
        streaming: &[Line],
        live: &[Line],
        cursor: (usize, usize),
    ) -> io::Result<()> {
        queue!(
            self.renderer.terminal.backend_mut(),
            BeginSynchronizedUpdate
        )?;
        let drawn = self.renderer.draw(lines, streaming, live, cursor);
        let ended = queue!(self.renderer.terminal.backend_mut(), EndSynchronizedUpdate);
        let mut bytes = self.bytes.borrow_mut();
        let flushed = self.output.write_all(&bytes);
        bytes.clear();
        drawn.and(ended).and(flushed)
    }
}

struct Renderer<B: Backend> {
    terminal: Terminal<B>,
    history: History,
}

impl<B: Backend> Renderer<B> {
    fn new(backend: B) -> Result<Self, B::Error> {
        Ok(Self {
            terminal: Terminal::new(backend)?,
            history: History::default(),
        })
    }

    fn draw(
        &mut self,
        lines: &[Line],
        streaming: &[Line],
        live: &[Line],
        cursor: (usize, usize),
    ) -> Result<(), B::Error> {
        let history = &mut self.history;
        self.terminal.draw(|frame| {
            let area = frame.area();
            let columns = area.width.max(1) as usize;
            history.append(lines, columns);
            history.streaming = streaming
                .iter()
                .flat_map(|line| wrap_line(line, columns))
                .collect();
            let height = live.len().min(area.height as usize);
            history.height = area.height as usize - height;
            history.total = history.rows.len() + history.streaming.len();
            let bottom = history.total.saturating_sub(history.height);
            let top = history.top.unwrap_or(bottom).min(bottom);
            history.visible_top = top;
            if history.top.is_some() {
                history.top = Some(top);
            }
            for (row, line) in history
                .rows
                .iter()
                .chain(&history.streaming)
                .skip(top)
                .take(history.height)
                .enumerate()
            {
                let selected = history
                    .selected
                    .is_some_and(|id| history.starts[id] == top + row);
                let line = TextLine::from(line.line.clone());
                frame.render_widget(
                    if selected { line.reversed() } else { line },
                    Rect::new(area.x, area.y + row as u16, area.width, 1),
                );
                if let Some(selection) = &history.selection
                    && let Some(columns) = selection.columns(top + row)
                {
                    let start = columns.start.min(area.width as usize) as u16;
                    let end = columns.end.min(area.width as usize) as u16;
                    frame.buffer_mut().set_style(
                        Rect::new(area.x + start, area.y + row as u16, end - start, 1),
                        Style::new().reversed(),
                    );
                }
            }
            // A picker or pasted draft can be taller than the terminal.
            let cut = live.len().saturating_sub(height).min(cursor.0);
            let y = area.y + history.height as u16;
            for (row, line) in live.iter().skip(cut).take(height).enumerate() {
                frame.render_widget(
                    TextLine::from(line.clone()),
                    Rect::new(area.x, y + row as u16, area.width, 1),
                );
            }
            if height > 0 && area.width > 0 && history.selected.is_none() {
                frame.set_cursor_position(Position::new(
                    area.x + cursor.1.min(columns - 1) as u16,
                    y + cursor.0.saturating_sub(cut).min(height - 1) as u16,
                ));
            }
        })?;
        Ok(())
    }
}

/// Finished output and its wrapped rows. Appending does not rewrap older
/// output, and scrolling back keeps the same position as new output arrives.
#[derive(Default)]
struct History {
    lines: Vec<Line>,
    rows: Vec<Row>,
    /// The streaming reply's rows, after the finished ones.
    streaming: Vec<Row>,
    starts: Vec<usize>,
    columns: usize,
    /// The first visible row, or None to follow the latest output.
    top: Option<usize>,
    height: usize,
    total: usize,
    tools: BTreeMap<usize, Fold>,
    dirty: Option<usize>,
    selected: Option<usize>,
    /// Text selected with the mouse, if any.
    selection: Option<Selection>,
    visible_top: usize,
}

impl History {
    fn invalidate(&mut self, id: usize) {
        self.dirty = Some(self.dirty.map_or(id, |before| before.min(id)));
    }

    fn toggle(&mut self, id: usize) {
        let tool = self.tools.get_mut(&id).expect("a tool heading");
        if tool.running {
            return;
        }
        tool.expanded = !tool.expanded;
        // Opening older output should not jump to the end of that output.
        self.top = Some(self.visible_top);
        self.invalidate(id);
    }

    fn select(&mut self, id: usize) {
        self.selected = Some(id);
        let row = self.starts[id];
        let top = self.visible_top;
        self.top = Some(if row < top || row >= top + self.height {
            row
        } else {
            top
        });
    }

    fn scroll(&mut self, rows: isize) {
        let bottom = self.total.saturating_sub(self.height);
        let top = self
            .top
            .unwrap_or(bottom)
            .saturating_add_signed(rows)
            .min(bottom);
        self.top = (top < bottom).then_some(top);
    }

    fn append(&mut self, lines: &[Line], columns: usize) {
        if columns != self.columns {
            self.dirty = Some(0);
        }
        if let Some(first) = self.dirty.take() {
            // The selection's rows move when older output is laid out again.
            self.selection = None;
            // Keep the same entry in view when tools fold or expand above
            // it, and the same part of a line when the terminal resizes.
            let anchor = self.top.and_then(|top| {
                let line = self
                    .starts
                    .partition_point(|&start| start <= top)
                    .checked_sub(1)?;
                Some((line, (top - self.starts[line]) * self.columns))
            });
            self.rows
                .truncate(self.starts.get(first).copied().unwrap_or(self.rows.len()));
            self.starts.truncate(first);
            for id in first..self.lines.len() {
                self.starts.push(self.rows.len());
                self.rows.extend(self.entry_rows(id, columns));
            }
            if let Some((line, column)) = anchor {
                let end = self
                    .starts
                    .get(line + 1)
                    .copied()
                    .unwrap_or(self.rows.len());
                self.top = Some((self.starts[line] + column / columns).min(end.saturating_sub(1)));
            }
            self.columns = columns;
        }
        for line in lines {
            self.starts.push(self.rows.len());
            self.rows.extend(wrap_line(line, columns));
        }
        self.lines.extend_from_slice(lines);
    }

    /// The text of the selected rows, with a line break between rows
    /// that were not wrapped from the same line, and no trailing spaces.
    fn selected_text(&self, selection: &Selection) -> String {
        let (start, end) = selection.ordered();
        let mut text = String::new();
        for at in start.0..=end.0 {
            let Some(row) = self
                .rows
                .get(at)
                .or_else(|| self.streaming.get(at - self.rows.len()))
            else {
                break;
            };
            if at > start.0 && !row.wrapped {
                text.truncate(text.trim_end_matches(' ').len());
                text.push('\n');
            }
            if let Some(columns) = selection.columns(at) {
                text.push_str(&cells(&row.line, columns));
            }
        }
        text.truncate(text.trim_end_matches(' ').len());
        text
    }

    fn entry_rows(&self, id: usize, columns: usize) -> Vec<Row> {
        let Some(tool) = self.tools.get(&id) else {
            return wrap_line(&self.lines[id], columns);
        };
        let marker = if tool.running {
            span("⋯ ").light_yellow()
        } else {
            span(if tool.expanded { "▾ " } else { "▸ " }).dark_gray()
        };
        let mut heading = vec![marker];
        heading.extend_from_slice(&self.lines[id]);
        if tool.expanded && !tool.running {
            let mut rows = wrap_line(&heading, columns);
            rows.extend(tool.output.iter().flat_map(|line| wrap_line(line, columns)));
            rows
        } else {
            let mut rows = vec![Row::new(truncate(&heading, columns))];
            rows.extend(
                tool.preview
                    .iter()
                    .map(|line| Row::new(truncate(line, columns))),
            );
            rows
        }
    }
}

/// A tool's output, with a short preview when its details are folded.
#[derive(Default)]
struct Fold {
    preview: Vec<Line>,
    output: Vec<Line>,
    expanded: bool,
    running: bool,
}

/// Text being selected with the mouse, from where the drag started to
/// where it is now, each a row of the conversation and a column.
struct Selection {
    anchor: (usize, usize),
    head: (usize, usize),
}

impl Selection {
    /// The selection's ends, the earlier first.
    fn ordered(&self) -> ((usize, usize), (usize, usize)) {
        if self.head < self.anchor {
            (self.head, self.anchor)
        } else {
            (self.anchor, self.head)
        }
    }

    /// The columns selected on a row of the conversation, if any: from
    /// the start on the first row to the end on the last, as a terminal
    /// selects.
    fn columns(&self, row: usize) -> Option<Range<usize>> {
        let (start, end) = self.ordered();
        if !(start.0..=end.0).contains(&row) {
            return None;
        }
        let from = if row == start.0 { start.1 } else { 0 };
        let to = if row == end.0 { end.1 + 1 } else { usize::MAX };
        Some(from..to)
    }
}

/// A row of the conversation as drawn, and whether it was wrapped from
/// the same line as the row before it.
#[derive(Clone)]
struct Row {
    line: Line,
    wrapped: bool,
}

impl Row {
    fn new(line: Line) -> Self {
        Self {
            line,
            wrapped: false,
        }
    }
}

/// Wraps finished output without losing its styles or splitting graphemes.
fn wrap_line(line: &Line, columns: usize) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut row = Line::new();
    let mut used = 0;
    for span in line {
        let mut text = String::new();
        for grapheme in span.styled_graphemes(Style::default()) {
            let width = grapheme.symbol.width();
            if used + width > columns && used > 0 {
                row.push(Span::styled(mem::take(&mut text), span.style));
                rows.push(Row {
                    line: mem::take(&mut row),
                    wrapped: !rows.is_empty(),
                });
                used = 0;
            }
            text.push_str(grapheme.symbol);
            used += width;
        }
        row.push(Span::styled(text, span.style));
    }
    rows.push(Row {
        line: row,
        wrapped: !rows.is_empty(),
    });
    rows
}

/// The text of a row in the given columns: each grapheme that starts in
/// them.
fn cells(line: &Line, columns: Range<usize>) -> String {
    let mut text = String::new();
    let mut column = 0;
    for span in line {
        for grapheme in span.styled_graphemes(Style::default()) {
            if columns.contains(&column) {
                text.push_str(grapheme.symbol);
            }
            column += grapheme.symbol.width();
        }
    }
    text
}

/// Buffers a complete Ratatui frame, including backend flushes. The screen
/// writes it once, so partial frames do not flicker on terminals without
/// synchronized updates.
struct Output(Rc<RefCell<Vec<u8>>>);

impl Write for Output {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Restores the original screen and input modes on exit or panic.
struct Modes {
    enhanced: bool,
    active: Arc<AtomicBool>,
}

impl Modes {
    fn new(output: &mut File) -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let mut modes = Self {
            enhanced: false,
            active: Arc::new(AtomicBool::new(true)),
        };
        execute!(
            output,
            EnterAlternateScreen,
            EnableBracketedPaste,
            EnableMouseCapture
        )?;
        // Lets Shift+Enter be told apart from Enter, where supported.
        if terminal::supports_keyboard_enhancement().unwrap_or(false) {
            execute!(
                output,
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            )?;
            modes.enhanced = true;
        }
        let active = modes.active.clone();
        let enhanced = modes.enhanced;
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            restore(&active, enhanced);
            previous(info);
        }));
        Ok(modes)
    }
}

impl Drop for Modes {
    fn drop(&mut self) {
        restore(&self.active, self.enhanced);
    }
}

fn restore(active: &AtomicBool, enhanced: bool) {
    if !active.swap(false, Ordering::Relaxed) {
        return;
    }
    let mut output = io::stdout();
    if enhanced {
        let _ = execute!(output, PopKeyboardEnhancementFlags);
    }
    let _ = execute!(
        output,
        EndSynchronizedUpdate,
        DisableMouseCapture,
        DisableBracketedPaste,
        Show,
        LeaveAlternateScreen
    );
    let _ = terminal::disable_raw_mode();
}

/// Wraps text into lines at most `width` columns wide, breaking between words
/// where possible.
///
/// Appending text only ever changes the last line, so the lines before it can
/// be printed while the text is still streaming in.
pub fn wrap(text: &str, width: usize) -> Vec<&str> {
    wrap_ranges(text, width)
        .into_iter()
        .map(|range| &text[range])
        .collect()
}

/// Wraps text like `wrap`, returning where in the text each line is.
fn wrap_ranges(text: &str, width: usize) -> Vec<Range<usize>> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut pos = 0;
    for paragraph in text.split('\n') {
        let mut start = pos;
        let mut line_width = 0;
        for word in words(paragraph) {
            let word_width = word.width();
            if line_width + word_width <= width {
                line_width += word_width;
            } else if word.starts_with(' ') {
                lines.push(start..pos);
                start = pos + word.len();
                line_width = 0;
            } else {
                if line_width > 0 {
                    lines.push(start..pos);
                    start = pos;
                    line_width = 0;
                }
                for (i, c) in word.char_indices() {
                    let char_width = c.width().unwrap_or(0);
                    if line_width + char_width > width && line_width > 0 {
                        lines.push(start..pos + i);
                        start = pos + i;
                        line_width = 0;
                    }
                    line_width += char_width;
                }
            }
            pos += word.len();
        }
        lines.push(start..pos);
        pos += 1;
    }
    for line in &mut lines {
        line.end = line.start + text[line.clone()].trim_end_matches(' ').len();
    }
    lines
}

/// Splits text into alternating runs of spaces and of everything else.
fn words(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        let space = rest.starts_with(' ');
        let end = rest
            .find(|c: char| (c == ' ') != space)
            .unwrap_or(rest.len());
        let (word, tail) = rest.split_at(end);
        rest = tail;
        (!word.is_empty()).then_some(word)
    })
}

/// Makes text safe to print: tabs become spaces, line endings become `\n`,
/// and other control characters, which would move the cursor, are dropped.
pub fn sanitize(text: &str) -> String {
    text.replace("\r\n", "\n")
        .chars()
        .filter_map(|c| match c {
            '\t' => Some(' '),
            '\r' => Some('\n'),
            c if c.is_control() && c != '\n' => None,
            c => Some(c),
        })
        .collect()
}

/// A line editor's text and cursor.
#[derive(Default)]
pub struct Input {
    text: String,
    /// Byte offset of the cursor.
    cursor: usize,
}

impl Input {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Replaces the text, with the cursor at the end.
    pub fn set(&mut self, text: String) {
        self.cursor = text.len();
        self.text = text;
    }

    /// Takes the text out, leaving the editor empty.
    pub fn take(&mut self) -> String {
        self.cursor = 0;
        mem::take(&mut self.text)
    }

    pub fn insert(&mut self, text: &str) {
        self.text.insert_str(self.cursor, text);
        self.cursor += text.len();
    }

    pub fn backspace(&mut self) {
        let start = self.prev(self.cursor);
        self.text.drain(start..self.cursor);
        self.cursor = start;
    }

    pub fn delete(&mut self) {
        let end = self.next(self.cursor);
        self.text.drain(self.cursor..end);
    }

    pub fn left(&mut self) {
        self.cursor = self.prev(self.cursor);
    }

    pub fn right(&mut self) {
        self.cursor = self.next(self.cursor);
    }

    /// Moves to the start of the current line.
    pub fn home(&mut self) {
        self.cursor = self.line_start();
    }

    /// Moves to the end of the current line.
    pub fn end(&mut self) {
        self.cursor = self.line_end();
    }

    /// Deletes from the start of the current line to the cursor.
    pub fn kill_to_start(&mut self) {
        let start = self.line_start();
        self.text.drain(start..self.cursor);
        self.cursor = start;
    }

    /// Deletes from the cursor to the end of the current line.
    pub fn kill_to_end(&mut self) {
        let end = self.line_end();
        self.text.drain(self.cursor..end);
    }

    /// Deletes the word before the cursor.
    pub fn delete_word(&mut self) {
        let before = &self.text[..self.cursor];
        let trimmed = before.trim_end_matches(' ');
        let start = trimmed.rfind([' ', '\n']).map_or(0, |i| i + 1);
        self.text.drain(start..self.cursor);
        self.cursor = start;
    }

    /// Lays the text out in lines at most `width` columns wide, returning
    /// them along with the cursor's row and column.
    pub fn layout(&self, width: usize) -> (Vec<&str>, (usize, usize)) {
        let lines = wrap_ranges(&self.text, width);
        // Spaces at the end of a line are dropped from it, but the cursor
        // still moves over them as they are typed, as far as the line is
        // wide.
        let row = lines
            .iter()
            .rposition(|line| line.start <= self.cursor)
            .unwrap_or(0);
        let line = &lines[row];
        let column = self.text[line.start..self.cursor].width().min(width);
        let lines = lines.into_iter().map(|line| &self.text[line]).collect();
        (lines, (row, column))
    }

    fn line_start(&self) -> usize {
        self.text[..self.cursor].rfind('\n').map_or(0, |i| i + 1)
    }

    fn line_end(&self) -> usize {
        self.text[self.cursor..]
            .find('\n')
            .map_or(self.text.len(), |i| self.cursor + i)
    }

    fn prev(&self, i: usize) -> usize {
        self.text[..i]
            .char_indices()
            .next_back()
            .map_or(0, |(i, _)| i)
    }

    fn next(&self, i: usize) -> usize {
        self.text[i..]
            .chars()
            .next()
            .map_or(i, |c| i + c.len_utf8())
    }
}

#[cfg(test)]
mod tests {
    use ratatui::{backend::TestBackend, buffer::Buffer};

    use super::*;

    #[test]
    fn scrolling_stays_put_while_output_arrives_and_can_resume_following() {
        let mut renderer = Renderer::new(TestBackend::new(20, 6)).unwrap();
        let lines: Vec<_> = (0..30)
            .map(|i| vec![span(format!("entry-{i:02}"))])
            .collect();
        let live = vec![vec![span("draft")], vec![span("footer")]];
        renderer.draw(&lines, &[], &live, (0, 3)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("entry-29"));

        renderer.history.scroll(-2);
        renderer.draw(&[], &[], &live, (0, 3)).unwrap();
        let before = buffer_text(renderer.terminal.backend().buffer());
        let added = vec![vec![span("entry-30")]];
        renderer
            .draw(&added, &[vec![span("streaming")]], &live, (0, 3))
            .unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
        assert_eq!(
            renderer.terminal.backend().cursor_position(),
            Position::new(3, 4)
        );

        renderer.history.scroll(isize::MAX);
        renderer
            .draw(&[], &[vec![span("streaming")]], &live, (0, 3))
            .unwrap();
        assert!(renderer.history.top.is_none());
        let after = buffer_text(renderer.terminal.backend().buffer());
        assert!(after.contains("entry-30"));
        assert!(after.contains("streaming"));
        renderer.terminal.backend().assert_scrollback_empty();
    }

    #[test]
    fn resize_keeps_the_reading_position_and_rewraps_finished_output() {
        let mut renderer = Renderer::new(TestBackend::new(8, 5)).unwrap();
        let lines = vec![
            vec![span("one")],
            vec![span("abcdefghijklmnop")],
            vec![span("tail-1")],
            vec![span("tail-2")],
            vec![span("tail-3")],
        ];
        renderer
            .draw(&lines, &[], &[vec![span("draft")]], (0, 2))
            .unwrap();
        renderer.history.top = Some(2);
        renderer.terminal.backend_mut().resize(4, 5);
        renderer
            .draw(&[], &[], &[vec![span("edit")]], (0, 2))
            .unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).starts_with("ijkl\n"));
        renderer.terminal.backend_mut().resize(8, 5);
        renderer
            .draw(&[], &[], &[vec![span("draft")]], (0, 2))
            .unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).starts_with("ijklmnop\n"));
    }

    #[test]
    fn resizing_the_input_keeps_history_and_removes_old_draft_rows() {
        let mut renderer = Renderer::new(TestBackend::new(20, 8)).unwrap();
        renderer
            .draw(&[vec![span("saved")]], &[], &[], (0, 0))
            .unwrap();
        for height in [2, 6, 3, 8, 1] {
            let live = vec![vec![span("draft")]; height];
            renderer.draw(&[], &[], &live, (height - 1, 3)).unwrap();
            let backend = renderer.terminal.backend();
            assert_eq!(
                buffer_text(backend.buffer()).matches("draft").count(),
                height
            );
            assert_eq!(backend.cursor_position(), Position::new(3, 7));
            backend.assert_scrollback_empty();
        }
        assert_eq!(renderer.history.lines.len(), 1);
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("saved"));
    }

    #[test]
    fn streaming_lines_are_replaced_and_committed_once() {
        let mut renderer = Renderer::new(TestBackend::new(20, 6)).unwrap();
        renderer
            .draw(&[], &[vec![span("partial")]], &[], (0, 0))
            .unwrap();
        renderer
            .draw(&[], &[vec![span("complete")]], &[], (0, 0))
            .unwrap();
        renderer
            .draw(
                &[vec![span("complete")]],
                &[vec![span("next")]],
                &[],
                (0, 0),
            )
            .unwrap();
        let text = buffer_text(renderer.terminal.backend().buffer());
        assert!(!text.contains("partial"));
        assert_eq!(text.matches("complete").count(), 1);
        assert_eq!(text.matches("next").count(), 1);
    }

    #[test]
    fn a_tool_folds_after_running_and_keeps_its_output_for_reopening() {
        let mut renderer = Renderer::new(TestBackend::new(30, 12)).unwrap();
        renderer
            .draw(&[vec![span("command")]], &[], &[], (0, 0))
            .unwrap();
        let output: Vec<_> = (0..40)
            .map(|i| vec![span(format!("result-{i:02}"))])
            .collect();
        renderer.history.tools.insert(
            0,
            Fold {
                preview: output[35..].to_vec(),
                output: output.clone(),
                expanded: false,
                running: true,
            },
        );
        renderer.history.invalidate(0);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(renderer.history.rows.len(), 6);
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("result-39"));

        // The running tail stays open even if its heading is clicked.
        renderer.history.toggle(0);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(renderer.history.rows.len(), 6);
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("result-39"));

        let tool = renderer.history.tools.get_mut(&0).unwrap();
        tool.preview.clear();
        tool.running = false;
        renderer.history.invalidate(0);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(renderer.history.rows.len(), 1);
        assert!(!buffer_text(renderer.terminal.backend().buffer()).contains("result-"));
        renderer.history.toggle(0);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("result-00"));
        renderer.history.scroll(isize::MAX);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("result-39"));
        renderer.history.toggle(0);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(renderer.history.tools[&0].output, output);
        assert_eq!(renderer.history.rows.len(), 1);
    }

    #[test]
    fn folding_above_the_view_preserves_the_entry_being_read() {
        let mut renderer = Renderer::new(TestBackend::new(30, 8)).unwrap();
        let lines: Vec<_> = (0..40)
            .map(|i| vec![span(format!("entry-{i:02}"))])
            .collect();
        renderer.draw(&lines, &[], &[], (0, 0)).unwrap();
        renderer.history.tools.insert(
            1,
            Fold {
                output: vec![vec![span("detail")]; 30],
                expanded: true,
                ..Fold::default()
            },
        );
        renderer.history.invalidate(1);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        renderer.history.scroll(-10);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        let before = buffer_text(renderer.terminal.backend().buffer());
        renderer.history.toggle(1);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
        renderer.history.toggle(1);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
    }

    #[test]
    fn a_drag_copies_wrapped_lines_whole_and_breaks_between_lines() {
        let mut renderer = Renderer::new(TestBackend::new(8, 6)).unwrap();
        let lines = vec![
            vec![span("one two")],
            vec![span("abcdefghijkl")],
            vec![span("end")],
        ];
        renderer.draw(&lines, &[], &[], (0, 0)).unwrap();
        // From "two" to "end", across "abcdefghijkl" wrapped in two rows.
        let selection = Selection {
            anchor: (3, 2),
            head: (0, 4),
        };
        assert_eq!(
            renderer.history.selected_text(&selection),
            "two\nabcdefghijkl\nend"
        );
        let partial = Selection {
            anchor: (1, 6),
            head: (2, 1),
        };
        assert_eq!(renderer.history.selected_text(&partial), "ghij");

        renderer.history.selection = Some(partial);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        let buffer = renderer.terminal.backend().buffer();
        let reversed = |x, y| {
            buffer[(x, y)]
                .modifier
                .contains(ratatui::style::Modifier::REVERSED)
        };
        assert!(!reversed(5, 1) && reversed(6, 1) && reversed(7, 1));
        assert!(reversed(0, 2) && reversed(1, 2) && !reversed(2, 2));
    }

    #[test]
    fn history_beyond_65535_rows_can_be_scrolled_to_the_start() {
        let mut renderer = Renderer::new(TestBackend::new(12, 4)).unwrap();
        let lines: Vec<_> = (0..70_000)
            .map(|i| vec![span(format!("entry-{i}"))])
            .collect();
        renderer.draw(&lines, &[], &[], (0, 0)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("entry-69999"));
        renderer.history.scroll(isize::MIN);
        renderer.draw(&[], &[], &[], (0, 0)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).starts_with("entry-0\n"));
    }

    #[test]
    fn wrapping_keeps_graphemes_and_styles() {
        let mut renderer = Renderer::new(TestBackend::new(4, 4)).unwrap();
        let line = vec![span("ab界").light_red(), span("e\u{301}xyz").bold()];
        renderer.draw(&[line], &[], &[], (0, 0)).unwrap();
        let buffer = renderer.terminal.backend().buffer();
        assert_eq!(buffer[(2, 0)].symbol(), "界");
        assert_eq!(buffer[(0, 1)].symbol(), "e\u{301}");
        assert_eq!(buffer[(2, 0)].fg, ratatui::style::Color::LightRed);
        assert!(
            buffer[(0, 1)]
                .modifier
                .contains(ratatui::style::Modifier::BOLD)
        );
    }

    #[test]
    fn a_tall_picker_keeps_its_selection_visible() {
        let mut renderer = Renderer::new(TestBackend::new(12, 3)).unwrap();
        let live: Vec<_> = (0..10).map(|i| vec![span(format!("row-{i}"))]).collect();
        for row in 0..10 {
            renderer.draw(&[], &[], &live, (row, 2)).unwrap();
            let backend = renderer.terminal.backend();
            let cursor = backend.cursor_position();
            assert!(cursor.y < 3);
            assert_eq!(backend.buffer()[(4, cursor.y)].symbol(), row.to_string());
        }
    }

    #[test]
    fn wrap_breaks_between_words() {
        assert_eq!(wrap("the quick brown fox", 10), ["the quick", "brown fox"]);
        assert_eq!(wrap("one\n\ntwo", 10), ["one", "", "two"]);
        assert_eq!(wrap("abcdefghij", 4), ["abcd", "efgh", "ij"]);
    }

    #[test]
    fn wrap_only_changes_last_line_when_appending() {
        let text = "`dwim` is a coding agent harness: a loop around a model that runs the tools \
                    it calls and feeds the results back. Supercalifragilisticexpialidocious   \
                    words    and\n\nparagraphs.";
        for width in 1..30 {
            let full = wrap(text, width);
            for end in (0..=text.len()).filter(|&end| text.is_char_boundary(end)) {
                let prefix = wrap(&text[..end], width);
                let stable = prefix.len() - 1;
                assert_eq!(
                    prefix[..stable],
                    full[..stable],
                    "width {width}, text {:?}",
                    &text[..end]
                );
            }
        }
    }

    #[test]
    fn layout_places_cursor() {
        let mut input = Input::default();
        input.set("abcdef".to_string());
        assert_eq!(input.layout(3), (vec!["abc", "def"], (1, 3)));
        input.left();
        assert_eq!(input.layout(3).1, (1, 2));
        input.set("hello world".to_string());
        assert_eq!(input.layout(8), (vec!["hello", "world"], (1, 5)));
        input.set("hello ".to_string());
        assert_eq!(input.layout(5), (vec!["hello", ""], (1, 0)));
        assert_eq!(input.layout(10), (vec!["hello"], (0, 6)));
        input.set("ab\ncd".to_string());
        input.home();
        assert_eq!(input.layout(10).1, (1, 0));
    }

    fn buffer_text(buffer: &Buffer) -> String {
        buffer
            .content
            .chunks(buffer.area.width as usize)
            .map(|cells| {
                let row: String = cells.iter().map(|cell| cell.symbol()).collect();
                format!("{}\n", row.trim_end())
            })
            .collect()
    }
}
