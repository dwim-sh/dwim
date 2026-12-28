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
use ratatui::{
    Frame, Terminal,
    backend::{Backend, CrosstermBackend},
    layout::{Position, Rect},
    style::{Style, Stylize},
    text::{Line as TextLine, Span},
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::{
    sys,
    ui::report::{self, Report, Reporter},
};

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

/// What the conversation holds: a line, or text that lays itself out.
#[derive(Clone)]
pub enum Entry {
    /// A line, wrapped under its own indentation.
    Line(Line),
    /// Text laid out for the width it is shown at, and again whenever that
    /// changes: given the columns there are, it returns its rows.
    Flow(Rc<dyn Fn(usize) -> Vec<TextRow>>),
}

impl Entry {
    /// Whether this is an empty line.
    pub fn is_blank(&self) -> bool {
        matches!(self, Entry::Line(line) if line.is_empty())
    }

    fn rows(&self, columns: usize) -> Vec<TextRow> {
        match self {
            Entry::Line(line) => wrap_line(line, columns),
            Entry::Flow(flow) => flow(columns),
        }
    }
}

impl From<Line> for Entry {
    fn from(line: Line) -> Self {
        Entry::Line(line)
    }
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
    dragged: bool,
    reporter: Reporter,
    _modes: Modes,
}

impl Screen {
    /// The screen, in a terminal titled `title` for as long as it is up.
    pub fn new(title: &str) -> io::Result<Self> {
        let mut output = sys::terminal::unbuffered(&io::stdout())?;
        let reporter = Reporter::new();
        let leaving = format!("{}{}", reporter.leave(), report::UNTITLE);
        let modes = Modes::new(&mut output, &report::title(title), leaving)?;
        let bytes = Rc::new(RefCell::new(Vec::new()));
        let mut renderer = Renderer::new(CrosstermBackend::new(Output(bytes.clone())))?;
        renderer.inset = 2;
        Ok(Self {
            renderer,
            output,
            bytes,
            dragged: false,
            reporter,
            _modes: modes,
        })
    }

    /// Tells the terminal what the shell is doing, if that has changed
    /// since it was last told.
    pub fn report(&mut self, report: &Report) {
        let told = self.reporter.tell(report);
        if !told.is_empty() {
            let _ = self.output.write_all(told.as_bytes());
        }
    }

    /// Available content size, inside the terminal's side margins.
    pub fn size(&self) -> (usize, usize) {
        let (columns, rows) = terminal::size().unwrap_or((80, 24));
        let area = content_area(
            Rect::new(0, 0, columns.max(1), rows.max(1)),
            self.renderer.inset,
        );
        (area.width as usize, area.height as usize)
    }

    /// The terminal column where content starts.
    pub fn left(&self) -> usize {
        let (columns, rows) = terminal::size().unwrap_or((80, 24));
        content_area(
            Rect::new(0, 0, columns.max(1), rows.max(1)),
            self.renderer.inset,
        )
        .x as usize
    }

    /// Scrolls the area being inspected, or the conversation.
    pub fn scroll(&mut self, rows: isize) {
        self.renderer.focused().scroll(rows);
    }

    pub fn scroll_at(&mut self, row: usize, rows: isize) {
        let area = self.renderer.work_area;
        if row >= area.y as usize && row < area.bottom() as usize {
            self.renderer.work_focused = true;
            if let Some(work) = &mut self.renderer.work {
                work.scroll(rows);
            }
        } else {
            self.renderer.work_focused = false;
            self.renderer.history.scroll(rows);
        }
    }

    pub fn page(&mut self, down: bool) {
        let rows = self.renderer.focused().height.saturating_sub(1).max(1) as isize;
        self.scroll(if down { rows } else { -rows });
    }

    pub fn oldest(&mut self) {
        let history = self.renderer.focused();
        history.manual = true;
        history.top = Some(0);
    }

    pub fn follow(&mut self) {
        let history = self.renderer.focused();
        history.manual = true;
        history.top = None;
    }

    pub fn follow_conversation(&mut self) {
        self.renderer.history.top = None;
    }

    pub fn scrolling(&self) -> bool {
        let history = &self.renderer.history;
        history.top.is_some() && history.visible_top < history.total.saturating_sub(history.height)
    }

    /// Reserves one place in the conversation for a task's retained work.
    pub fn block(&mut self, lines: &[Entry]) -> usize {
        let columns = self.size().0;
        let history = &mut self.renderer.history;
        history.append(lines, columns);
        let id = history.lines.len();
        history.append(&[Line::new().into()], columns);
        history.replace(id, &[]);
        id
    }

    pub fn update_block(&mut self, id: usize, rows: &[Row]) {
        let columns = self.size().0;
        self.renderer.history.replace(id, rows);
        self.renderer.history.append(&[], columns);
    }

    /// Shows the current work above the input. Its rows retain their
    /// identities when a plan arrives, a call ends, or details expand.
    pub fn work(&mut self, rows: Option<&[Row]>, expanded: bool, current: Option<usize>) {
        let columns = self.size().0;
        match rows {
            Some(rows) => self.renderer.set_work(rows, columns, expanded),
            None => {
                self.renderer.work = None;
                self.renderer.work_focused = false;
            }
        }
        self.renderer.work_current = current;
    }

    /// The disclosure at a terminal row, in either area.
    pub fn hit(&self, row: usize) -> Option<usize> {
        for history in self.renderer.work.iter().chain([&self.renderer.history]) {
            if let Some(at) = history.row_at(row) {
                return history.action_at(at);
            }
        }
        None
    }

    /// Starts selecting text in the conversation, work, or prompt under the mouse.
    pub fn press(&mut self, row: usize, column: usize) {
        self.dragged = false;
        self.renderer.press(row, column);
    }

    /// Extends a selection, scrolling its area at the top or bottom edge.
    pub fn drag(&mut self, row: usize, column: usize) {
        self.dragged = true;
        self.renderer.drag(row, column);
    }

    /// Copies a drag, or returns true for a click that can toggle a row.
    pub fn release(&mut self) -> bool {
        if let Some(text) = self.renderer.release() {
            if !text.is_empty() {
                self.copy(&text);
            }
            false
        } else {
            !self.dragged
        }
    }

    pub fn has_selection(&self) -> bool {
        self.renderer.has_selection()
    }

    pub fn clear_selection(&mut self) {
        self.renderer.clear_selection();
    }

    pub fn selected(&self) -> Option<usize> {
        self.renderer
            .work
            .as_ref()
            .and_then(|work| work.selected)
            .or(self.renderer.history.selected)
    }

    pub fn leave_selection(&mut self) {
        self.renderer.history.selected = None;
        if let Some(work) = &mut self.renderer.work {
            work.selected = None;
        }
    }

    pub fn focus(&mut self, id: usize) {
        self.leave_selection();
        if let Some(work) = &mut self.renderer.work
            && work.actions.contains(&Some(id))
        {
            work.select(id);
            self.renderer.work_focused = true;
        } else {
            self.renderer.history.select(id);
            self.renderer.work_focused = false;
        }
    }

    pub fn step_selection(&mut self, down: bool) {
        let history = self.renderer.focused();
        let Some(selected) = history.selected else {
            return;
        };
        let ids: Vec<_> = history.actions.iter().flatten().copied().collect();
        if let Some(at) = ids.iter().position(|&id| id == selected) {
            let next = if down { at + 1 } else { at.saturating_sub(1) };
            if let Some(&id) = ids.get(next) {
                history.select(id);
            }
        }
    }

    /// Shows the cursor where it is drawn, or hides it, as where nothing
    /// is typed.
    pub fn show_cursor(&mut self, shown: bool) {
        self.renderer.cursorless = !shown;
    }

    /// Adds finished lines to history, shows the streaming reply after them,
    /// and draws the input area with its cursor at the given (row, column).
    pub fn draw(
        &mut self,
        lines: &[Entry],
        streaming: &[Entry],
        live: &[Line],
        cursor: (usize, usize),
        prompt: Option<&PromptInfo>,
    ) -> io::Result<()> {
        queue!(
            self.renderer.terminal.backend_mut(),
            BeginSynchronizedUpdate
        )?;
        let drawn = self.renderer.draw(lines, streaming, live, cursor, prompt);
        let ended = queue!(self.renderer.terminal.backend_mut(), EndSynchronizedUpdate);
        let mut bytes = self.bytes.borrow_mut();
        let flushed = self.output.write_all(&bytes);
        bytes.clear();
        drawn.and(ended).and(flushed)
    }

    /// Copies through OSC 52 for remote terminals and the system clipboard
    /// command for terminals that do not support it.
    fn copy(&mut self, text: &str) {
        let osc = format!("\x1b]52;c;{}\x07", STANDARD.encode(text));
        let _ = self.output.write_all(osc.as_bytes());
        let _ = sys::clipboard::copy(text);
    }

    /// Hands the mouse back to the terminal for a moment, so that its own
    /// menus and selections work: the terminal's right-click menu pastes,
    /// and Shift-drag selects with the terminal's own selection.
    pub fn release_mouse_capture(&mut self) -> io::Result<()> {
        execute!(self.output, DisableMouseCapture)
    }

    /// Takes the mouse back, as the shell shows its own selection and
    /// folding with it.
    pub fn capture_mouse(&mut self) -> io::Result<()> {
        execute!(self.output, EnableMouseCapture)
    }
}

/// One logical row in a task. Keys are stable across folding and updates;
/// a heading's action identifies the disclosure to open on click or Enter.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub key: (usize, usize),
    pub text: Line,
    pub right: Line,
    pub action: Option<usize>,
    pub clipped: bool,
}

struct Renderer<B: Backend> {
    terminal: Terminal<B>,
    history: History,
    work: Option<History>,
    work_area: Rect,
    work_focused: bool,
    work_expanded: bool,
    work_current: Option<usize>,
    inset: u16,
    /// Whether the cursor is hidden, as where nothing is typed.
    cursorless: bool,
    /// The input box drawn, and its selection, in place of the live lines.
    prompt: Option<Prompt>,
    prompt_selection: Option<Selection>,
}

impl<B: Backend> Renderer<B> {
    fn new(backend: B) -> Result<Self, B::Error> {
        Ok(Self {
            terminal: Terminal::new(backend)?,
            history: History::default(),
            work: None,
            work_area: Rect::default(),
            work_focused: false,
            work_expanded: false,
            work_current: None,
            inset: 0,
            cursorless: false,
            prompt: None,
            prompt_selection: None,
        })
    }

    fn focused(&mut self) -> &mut History {
        if self.work_focused {
            self.work.as_mut().unwrap_or(&mut self.history)
        } else {
            &mut self.history
        }
    }

    fn set_work(&mut self, rows: &[Row], columns: usize, expanded: bool) {
        let changed = self.work.as_ref().is_none_or(|work| {
            work.blocks
                .get(&0)
                .and_then(|rows| rows.first())
                .map(|row| row.key)
                != rows.first().map(|row| row.key)
        });
        let work = self.work.get_or_insert_with(|| {
            let mut history = History {
                top: Some(0),
                ..History::default()
            };
            history.append(&[Line::new().into()], columns);
            history
        });
        work.pinned = rows.first().is_some_and(|row| row.action.is_some());
        work.replace(0, rows);
        work.append(&[], columns);
        let toggled = self.work_expanded != expanded;
        if changed || toggled && (!expanded || !work.manual) {
            work.top = Some(0);
            work.manual = false;
        }
        if changed || toggled {
            self.work_focused = expanded;
        }
        self.work_expanded = expanded;
    }

    fn press(&mut self, row: usize, column: usize) {
        self.clear_selection();
        for history in self.work.iter_mut().chain([&mut self.history]) {
            history.press(row, column);
        }
        if let Some(prompt) = &self.prompt
            && row >= prompt.origin
            && row < prompt.origin + prompt.ranges.len()
        {
            let at = prompt.cell_at(row, column);
            self.prompt_selection = Some(Selection {
                anchor: at,
                head: at,
            });
        }
    }

    fn drag(&mut self, row: usize, column: usize) {
        for history in self.work.iter_mut().chain([&mut self.history]) {
            history.drag(row, column);
        }
        if let Some(prompt) = &self.prompt
            && !prompt.ranges.is_empty()
            && let Some(selection) = &mut self.prompt_selection
        {
            selection.head = prompt.cell_at(row, column);
        }
    }

    fn release(&mut self) -> Option<String> {
        let mut text = None;
        for history in self.work.iter_mut().chain([&mut self.history]) {
            if let Some(selection) = history.selection.take()
                && selection.anchor != selection.head
            {
                text = Some(history.selected_text(&selection));
                history.selection = Some(selection);
            }
        }
        if let Some(selection) = self.prompt_selection.take()
            && selection.anchor != selection.head
            && let Some(prompt) = &self.prompt
        {
            let selected = prompt.selected_text(&selection);
            if !selected.is_empty() {
                text = Some(selected);
                self.prompt_selection = Some(selection);
            }
        }
        text
    }

    fn has_selection(&self) -> bool {
        self.history.selection.is_some()
            || self
                .work
                .as_ref()
                .is_some_and(|work| work.selection.is_some())
            || self.prompt_selection.is_some()
    }

    fn clear_selection(&mut self) {
        self.history.selection = None;
        if let Some(work) = &mut self.work {
            work.selection = None;
        }
        self.prompt_selection = None;
    }

    fn draw(
        &mut self,
        lines: &[Entry],
        streaming: &[Entry],
        live: &[Line],
        cursor: (usize, usize),
        prompt: Option<&PromptInfo>,
    ) -> Result<(), B::Error> {
        let history = &mut self.history;
        let work = &mut self.work;
        let work_area = &mut self.work_area;
        let work_current = self.work_current;
        let inset = self.inset;
        let cursorless = self.cursorless;
        let prompt_box = &mut self.prompt;
        let prompt_selection = &mut self.prompt_selection;
        self.terminal.draw(|frame| {
            let area = content_area(frame.area(), inset);
            let columns = area.width.max(1) as usize;
            history.append(lines, columns);
            history.streaming = streaming
                .iter()
                .flat_map(|entry| entry.rows(columns))
                .collect();
            let height = live.len().min(area.height as usize);
            let available = area.height as usize - height;
            let panel_height = work.as_mut().map_or(0, |panel| {
                panel.append(&[], columns);
                panel.rows.len().min(available.saturating_sub(1) / 2)
            });
            let gap = usize::from(panel_height > 0);
            let conversation_height = available - panel_height - gap;
            history.render(
                frame,
                Rect::new(area.x, area.y, area.width, conversation_height as u16),
            );
            if panel_height > 0 {
                frame.render_widget(
                    TextLine::from(span("─".repeat(columns)).dark_gray()),
                    Rect::new(area.x, area.y + conversation_height as u16, area.width, 1),
                );
            }
            let resized = work_area.width != area.width || work_area.height != panel_height as u16;
            *work_area = Rect::new(
                area.x,
                area.y + (conversation_height + gap) as u16,
                area.width,
                panel_height as u16,
            );
            if let Some(panel) = work {
                panel.height = panel_height.saturating_sub(usize::from(panel.pinned));
                if resized && let Some(id) = panel.selected {
                    panel.reveal(id);
                } else if !panel.manual
                    && let Some(id) = work_current
                {
                    panel.reveal_activity(id);
                }
                panel.render(frame, *work_area);
            }
            // A picker or pasted draft can be taller than the terminal.
            let cut = live.len().saturating_sub(height).min(cursor.0);
            let y = area.y + available as u16;
            for (row, line) in live.iter().skip(cut).take(height).enumerate() {
                frame.render_widget(
                    TextLine::from(line.clone()),
                    Rect::new(area.x, y + row as u16, area.width, 1),
                );
            }
            let next_prompt = prompt.and_then(|info| {
                let end = (info.first + info.ranges.len()).min(cut + height);
                let first_drawn = info.first.max(cut);
                let count = end.saturating_sub(first_drawn);
                let offset = first_drawn - info.first;
                (count > 0).then(|| {
                    let ranges = info.ranges[offset..offset + count].to_vec();
                    let widths = ranges
                        .iter()
                        .map(|range| info.text[range.clone()].width())
                        .collect();
                    Prompt {
                        ranges,
                        widths,
                        text: info.text.clone(),
                        origin: y as usize + (first_drawn - cut),
                        area_x: area.x as usize,
                        columns,
                    }
                })
            });
            let stale = match (&*prompt_box, &next_prompt) {
                (Some(prev), Some(next)) => {
                    prev.columns != next.columns
                        || prev.text != next.text
                        || prev.ranges != next.ranges
                }
                _ => true,
            };
            if stale {
                *prompt_selection = None;
            }
            *prompt_box = next_prompt;
            if let (Some(prompt), Some(selection)) =
                (prompt_box.as_ref(), prompt_selection.as_ref())
            {
                prompt.highlight(frame, selection);
            }
            if height > 0
                && area.width > 0
                && !cursorless
                && history.selected.is_none()
                && work.as_ref().is_none_or(|work| work.selected.is_none())
            {
                frame.set_cursor_position(Position::new(
                    area.x + cursor.1.min(columns - 1) as u16,
                    y + cursor.0.saturating_sub(cut).min(height - 1) as u16,
                ));
            }
        })?;
        Ok(())
    }
}

fn content_area(area: Rect, inset: u16) -> Rect {
    let inset = inset.min(area.width.saturating_sub(1) / 2);
    Rect::new(area.x + inset, area.y, area.width - 2 * inset, area.height)
}

/// Finished conversation text, with mutable task records in reserved slots.
#[derive(Default)]
struct History {
    lines: Vec<Entry>,
    rows: Vec<TextRow>,
    streaming: Vec<TextRow>,
    starts: Vec<usize>,
    anchors: Vec<Anchor>,
    actions: Vec<Option<usize>>,
    columns: usize,
    top: Option<usize>,
    height: usize,
    total: usize,
    blocks: BTreeMap<usize, Vec<Row>>,
    dirty: Option<usize>,
    selected: Option<usize>,
    selection: Option<Selection>,
    area: Rect,
    visible_top: usize,
    pinned: bool,
    context: Option<usize>,
    manual: bool,
}

#[derive(Clone, Copy)]
struct Anchor {
    entry: usize,
    key: (usize, usize),
    column: usize,
}

impl History {
    fn render(&mut self, frame: &mut Frame, area: Rect) {
        self.area = area;
        self.total = self.rows.len() + self.streaming.len();
        let root = usize::from(self.pinned && area.height > 0 && !self.rows.is_empty());
        let requested = self.top.unwrap_or_else(|| {
            self.total
                .saturating_sub((area.height as usize).saturating_sub(root))
        });
        self.context = if root > 0 && area.height >= 3 {
            self.anchors.get(requested).and_then(|anchor| {
                (anchor.key.1 > 0)
                    .then(|| {
                        self.actions
                            .iter()
                            .take(requested)
                            .rposition(|&action| action == Some(anchor.key.0))
                    })
                    .flatten()
                    .filter(|&row| row > 0)
            })
        } else {
            None
        };
        let pinned = root + usize::from(self.context.is_some());
        self.height = (area.height as usize).saturating_sub(pinned);
        let bottom = self.total.saturating_sub(self.height).max(pinned);
        let top = self.top.unwrap_or(bottom).clamp(root, bottom);
        self.visible_top = top;
        if self.top.is_some() {
            self.top = Some(top);
        }
        for (y, row) in (root > 0)
            .then_some(0)
            .into_iter()
            .chain(self.context)
            .enumerate()
        {
            self.draw_row(frame, row, y);
        }
        for (y, row) in (top..self.total).take(self.height).enumerate() {
            self.draw_row(frame, row, y + pinned);
        }
    }

    fn draw_row(&self, frame: &mut Frame, at: usize, y: usize) {
        let row = self
            .rows
            .get(at)
            .or_else(|| self.streaming.get(at - self.rows.len()));
        let Some(row) = row else { return };
        let area = self.area;
        let selected = self.selected.is_some() && self.action_at(at) == self.selected;
        let line = TextLine::from(row.line.clone());
        frame.render_widget(
            if selected { line.reversed() } else { line },
            Rect::new(area.x, area.y + y as u16, area.width, 1),
        );
        if let Some(selection) = &self.selection
            && let Some(columns) = selection.columns(at)
        {
            let start = columns.start.min(area.width as usize) as u16;
            let end = columns.end.min(area.width as usize) as u16;
            frame.buffer_mut().set_style(
                Rect::new(area.x + start, area.y + y as u16, end - start, 1),
                Style::new().reversed(),
            );
        }
    }

    fn row_at(&self, row: usize) -> Option<usize> {
        if row < self.area.y as usize || row >= self.area.bottom() as usize {
            return None;
        }
        let relative = row - self.area.y as usize;
        Some(if self.pinned && relative == 0 {
            0
        } else if relative == 1
            && let Some(context) = self.context
        {
            context
        } else {
            self.visible_top + relative
                - usize::from(self.pinned)
                - usize::from(self.context.is_some())
        })
    }

    fn press(&mut self, row: usize, column: usize) {
        if let Some(at) = self.row_at(row) {
            let at = (at, column.saturating_sub(self.area.x as usize));
            self.selection = Some(Selection {
                anchor: at,
                head: at,
            });
        }
    }

    fn drag(&mut self, row: usize, column: usize) {
        if self.selection.is_none() || self.area.height == 0 {
            return;
        }
        self.manual = true;
        if row <= self.area.y as usize {
            self.scroll(-1);
        } else if row >= self.area.bottom() as usize {
            self.scroll(1);
        }
        let bottom = self
            .total
            .saturating_sub(self.height)
            .max(usize::from(self.pinned));
        self.visible_top = self.top.unwrap_or(bottom).min(bottom);
        let row = row.clamp(self.area.y as usize, self.area.bottom() as usize - 1);
        let at = (
            self.row_at(row).unwrap(),
            column.saturating_sub(self.area.x as usize),
        );
        if let Some(selection) = &mut self.selection {
            selection.head = at;
        }
    }

    fn selected_text(&self, selection: &Selection) -> String {
        let (start, end) = selection.ordered();
        let mut text = String::new();
        let mut first = true;
        for at in start.0..=end.0 {
            let Some(row) = self
                .rows
                .get(at)
                .or_else(|| self.streaming.get(at - self.rows.len()))
            else {
                break;
            };
            if row.ornament {
                continue;
            }
            if !first && !row.wrapped {
                text.truncate(text.trim_end_matches(' ').len());
                text.push('\n');
            }
            first = false;
            if let Some(mut columns) = selection.columns(at) {
                // Margins and hanging indentation are display padding, not
                // source text.
                columns.start = columns.start.max(row.indent);
                text.push_str(&cells(&row.line, columns));
            }
        }
        text.truncate(text.trim_end_matches(' ').len());
        text
    }

    fn action_at(&self, row: usize) -> Option<usize> {
        self.actions.get(row).copied().flatten()
    }

    fn replace(&mut self, id: usize, rows: &[Row]) {
        if self.blocks.get(&id).is_none_or(|before| before != rows) {
            self.blocks.insert(id, rows.to_vec());
            self.dirty = Some(self.dirty.map_or(id, |before| before.min(id)));
        }
    }

    fn select(&mut self, id: usize) {
        self.manual = true;
        self.reveal(id);
        if self.actions.contains(&Some(id)) {
            self.selected = Some(id);
        }
    }

    fn reveal(&mut self, id: usize) {
        if let Some(row) = self.actions.iter().position(|&action| action == Some(id)) {
            if self.pinned && row == 0 {
                return;
            }
            let top = self.top.unwrap_or(self.visible_top);
            self.top = Some(if row < top || row >= top + self.height.saturating_sub(1) {
                // Put a newly revealed heading first. Starting within its
                // parent's notes would pin that parent and hide this row.
                row
            } else {
                top
            });
        }
    }

    fn reveal_activity(&mut self, id: usize) {
        let Some(first) = self.anchors.iter().position(|row| row.key.0 == id) else {
            return;
        };
        let last = self
            .anchors
            .iter()
            .rposition(|row| row.key.0 == id)
            .unwrap();
        let height = self.height.max(1);
        let top = self.top.unwrap_or(self.visible_top);
        if last >= top + height {
            let context = usize::from(last - first + 1 > height && self.action_at(first).is_some());
            self.top = Some((last + 1 + context).saturating_sub(height));
        } else if first < top {
            self.top = Some(first);
        }
    }

    fn scroll(&mut self, rows: isize) {
        self.manual = true;
        let first = usize::from(self.pinned);
        let bottom = self.total.saturating_sub(self.height).max(first);
        let top = self
            .top
            .unwrap_or(bottom)
            .saturating_add_signed(rows)
            .clamp(first, bottom);
        self.top = (top < bottom).then_some(top);
    }

    fn append(&mut self, lines: &[Entry], columns: usize) {
        let columns = columns.max(1);
        if columns != self.columns {
            self.dirty = Some(0);
        }
        if let Some(first) = self.dirty.take() {
            self.selection = None;
            let anchor = self.top.and_then(|top| self.anchors.get(top)).copied();
            let cut = self.starts.get(first).copied().unwrap_or(self.rows.len());
            self.rows.truncate(cut);
            self.anchors.truncate(cut);
            self.actions.truncate(cut);
            self.starts.truncate(first);
            for id in first..self.lines.len() {
                self.entry(id, columns);
            }
            if let Some(anchor) = anchor {
                // The same logical output line survives insertions above it,
                // and its display column survives wrapping at a new width.
                let exact = self.anchors.iter().rposition(|row| {
                    row.entry == anchor.entry
                        && row.key == anchor.key
                        && row.column <= anchor.column
                });
                let parent = self.anchors.iter().rposition(|row| {
                    row.entry == anchor.entry
                        && row.key.0 == anchor.key.0
                        && row.key.1 <= anchor.key.1
                });
                if let Some(row) = exact.or(parent) {
                    self.top = Some(row);
                }
            }
            self.columns = columns;
        }
        let first = self.lines.len();
        self.lines.extend_from_slice(lines);
        for id in first..self.lines.len() {
            self.entry(id, columns);
        }
        if self
            .selected
            .is_some_and(|id| !self.actions.contains(&Some(id)))
        {
            self.selected = None;
        }
    }

    fn entry(&mut self, id: usize, columns: usize) {
        self.starts.push(self.rows.len());
        if let Some(block) = self.blocks.get(&id) {
            for row in block {
                let right = if columns >= 24 {
                    metadata(&row.right, columns / 3)
                } else {
                    Line::new()
                };
                let right_width = width(&right);
                let left = columns
                    .saturating_sub(right_width + usize::from(right_width > 0) * 2)
                    .max(1);
                let indent = row
                    .text
                    .iter()
                    .flat_map(|span| span.content.chars())
                    .take_while(|&c| c == ' ')
                    .count()
                    + usize::from(row.action.is_some()) * 2;
                let indent = indent.min(left / 3);
                let wrapped = if row.clipped {
                    vec![TextRow {
                        line: ellipsize(&row.text, left),
                        wrapped: false,
                        indent: 0,
                        ornament: false,
                    }]
                } else {
                    wrap_indented(&row.text, left, indent)
                };
                let mut column = 0;
                for (at, mut line) in wrapped.into_iter().enumerate() {
                    let length = width(&line.line).saturating_sub(line.indent);
                    if at == 0 && right_width > 0 {
                        line.line.push(span(
                            " ".repeat(columns.saturating_sub(width(&line.line) + right_width)),
                        ));
                        line.line.extend(right.clone());
                    }
                    self.anchors.push(Anchor {
                        entry: id,
                        key: row.key,
                        column,
                    });
                    column += length;
                    self.rows.push(line);
                    self.actions.push(if at == 0 { row.action } else { None });
                }
            }
        } else {
            let mut column = 0;
            for line in self.lines[id].rows(columns) {
                let length = width(&line.line).saturating_sub(line.indent);
                self.rows.push(line);
                self.anchors.push(Anchor {
                    entry: id,
                    key: (0, 0),
                    column,
                });
                column += length;
                self.actions.push(None);
            }
        }
    }
}

/// Text being selected with the mouse, from where the drag started to
/// where it is now, each a row of its area and a column.
#[derive(Clone, Copy)]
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

    /// The columns selected on a row, if any: from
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

/// A displayed row of an entry.
#[derive(Clone)]
pub struct TextRow {
    pub line: Line,
    /// Whether the row goes on from the one before it, wrapped from the
    /// same line of text: copying joins them.
    pub wrapped: bool,
    /// The columns at its start that are padding, not text: a margin, or
    /// the indentation of a wrapped row. Copying leaves them out.
    pub indent: usize,
    /// Whether the row is decoration only, such as a rule: copying leaves
    /// it out.
    pub ornament: bool,
}

/// The drawn rows of the input box, kept for mouse selection and copying.
struct Prompt {
    /// The byte range in `text` that each drawn row covers.
    ranges: Vec<Range<usize>>,
    /// The display width of each drawn row.
    widths: Vec<usize>,
    /// The input text the box was drawn from, so the copied text can be
    /// sliced out exactly.
    text: String,
    /// The terminal row of the first row.
    origin: usize,
    /// The terminal column of the box's content.
    area_x: usize,
    /// The columns the box spans.
    columns: usize,
}

impl Prompt {
    fn cell_at(&self, row: usize, column: usize) -> (usize, usize) {
        let row = row.clamp(self.origin, self.origin + self.ranges.len() - 1);
        (row - self.origin, column.saturating_sub(self.area_x))
    }

    /// Highlights the selected cells of the input box reversed, skipping
    /// the two-column prompt prefix.
    fn highlight(&self, frame: &mut Frame, selection: &Selection) {
        let (start, end) = selection.ordered();
        for at in start.0..=end.0 {
            let Some(&row_width) = self.widths.get(at) else {
                break;
            };
            let to_edge = (row_width + 2).min(self.columns);
            let from = if at == start.0 {
                start.1.max(2).min(to_edge)
            } else {
                2.min(to_edge)
            };
            let to = if at == end.0 {
                (end.1 + 1).min(to_edge)
            } else {
                to_edge
            };
            if to > from {
                frame.buffer_mut().set_style(
                    Rect::new(
                        (self.area_x + from) as u16,
                        (self.origin + at) as u16,
                        (to - from) as u16,
                        1,
                    ),
                    Style::new().reversed(),
                );
            }
        }
    }

    /// The selected text of the input box, sliced out of the input text:
    /// the prefix padding dropped, an explicit newline between lines of the
    /// input text, and any spaces dropped at a wrap seam restored.
    fn selected_text(&self, selection: &Selection) -> String {
        let (start, end) = selection.ordered();
        let mut text = String::new();
        let mut started = false;
        for at in start.0..=end.0 {
            let Some(range) = self.ranges.get(at) else {
                break;
            };
            let Some(columns) = selection.columns(at) else {
                continue;
            };
            // The prefix is padding, not text: content starts at column 2.
            let from = columns.start.saturating_sub(2);
            let to = columns.end.saturating_sub(2);
            if at == end.0 && to == 0 {
                break;
            }
            if at > start.0 {
                let hard = range.start > 0 && self.text.as_bytes()[range.start - 1] == b'\n';
                if hard {
                    text.push('\n');
                } else if started {
                    let before = &self.ranges[at - 1];
                    text.push_str(&self.text[before.end..range.start]);
                }
            }
            let line = &self.text[range.clone()];
            let mut col = 0;
            for grapheme in Span::raw(line).styled_graphemes(Style::default()) {
                if col >= to {
                    break;
                }
                let width = grapheme.symbol.width();
                if col + width > from || (width == 0 && col == from) {
                    text.push_str(grapheme.symbol);
                    started = true;
                }
                col += width;
            }
            if from < col || (line.is_empty() && from == 0 && to > 0) {
                started = true;
            }
        }
        text
    }
}

/// Where in the live lines the input box begins, the byte ranges of its
/// visible rows, and the input text itself — the caller of `Screen::draw`
/// passes this so the screen can select and copy from the input box.
pub struct PromptInfo {
    /// The index of the first box line in the live lines.
    pub first: usize,
    /// The byte range in `text` each drawn line of the box covers.
    pub ranges: Vec<Range<usize>>,
    /// The text the box was drawn from.
    pub text: String,
}

/// Keeps the trailing disclosure visible when a result needs shortening.
fn metadata(line: &Line, columns: usize) -> Line {
    if let Some((last, prefix)) = line.split_last()
        && !prefix.is_empty()
    {
        let mut result = ellipsize(&prefix.to_vec(), columns.saturating_sub(last.width()));
        result.push(last.clone());
        result
    } else {
        ellipsize(line, columns)
    }
}

fn ellipsize(line: &Line, columns: usize) -> Line {
    if width(line) > columns && columns > 0 {
        let mut shortened = truncate(line, columns - 1);
        shortened.push(span("…").dark_gray());
        shortened
    } else {
        truncate(line, columns)
    }
}

/// Wraps finished output without losing its styles or splitting graphemes.
fn wrap_line(line: &Line, columns: usize) -> Vec<TextRow> {
    wrap_indented(line, columns, continuation_indent(line, columns))
}

/// Wraps a line into rows at most `columns` wide, breaking after spaces
/// where possible, each row after the first padded by `indent`. No
/// character is dropped, and more text at the end of the line only ever
/// changes the last row.
pub fn wrap_indented(line: &Line, columns: usize, indent: usize) -> Vec<TextRow> {
    let graphemes: Vec<_> = line
        .iter()
        .flat_map(|span| span.styled_graphemes(Style::default()))
        .collect();
    let mut rows = Vec::new();
    let mut start = 0;
    loop {
        let padding = if rows.is_empty() { 0 } else { indent };
        let mut used = padding;
        let mut end = start;
        while let Some(grapheme) = graphemes.get(end) {
            if used + grapheme.symbol.width() > columns && end > start {
                break;
            }
            used += grapheme.symbol.width();
            end += 1;
        }
        // Prefer spaces without discarding them: scroll anchors count the
        // original display columns, including whitespace.
        if end < graphemes.len()
            && let Some(content) = (start..end).find(|&at| graphemes[at].symbol != " ")
            && let Some(boundary) = (content + 1..=end).rfind(|&at| graphemes[at - 1].symbol == " ")
        {
            end = boundary;
        }
        let mut row = vec![span(" ".repeat(padding))];
        for grapheme in &graphemes[start..end] {
            if let Some(last) = row.last_mut()
                && last.style == grapheme.style
            {
                last.content.to_mut().push_str(grapheme.symbol);
            } else {
                row.push(Span::styled(grapheme.symbol.to_string(), grapheme.style));
            }
        }
        rows.push(TextRow {
            line: row,
            wrapped: !rows.is_empty(),
            indent: padding,
            ornament: false,
        });
        if end == graphemes.len() {
            break;
        }
        start = end;
    }
    rows
}

fn continuation_indent(line: &Line, columns: usize) -> usize {
    let spaces = line
        .iter()
        .flat_map(|span| span.content.chars())
        .take_while(|&c| c == ' ')
        .count();
    let prompt = usize::from(line.first().is_some_and(|span| span.content == "› ")) * 2;
    spaces.max(prompt).min(columns / 3)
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

/// Restores the original screen and input modes on exit or panic, and
/// takes back what the terminal was told.
struct Modes {
    enhanced: bool,
    active: Arc<AtomicBool>,
    /// What takes back what the terminal was told.
    leaving: Arc<str>,
}

impl Modes {
    /// Sets the modes, and writes `entering` to the terminal; `leaving`
    /// is written as they are restored.
    fn new(output: &mut File, entering: &str, leaving: String) -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let mut modes = Self {
            enhanced: false,
            active: Arc::new(AtomicBool::new(true)),
            leaving: leaving.into(),
        };
        execute!(
            output,
            EnterAlternateScreen,
            EnableBracketedPaste,
            EnableMouseCapture
        )?;
        output.write_all(entering.as_bytes())?;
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
        let leaving = modes.leaving.clone();
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            restore(&active, enhanced, &leaving);
            previous(info);
        }));
        Ok(modes)
    }
}

impl Drop for Modes {
    fn drop(&mut self) {
        restore(&self.active, self.enhanced, &self.leaving);
    }
}

fn restore(active: &AtomicBool, enhanced: bool, leaving: &str) {
    if !active.swap(false, Ordering::Relaxed) {
        return;
    }
    let mut output = io::stdout();
    let _ = output.write_all(leaving.as_bytes());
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
pub fn wrap_ranges(text: &str, width: usize) -> Vec<Range<usize>> {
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
    use ratatui::{backend::TestBackend, buffer::Buffer, style::Modifier};

    use super::*;

    impl<B: Backend> Renderer<B> {
        /// Draws as `draw` does, with lines for the entries.
        fn draw_lines(
            &mut self,
            lines: &[Line],
            streaming: &[Line],
            live: &[Line],
            cursor: (usize, usize),
        ) -> Result<(), B::Error> {
            let entries =
                |lines: &[Line]| -> Vec<Entry> { lines.iter().cloned().map(Entry::Line).collect() };
            self.draw(&entries(lines), &entries(streaming), live, cursor, None)
        }

        /// Draws a prompt box the way `draw` does: one live line per laid-out
        /// row, prefixed with its marker, and the PromptInfo describing the box.
        fn draw_prompt(
            &mut self,
            text: &str,
            width: usize,
            cursor: (usize, usize),
        ) -> Result<(), B::Error> {
            let ranges = wrap_ranges(text, width);
            let live: Vec<Line> = ranges
                .iter()
                .enumerate()
                .map(|(i, range)| {
                    let prefix = if i == 0 {
                        span("› ").green()
                    } else {
                        span("  ")
                    };
                    let line = &text[range.clone()];
                    vec![prefix, span(line)]
                })
                .collect();
            let info = PromptInfo {
                first: 0,
                ranges,
                text: text.to_string(),
            };
            self.draw(&[], &[], &live, cursor, Some(&info))
        }
    }

    #[test]
    fn inspection_scrolls_separately_while_the_conversation_keeps_arriving() {
        let mut renderer = Renderer::new(TestBackend::new(20, 8)).unwrap();
        let conversation: Vec<_> = (0..30)
            .map(|i| vec![span(format!("message-{i:02}"))])
            .collect();
        let live = vec![vec![span("unfinished draft")]];
        renderer
            .draw_lines(&conversation, &[], &live, (0, 5))
            .unwrap();
        renderer.history.scroll(-10);
        renderer.draw_lines(&[], &[], &live, (0, 5)).unwrap();
        let before = buffer_text(renderer.terminal.backend().buffer());

        let mut details: Vec<_> = (0..30)
            .map(|i| vec![span(format!("detail-{i:02}"))])
            .collect();
        renderer.set_work(&test_rows(&details), 20, true);
        renderer.work_focused = true;
        renderer
            .draw_lines(
                &[vec![span("arrived")]],
                &[vec![span("partial")]],
                &live,
                (0, 5),
            )
            .unwrap();
        let opened = buffer_text(renderer.terminal.backend().buffer());
        assert!(opened.contains("detail-00"));
        assert!(opened.contains("message-13"));
        assert!(!opened.contains("arrived"));
        assert!(!opened.contains("partial"));
        assert!(opened.contains("unfinished draft"));
        assert_eq!(
            renderer.terminal.backend().cursor_position(),
            Position::new(5, 7)
        );

        renderer.focused().scroll(5);
        renderer.draw_lines(&[], &[], &live, (0, 5)).unwrap();
        details[6] = vec![span("changed detail")];
        renderer.set_work(&test_rows(&details), 20, true);
        renderer.work_focused = true;
        renderer
            .draw_lines(
                &[vec![span("complete")]],
                &[vec![span("next")]],
                &live,
                (0, 5),
            )
            .unwrap();
        let updated = buffer_text(renderer.terminal.backend().buffer());
        assert!(updated.contains("detail-05"));
        assert!(updated.contains("message-13"));
        assert!(updated.contains("changed detail"));

        renderer.work = None;
        renderer
            .draw_lines(&[], &[vec![span("next")]], &live, (0, 5))
            .unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
        renderer.history.scroll(isize::MAX);
        renderer
            .draw_lines(&[], &[vec![span("next")]], &live, (0, 5))
            .unwrap();
        let latest = buffer_text(renderer.terminal.backend().buffer());
        assert!(latest.contains("arrived"));
        assert_eq!(latest.matches("complete").count(), 1);
        assert!(latest.contains("next"));
        assert!(!latest.contains("partial"));
        assert!(!latest.contains("detail"));
    }

    #[test]
    fn resizing_an_inspection_preserves_the_conversation_and_handles_shorter_details() {
        let mut renderer = Renderer::new(TestBackend::new(8, 5)).unwrap();
        let lines = vec![
            vec![span("one")],
            vec![span("abcdefghijklmnop")],
            vec![span("tail-1")],
            vec![span("tail-2")],
            vec![span("tail-3")],
        ];
        let live = vec![vec![span("draft")]];
        renderer.draw_lines(&lines, &[], &live, (0, 2)).unwrap();
        renderer.history.top = Some(2);
        renderer.set_work(&test_rows(&vec![vec![span("detail")]; 20]), 8, true);
        renderer.work_focused = true;
        renderer.draw_lines(&[], &[], &live, (0, 2)).unwrap();
        renderer.focused().scroll(10);
        renderer.terminal.backend_mut().resize(4, 5);
        renderer.draw_lines(&[], &[], &live, (0, 2)).unwrap();
        renderer.set_work(&test_rows(&[vec![span("short")]]), 4, true);
        renderer.draw_lines(&[], &[], &live, (0, 2)).unwrap();
        assert!(
            buffer_text(renderer.terminal.backend().buffer())
                .lines()
                .any(|line| line.trim() == "t")
        );
        renderer.work = None;
        renderer.draw_lines(&[], &[], &live, (0, 2)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).starts_with("ijkl\n"));
    }

    #[test]
    fn scrolling_stays_put_while_output_arrives_and_can_resume_following() {
        let mut renderer = Renderer::new(TestBackend::new(20, 6)).unwrap();
        let lines: Vec<_> = (0..30)
            .map(|i| vec![span(format!("entry-{i:02}"))])
            .collect();
        let live = vec![vec![span("draft")], vec![span("footer")]];
        renderer.draw_lines(&lines, &[], &live, (0, 3)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("entry-29"));

        renderer.history.scroll(-2);
        renderer.draw_lines(&[], &[], &live, (0, 3)).unwrap();
        let before = buffer_text(renderer.terminal.backend().buffer());
        let added = vec![vec![span("entry-30")]];
        renderer
            .draw_lines(&added, &[vec![span("streaming")]], &live, (0, 3))
            .unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
        assert_eq!(
            renderer.terminal.backend().cursor_position(),
            Position::new(3, 4)
        );

        renderer.history.scroll(isize::MAX);
        renderer
            .draw_lines(&[], &[vec![span("streaming")]], &live, (0, 3))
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
            .draw_lines(&lines, &[], &[vec![span("draft")]], (0, 2))
            .unwrap();
        renderer.history.top = Some(2);
        renderer.terminal.backend_mut().resize(4, 5);
        renderer
            .draw_lines(&[], &[], &[vec![span("edit")]], (0, 2))
            .unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).starts_with("ijkl\n"));
        renderer.terminal.backend_mut().resize(8, 5);
        renderer
            .draw_lines(&[], &[], &[vec![span("draft")]], (0, 2))
            .unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).starts_with("ijklmnop\n"));
    }

    #[test]
    fn resizing_word_wrapped_text_keeps_the_word_being_read() {
        let mut renderer = Renderer::new(TestBackend::new(23, 6)).unwrap();
        let text = (0..100)
            .map(|i| format!("word{i:02}"))
            .collect::<Vec<_>>()
            .join(" ");
        renderer
            .draw_lines(&[vec![span("  "), span(text)]], &[], &[], (0, 0))
            .unwrap();
        renderer.history.top = Some(10);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let before = buffer_text(renderer.terminal.backend().buffer());
        let word = before.split_whitespace().next().unwrap();
        renderer.terminal.backend_mut().resize(14, 6);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let after = buffer_text(renderer.terminal.backend().buffer());
        assert!(after.lines().next().unwrap().contains(word));
    }

    #[test]
    fn resizing_the_input_keeps_history_and_removes_old_draft_rows() {
        let mut renderer = Renderer::new(TestBackend::new(20, 8)).unwrap();
        renderer
            .draw_lines(&[vec![span("saved")]], &[], &[], (0, 0))
            .unwrap();
        for height in [2, 6, 3, 8, 1] {
            let live = vec![vec![span("draft")]; height];
            renderer
                .draw_lines(&[], &[], &live, (height - 1, 3))
                .unwrap();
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
            .draw_lines(&[], &[vec![span("partial")]], &[], (0, 0))
            .unwrap();
        renderer
            .draw_lines(&[], &[vec![span("complete")]], &[], (0, 0))
            .unwrap();
        renderer
            .draw_lines(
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
    fn updating_a_task_preserves_the_output_line_being_read() {
        let mut renderer = Renderer::new(TestBackend::new(30, 8)).unwrap();
        let lines: Vec<_> = (0..40)
            .map(|i| vec![span(format!("output-{i:02}"))])
            .collect();
        let mut rows = vec![Row {
            key: (99, 0),
            text: vec![span("work")],
            right: Line::new(),
            action: Some(99),
            clipped: true,
        }];
        rows.extend(test_rows(&lines));
        renderer.set_work(&rows, 30, true);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        renderer.work.as_mut().unwrap().scroll(12);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let before = buffer_text(renderer.terminal.backend().buffer());
        let mut changed = vec![
            rows[0].clone(),
            Row {
                key: (100, 0),
                text: vec![span("new step")],
                right: Line::new(),
                action: Some(100),
                clipped: false,
            },
        ];
        changed.extend(rows.into_iter().skip(1));
        renderer.set_work(&changed, 30, true);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
    }

    #[test]
    fn compact_work_updates_keep_the_heading_and_the_reading_position() {
        let mut renderer = Renderer::new(TestBackend::new(30, 14)).unwrap();
        let mut rows = test_rows(
            &(0..40)
                .map(|i| vec![span(format!("output-{i:02}"))])
                .collect::<Vec<_>>(),
        );
        rows[0].action = Some(1);
        renderer.set_work(&rows, 30, false);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        renderer.work.as_mut().unwrap().scroll(10);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let before = buffer_text(renderer.terminal.backend().buffer());
        assert!(before.contains("output-00"));
        assert!(before.contains("output-11"));
        rows[39].text = vec![span("new output")];
        renderer.set_work(&rows, 30, false);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
        // A plan can expand the tree around an inspected call.
        renderer.set_work(&rows, 30, true);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
        renderer.terminal.backend_mut().resize(24, 14);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let resized = buffer_text(renderer.terminal.backend().buffer());
        assert!(resized.contains("output-00"));
        assert!(resized.contains("output-11"));
    }

    #[test]
    fn work_updates_do_not_take_focus_from_an_older_record() {
        let mut renderer = Renderer::new(TestBackend::new(30, 14)).unwrap();
        let rows = test_rows(&[vec![span("one")], vec![span("two")]]);
        renderer.set_work(&rows, 30, true);
        assert!(renderer.work_focused);
        renderer.work_focused = false;
        renderer.set_work(&rows, 30, true);
        assert!(!renderer.work_focused);
    }

    #[test]
    fn active_output_stays_visible_after_earlier_calls_unless_scrolled_manually() {
        let mut renderer = Renderer::new(TestBackend::new(40, 16)).unwrap();
        let mut rows: Vec<_> = (0..20)
            .map(|id| Row {
                key: (100 + id, 0),
                text: vec![span(format!("earlier-{id}"))],
                right: Line::new(),
                action: Some(100 + id),
                clipped: true,
            })
            .collect();
        let mut output = test_rows(
            &(0..20)
                .map(|i| vec![span(format!("output-{i:02}"))])
                .collect::<Vec<_>>(),
        );
        output[0].text = vec![span("current command")];
        output[0].action = Some(1);
        rows.extend(output);
        renderer.set_work(&rows, 40, true);
        renderer.work_current = Some(1);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let visible = buffer_text(renderer.terminal.backend().buffer());
        assert!(visible.contains("current command"));
        assert!(visible.contains("output-19"));

        renderer.work.as_mut().unwrap().scroll(-10);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let before = buffer_text(renderer.terminal.backend().buffer());
        rows.last_mut().unwrap().text = vec![span("new output")];
        renderer.set_work(&rows, 40, true);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
    }

    #[test]
    fn a_selected_call_stays_visible_below_long_step_notes_and_after_resize() {
        let mut renderer = Renderer::new(TestBackend::new(80, 30)).unwrap();
        let mut rows = vec![
            Row {
                key: (99, 0),
                text: vec![span("task")],
                right: Line::new(),
                action: Some(99),
                clipped: true,
            },
            Row {
                key: (98, 0),
                text: vec![span("step")],
                right: Line::new(),
                action: Some(98),
                clipped: false,
            },
            Row {
                key: (98, 1),
                text: vec![span("A long result from the step. ".repeat(10))],
                right: Line::new(),
                action: None,
                clipped: false,
            },
        ];
        let mut output = test_rows(&vec![vec![span("command output")]; 20]);
        output[0].text = vec![span("selected command")];
        output[0].action = Some(1);
        rows.extend(output);
        renderer.set_work(&rows, 80, true);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        renderer.work.as_mut().unwrap().select(1);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("selected command"));
        renderer.terminal.backend_mut().resize(45, 14);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("selected command"));
    }

    #[test]
    fn scrolling_a_log_keeps_its_command_visible() {
        let mut renderer = Renderer::new(TestBackend::new(30, 18)).unwrap();
        let mut rows = test_rows(
            &(0..30)
                .map(|i| vec![span(format!("output-{i:02}"))])
                .collect::<Vec<_>>(),
        );
        rows[0].text = vec![span("command")];
        rows[0].action = Some(1);
        rows.insert(
            0,
            Row {
                key: (99, 0),
                text: vec![span("task")],
                right: Line::new(),
                action: Some(99),
                clipped: true,
            },
        );
        renderer.set_work(&rows, 30, true);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        renderer.work.as_mut().unwrap().scroll(10);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let buffer = buffer_text(renderer.terminal.backend().buffer());
        assert_eq!(buffer.matches("command").count(), 1);
        assert!(buffer.contains("output-10"));
        assert_eq!(renderer.work.as_ref().unwrap().context, Some(1));
        renderer.work.as_mut().unwrap().scroll(isize::MIN);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let buffer = buffer_text(renderer.terminal.backend().buffer());
        assert_eq!(buffer.matches("command").count(), 1);
        assert_eq!(renderer.work.as_ref().unwrap().context, None);
    }

    #[test]
    fn expanding_a_record_above_the_view_keeps_the_conversation_in_place() {
        let mut renderer = Renderer::new(TestBackend::new(30, 8)).unwrap();
        let lines: Vec<_> = (0..40)
            .map(|i| vec![span(format!("entry-{i:02}"))])
            .collect();
        renderer.draw_lines(&lines, &[], &[], (0, 0)).unwrap();
        renderer.history.scroll(-10);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        let before = buffer_text(renderer.terminal.backend().buffer());
        renderer
            .history
            .replace(1, &test_rows(&vec![vec![span("detail")]; 30]));
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
        renderer.history.replace(1, &[]);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        assert_eq!(buffer_text(renderer.terminal.backend().buffer()), before);
    }

    fn test_rows(lines: &[Line]) -> Vec<Row> {
        lines
            .iter()
            .enumerate()
            .map(|(i, text)| Row {
                key: (1, i),
                text: text.clone(),
                right: Line::new(),
                action: None,
                clipped: false,
            })
            .collect()
    }

    #[test]
    fn a_drag_copies_wrapped_lines_whole_and_breaks_between_lines() {
        let mut renderer = Renderer::new(TestBackend::new(8, 6)).unwrap();
        let lines = vec![
            vec![span("one two")],
            vec![span("abcdefghijkl")],
            vec![span("end")],
        ];
        renderer.draw_lines(&lines, &[], &[], (0, 0)).unwrap();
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
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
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
    fn copying_a_streaming_reply_omits_margins_and_wrapped_indentation() {
        let mut renderer = Renderer::new(TestBackend::new(16, 10)).unwrap();
        renderer.inset = 2;
        let streaming = [vec![span("  alpha beta gamma delta")]];
        renderer
            .draw_lines(&[vec![span("before")]], &streaming, &[], (0, 0))
            .unwrap();
        let last = renderer.history.total - 1;
        let end = width(&renderer.history.streaming.last().unwrap().line) - 1;
        renderer.history.press(1, 4);
        renderer.history.drag(last, end + 2);
        let selection = renderer.history.selection.as_ref().unwrap();
        assert_eq!(
            renderer.history.selected_text(selection),
            "alpha beta gamma delta"
        );
        renderer.draw_lines(&[], &streaming, &[], (0, 0)).unwrap();
        let buffer = renderer.terminal.backend().buffer();
        assert!(buffer[(4, 1)].modifier.contains(Modifier::REVERSED));
        assert!(!buffer[(1, 1)].modifier.contains(Modifier::REVERSED));
    }

    /// A reply's Markdown as the shell adds it to the conversation.
    fn markdown(text: &str) -> Vec<Entry> {
        let (blocks, _) = crate::ui::tui::markdown::parse(text, true);
        blocks.into_iter().map(|block| block.entry(2)).collect()
    }

    #[test]
    fn copying_a_code_block_gives_its_code_alone() {
        let mut renderer = Renderer::new(TestBackend::new(24, 12)).unwrap();
        let reply =
            "Run **this**:\n```sh\nfor f in *.rs; do\n    wc -l \"$f\"\ndone\n```\nand wait";
        renderer
            .draw(&markdown(reply), &[], &[], (0, 0), None)
            .unwrap();
        let rows = renderer.history.rows.len();
        // From the rule at the head of the code to its last line, margins
        // and all.
        let code = Selection {
            anchor: (1, 0),
            head: (rows - 2, 23),
        };
        assert_eq!(
            renderer.history.selected_text(&code),
            "for f in *.rs; do\n    wc -l \"$f\"\ndone"
        );
        let all = Selection {
            anchor: (0, 0),
            head: (rows - 1, 23),
        };
        assert_eq!(
            renderer.history.selected_text(&all),
            "Run this:\nfor f in *.rs; do\n    wc -l \"$f\"\ndone\nand wait"
        );
    }

    #[test]
    fn resizing_lays_a_finished_reply_out_again() {
        let reply = "- an item of a list that is long enough to wrap\n\n\
                     | name | what it is |\n|---|---|\n| alpha | the first letter of them |\n\n\
                     ```\ncode stays\n```";
        let mut renderer = Renderer::new(TestBackend::new(60, 30)).unwrap();
        renderer
            .draw(&markdown(reply), &[], &[], (0, 0), None)
            .unwrap();
        let wide = renderer.history.rows.len();
        for columns in [24, 60] {
            renderer.terminal.backend_mut().resize(columns, 30);
            renderer.draw(&[], &[], &[], (0, 0), None).unwrap();
            let rows = &renderer.history.rows;
            assert!(rows.iter().all(|row| width(&row.line) <= columns as usize));
            let text = buffer_text(renderer.terminal.backend().buffer());
            for word in ["wrap", "alpha", "letter", "them", "code stays"] {
                assert!(text.contains(word), "{word} at {columns} columns:\n{text}");
            }
            // The table narrows to fit, and comes back when there is room.
            assert_eq!(rows.len() == wide, columns == 60);
        }
    }

    #[test]
    fn copying_scrolled_work_uses_its_offset_and_pinned_command() {
        let mut renderer = Renderer::new(TestBackend::new(24, 12)).unwrap();
        renderer.inset = 2;
        let mut rows = test_rows(&[vec![span("task")], vec![span("command")]]);
        rows[0].action = Some(10);
        rows[1].key = (20, 0);
        rows[1].action = Some(20);
        rows.extend((1..=8).map(|i| Row {
            key: (20, i),
            text: vec![span(format!("output-{i}"))],
            right: Line::new(),
            action: None,
            clipped: false,
        }));
        renderer.set_work(&rows, 20, true);
        renderer.work.as_mut().unwrap().top = Some(6);
        renderer
            .draw_lines(&[vec![span("conversation")]], &[], &[], (0, 0))
            .unwrap();
        let work = renderer.work.as_mut().unwrap();
        let y = work.area.y as usize;
        work.press(y + 2, 2);
        work.drag(y + 3, 9);
        assert_eq!(
            work.selected_text(work.selection.as_ref().unwrap()),
            "output-5\noutput-6"
        );
        work.press(y + 1, 2);
        work.drag(y + 1, 8);
        assert_eq!(
            work.selected_text(work.selection.as_ref().unwrap()),
            "command"
        );
        assert!(renderer.history.selection.is_none());
    }

    #[test]
    fn history_beyond_65535_rows_can_be_scrolled_to_the_start() {
        let mut renderer = Renderer::new(TestBackend::new(12, 4)).unwrap();
        let lines: Vec<_> = (0..70_000)
            .map(|i| vec![span(format!("entry-{i}"))])
            .collect();
        renderer.draw_lines(&lines, &[], &[], (0, 0)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).contains("entry-69999"));
        renderer.history.scroll(isize::MIN);
        renderer.draw_lines(&[], &[], &[], (0, 0)).unwrap();
        assert!(buffer_text(renderer.terminal.backend().buffer()).starts_with("entry-0\n"));
    }

    #[test]
    fn wrapping_keeps_graphemes_and_styles() {
        let mut renderer = Renderer::new(TestBackend::new(4, 4)).unwrap();
        let line = vec![span("ab界").light_red(), span("e\u{301}xyz").bold()];
        renderer.draw_lines(&[line], &[], &[], (0, 0)).unwrap();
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
            renderer.draw_lines(&[], &[], &live, (row, 2)).unwrap();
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

    #[test]
    fn a_drag_in_the_prompt_box_copies_multiline_and_wrapped_input_whole() {
        let mut renderer = Renderer::new(TestBackend::new(40, 5)).unwrap();
        renderer.inset = 2;
        let text = "one two\nthree four";
        renderer.draw_prompt(text, 20, (0, 0)).unwrap();
        let origin = renderer.prompt.as_ref().unwrap().origin;
        // Drag from the first content column of row 0 to the end of row 1.
        renderer.press(origin, 4);
        renderer.drag(origin + 1, 13);
        assert_eq!(renderer.release().as_deref(), Some("one two\nthree four"));
        assert!(renderer.has_selection());

        // Wrapped rows restore the spaces dropped at the wrap seam.
        let mut renderer = Renderer::new(TestBackend::new(30, 5)).unwrap();
        renderer
            .draw_prompt("alpha   beta gamma", 8, (0, 0))
            .unwrap();
        let origin = renderer.prompt.as_ref().unwrap().origin;
        renderer.press(origin, 2);
        renderer.drag(origin + 2, 7);
        assert_eq!(renderer.release().as_deref(), Some("alpha   beta gamma"));
        // Just the middle row.
        renderer.press(origin + 1, 2);
        renderer.drag(origin + 1, 5);
        assert_eq!(renderer.release().as_deref(), Some("beta"));
        // Starting past the end of row 0 does not prepend a wrap seam space.
        renderer.press(origin, 15);
        renderer.drag(origin + 1, 5);
        assert_eq!(renderer.release().as_deref(), Some("beta"));
    }

    #[test]
    fn a_click_or_empty_drag_in_the_prompt_leaves_no_selection() {
        let mut renderer = Renderer::new(TestBackend::new(30, 5)).unwrap();
        renderer.draw_prompt("one\ntwo", 20, (0, 0)).unwrap();
        let origin = renderer.prompt.as_ref().unwrap().origin;
        // Click without dragging clears selection on release.
        renderer.press(origin, 3);
        assert_eq!(renderer.release(), None);
        assert!(!renderer.has_selection());
        // Dragging only over the prefix copies nothing and clears selection.
        renderer.press(origin, 0);
        renderer.drag(origin, 1);
        assert_eq!(renderer.release(), None);
        assert!(!renderer.has_selection());
        // Dragging from row 0 into the prefix of row 1 omits a trailing newline.
        renderer.press(origin, 2);
        renderer.drag(origin + 1, 1);
        assert_eq!(renderer.release().as_deref(), Some("one"));
    }

    #[test]
    fn a_prompt_selection_preserves_combining_and_wide_graphemes() {
        let mut renderer = Renderer::new(TestBackend::new(30, 5)).unwrap();
        renderer.draw_prompt("e\u{301}界x", 20, (0, 0)).unwrap();
        let origin = renderer.prompt.as_ref().unwrap().origin;
        renderer.press(origin, 1);
        renderer.drag(origin, 2);
        assert_eq!(renderer.release().as_deref(), Some("e\u{301}"));
        renderer.press(origin, 2);
        renderer.drag(origin, 3);
        assert_eq!(renderer.release().as_deref(), Some("e\u{301}界"));
    }

    #[test]
    fn the_prompt_box_highlights_selected_cells_and_clips_to_short_and_narrow_screens() {
        let mut renderer = Renderer::new(TestBackend::new(30, 4)).unwrap();
        let text = "alpha beta gamma";
        renderer.draw_prompt(text, 8, (0, 0)).unwrap();
        let origin = renderer.prompt.as_ref().unwrap().origin;
        renderer.press(origin, 2);
        renderer.drag(origin + 2, 6);
        renderer.draw_prompt(text, 8, (0, 0)).unwrap();
        let buffer = renderer.terminal.backend().buffer();
        let reversed = |x, y| {
            buffer[(x, y)]
                .modifier
                .contains(ratatui::style::Modifier::REVERSED)
        };
        assert!(reversed(2, 1));
        assert!(reversed(2, 2) && reversed(5, 2) && !reversed(6, 2));
        assert!(reversed(2, 3) && reversed(6, 3) && !reversed(7, 3));
        assert!(!reversed(0, 1) && !reversed(1, 1));

        // Resizing clears the stale prompt selection and clips safely.
        renderer.terminal.backend_mut().resize(3, 2);
        renderer.draw_prompt("界\n界\n界", 1, (0, 0)).unwrap();
        assert!(!renderer.has_selection());
        let origin = renderer.prompt.as_ref().unwrap().origin;
        renderer.press(origin, 0);
        renderer.drag(origin + 5, 10);
        renderer.draw_prompt("界\n界\n界", 1, (0, 0)).unwrap();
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
