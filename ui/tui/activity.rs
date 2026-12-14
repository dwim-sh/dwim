//! One retained tree of tasks, steps, and calls, shown live above the input
//! and folded into the conversation when each task stops.

use std::{collections::BTreeMap, time::Instant};

use ratatui::style::Stylize;

use crate::tools::{
    bash::Progress,
    plan::{Plan, Step},
};

use super::screen::{self, Entry, Line, Row, Screen, span};

const TAIL: usize = 5;

#[derive(Default)]
pub struct Work {
    tasks: Vec<Task>,
    current: Option<usize>,
    next_id: usize,
}

impl Work {
    pub fn begin(&mut self, resume: bool) {
        if resume && let Some(task) = self.current_mut() {
            task.finished = false;
            task.archived = false;
            task.dirty = true;
            return;
        }
        if let Some(task) = self.current_mut() {
            task.finished = true;
            task.archived = true;
            task.dirty = true;
        }
        let id = allocate(&mut self.next_id);
        let earlier = allocate(&mut self.next_id);
        self.current = Some(self.tasks.len());
        self.tasks.push(Task::new(id, earlier));
    }

    pub fn plan(&mut self, plan: &Plan) {
        let Some(at) = self.current else { return };
        let task = &mut self.tasks[at];
        let had_plan = !task.plan.is_empty();
        let current = plan.under_way().map(|i| plan.steps()[i].id);
        for step in plan.steps() {
            if let Some(known) = task.steps.get_mut(&step.id) {
                known.step = step.clone();
            } else {
                let node = allocate(&mut self.next_id);
                task.steps.insert(
                    step.id,
                    StepView {
                        node,
                        step: step.clone(),
                        open: false,
                        added: had_plan,
                    },
                );
                if had_plan {
                    task.added.push(step.text.clone());
                }
            }
        }
        // An open call stays reachable if a plan arrives or its step moves.
        for tool in &task.tools {
            if tool.open && tool.step != current {
                task.expanded = true;
                if let Some(step) = tool.step.and_then(|id| task.steps.get_mut(&id)) {
                    step.open = true;
                } else {
                    task.before_open = true;
                }
            }
        }
        task.plan = plan.clone();
        if task.expanded {
            task.added.clear();
        }
        task.dirty = true;
    }

    pub fn call(&mut self, name: &str, detail: &str, verbose: bool) {
        if self.current.is_none() {
            self.begin(false);
        }
        let task = &mut self.tasks[self.current.unwrap()];
        let job = if name == "job" {
            detail
                .strip_prefix("job ")
                .or_else(|| detail.strip_prefix("stop job "))
                .and_then(|id| id.parse::<u64>().ok())
        } else {
            None
        };
        if let Some(at) =
            job.and_then(|job| task.tools.iter().position(|tool| tool.job == Some(job)))
        {
            task.tools[at].running = true;
            task.active = Some(at);
        } else {
            let id = allocate(&mut self.next_id);
            let step = task.plan.under_way().map(|i| task.plan.steps()[i].id);
            task.tools.push(Tool::new(id, step, name, detail, verbose));
            task.active = Some(task.tools.len() - 1);
        }
        if verbose {
            task.expanded = true;
        }
        task.dirty = true;
    }

    pub fn progress(&mut self, progress: &Progress) {
        if let Some(task) = self.current_mut()
            && let Some(at) = task.active
        {
            let tool = &mut task.tools[at];
            tool.tail = progress
                .tail
                .iter()
                .map(|line| (line.text.clone(), line.stderr))
                .collect();
            for output in &progress.output {
                tool.log.push(output.stderr, &output.bytes);
            }
            task.dirty = true;
        }
    }

    pub fn output(&mut self, output: &str) {
        let Some(task) = self.current_mut() else {
            return;
        };
        let Some(at) = task.active.take() else { return };
        task.tools[at].finish(output);
        task.dirty = true;
    }

    pub fn active(&self) -> bool {
        self.current.and_then(|i| self.tasks[i].active).is_some()
    }

    pub fn finish(&mut self, interrupted: bool) {
        if self.active() {
            self.output("error: interrupted before a result arrived");
        }
        if let Some(task) = self.current_mut() {
            task.finished = true;
            task.interrupted = interrupted;
            task.archived = !task.expanded && !task.tools.iter().any(|tool| tool.open);
            task.elapsed = task.started.elapsed().as_secs();
            task.dirty = true;
        }
    }

    pub fn available(&self) -> bool {
        self.tasks.iter().any(Task::visible)
    }

    pub fn live(&self) -> bool {
        self.current
            .is_some_and(|i| self.tasks[i].visible() && !self.tasks[i].archived)
    }

    pub fn expanded(&self) -> bool {
        self.latest().is_some_and(|task| task.expanded)
    }

    pub fn toggle(&mut self, id: Option<usize>) -> Option<usize> {
        let id = id.or_else(|| self.latest().map(|task| task.id));
        let id = id?;
        for task in &mut self.tasks {
            if task.id == id {
                task.expanded = !task.expanded;
                task.added.clear();
                if !task.expanded {
                    for tool in &mut task.tools {
                        tool.open = false;
                    }
                    if task.finished {
                        task.archived = true;
                    }
                }
            } else if task.earlier == id {
                task.before_open = !task.before_open;
            } else if let Some(step) = task.steps.values_mut().find(|step| step.node == id) {
                step.open = !step.open;
            } else if let Some(tool) = task.tools.iter_mut().find(|tool| tool.id == id) {
                tool.open = !tool.open;
            } else {
                continue;
            }
            if task.finished && !task.expanded && !task.tools.iter().any(|tool| tool.open) {
                task.archived = true;
            }
            task.dirty = true;
            break;
        }
        Some(id)
    }

    /// Opens the current call, or the latest call of the last task.
    pub fn open_tool(&mut self) -> Option<usize> {
        let task = self
            .tasks
            .iter_mut()
            .rev()
            .find(|task| !task.tools.is_empty())?;
        let at = task.active.unwrap_or(task.tools.len() - 1);
        let tool = &mut task.tools[at];
        tool.open = true;
        if let Some(step) = tool.step.and_then(|id| task.steps.get_mut(&id)) {
            step.open = true;
        } else {
            task.before_open = true;
        }
        task.expanded = true;
        task.added.clear();
        task.dirty = true;
        Some(tool.id)
    }

    /// Closes the innermost disclosure, leaving execution and the draft alone.
    pub fn close(&mut self, selected: Option<usize>) -> bool {
        let task = self.tasks.iter_mut().rev().find(|task| {
            selected.is_some_and(|id| task.contains(id))
                || task.expanded
                || task.tools.iter().any(|tool| tool.open)
        });
        let Some(task) = task else { return false };
        let tool = selected
            .and_then(|id| {
                task.tools
                    .iter()
                    .position(|tool| tool.id == id && tool.open)
            })
            .or_else(|| task.tools.iter().rposition(|tool| tool.open));
        if let Some(at) = tool {
            task.tools[at].open = false;
        } else if task.expanded {
            task.expanded = false;
            if task.finished {
                task.archived = true;
            }
        } else {
            return false;
        }
        if task.finished && !task.expanded && !task.tools.iter().any(|tool| tool.open) {
            task.archived = true;
        }
        task.dirty = true;
        true
    }

    /// Updates the reserved conversation records and the one live work area.
    pub fn sync(&mut self, screen: &mut Screen, pending: &mut Vec<Entry>, stale: bool) {
        let mut live = None;
        for (at, task) in self.tasks.iter_mut().enumerate() {
            if !task.visible() {
                continue;
            }
            if task.entry.is_none() {
                task.entry = Some(screen.block(&std::mem::take(pending)));
            }
            let current = self.current == Some(at);
            let stale = current && stale && !task.plan.is_empty();
            let elapsed = if task.finished {
                task.elapsed
            } else {
                task.started.elapsed().as_secs()
            };
            if task.dirty || task.elapsed != elapsed || task.stale != stale {
                task.elapsed = elapsed;
                task.stale = stale;
                task.rows = task.render();
                task.dirty = false;
            }
            if current && !task.archived {
                screen.update_block(task.entry.unwrap(), &[]);
                let current = if task.tools.iter().any(|tool| tool.open) {
                    None
                } else if let Some(at) = task.active {
                    Some(task.tools[at].id)
                } else if let Some(at) = task.plan.under_way() {
                    Some(task.steps[&task.plan.steps()[at].id].node)
                } else {
                    task.active.map(|at| task.tools[at].id)
                };
                live = Some((&task.rows[..], task.expanded, current));
            } else {
                screen.update_block(task.entry.unwrap(), &task.rows);
            }
        }
        match live {
            Some((rows, expanded, current)) => screen.work(Some(rows), expanded, current),
            None => screen.work(None, false, None),
        }
    }

    fn current_mut(&mut self) -> Option<&mut Task> {
        self.current.map(|i| &mut self.tasks[i])
    }

    fn latest(&self) -> Option<&Task> {
        self.tasks.iter().rev().find(|task| task.visible())
    }
}

struct Task {
    id: usize,
    earlier: usize,
    entry: Option<usize>,
    plan: Plan,
    steps: BTreeMap<usize, StepView>,
    tools: Vec<Tool>,
    active: Option<usize>,
    expanded: bool,
    before_open: bool,
    finished: bool,
    interrupted: bool,
    archived: bool,
    added: Vec<String>,
    started: Instant,
    elapsed: u64,
    stale: bool,
    dirty: bool,
    rows: Vec<Row>,
}

impl Task {
    fn new(id: usize, earlier: usize) -> Self {
        Self {
            id,
            earlier,
            entry: None,
            plan: Plan::default(),
            steps: BTreeMap::new(),
            tools: Vec::new(),
            active: None,
            expanded: false,
            before_open: false,
            finished: false,
            interrupted: false,
            archived: false,
            added: Vec::new(),
            started: Instant::now(),
            elapsed: 0,
            stale: false,
            dirty: true,
            rows: Vec::new(),
        }
    }

    fn visible(&self) -> bool {
        !self.tools.is_empty() || !self.steps.is_empty()
    }

    fn contains(&self, id: usize) -> bool {
        self.id == id
            || self.earlier == id
            || self.steps.values().any(|step| step.node == id)
            || self.tools.iter().any(|tool| tool.id == id)
    }

    fn render(&self) -> Vec<Row> {
        let current = self.plan.under_way().map(|at| &self.plan.steps()[at]);
        let live = self
            .active
            .or_else(|| self.tools.iter().rposition(|tool| tool.job.is_some()));
        let exploring = self.plan.is_empty() && !self.finished;
        let preview = live.or_else(|| {
            self.tools.len().checked_sub(1).filter(|&at| {
                !self.finished
                    && (exploring
                        || current.is_some_and(|step| self.tools[at].step == Some(step.id)))
            })
        });
        let count = if self.plan.is_empty() {
            plural(self.tools.len(), "call")
        } else {
            format!("{}/{} done", self.plan.done(), self.plan.steps().len())
        };
        let title = if self.interrupted {
            "Stopped".to_string()
        } else if self.finished {
            if !self.plan.is_empty() && !self.plan.finished() {
                format!("Paused · {count}")
            } else {
                format!(
                    "✓ {}",
                    if self.plan.is_empty() {
                        count.clone()
                    } else {
                        plural(self.plan.steps().len(), "step")
                    }
                )
            }
        } else if self.expanded {
            if self.plan.is_empty() {
                "Work so far"
            } else {
                "Steps"
            }
            .to_string()
        } else if let Some(step) = current {
            plain(&step.text)
        } else if let Some(at) = preview {
            self.tools[at].title.clone()
        } else {
            "Work".to_string()
        };
        let mut meta = if self.finished {
            elapsed(self.elapsed)
        } else if !self.plan.is_empty() || self.expanded {
            count
        } else if let Some(at) = preview {
            self.tools[at].metadata()
        } else {
            elapsed(self.elapsed)
        };
        let running = self
            .tools
            .iter()
            .filter(|tool| tool.running || tool.job.is_some())
            .count();
        if running > 1 && !self.finished {
            meta.push_str(&format!(" · {running} running"));
        }
        let mut title = span(title);
        if !self.expanded && exploring && preview.is_some() {
            title = if live.is_some() {
                title.light_yellow()
            } else {
                title.dark_gray()
            };
        } else if self.finished {
            title = title.dark_gray();
        }
        let title = if self.finished
            && let Some(text) = title.content.strip_prefix("✓ ")
        {
            vec![span("✓ ").green(), span(text).dark_gray()]
        } else {
            vec![title]
        };
        let mut root = heading(self.id, 0, self.expanded, title);
        root.right = vec![span(meta).dark_gray()];
        root.clipped = true;
        let mut rows = vec![root];
        if self.stale {
            rows.push(note(self.id, 1, 2, "Before your message"));
        }
        if !self.added.is_empty() && !self.expanded {
            rows.push(note(
                self.id,
                2,
                2,
                &format!(
                    "Added: {}",
                    self.added
                        .iter()
                        .map(|text| plain(text))
                        .collect::<Vec<_>>()
                        .join("; ")
                ),
            ));
        }
        if self.expanded {
            for step in self.plan.steps() {
                self.render_step(
                    &mut rows,
                    &self.steps[&step.id],
                    current.is_some_and(|current| current.id == step.id),
                );
            }
            for step in self
                .steps
                .values()
                .filter(|step| !self.plan.steps().iter().any(|live| live.id == step.step.id))
            {
                self.render_step(&mut rows, step, false);
            }
            if self.steps.is_empty() {
                for tool in &self.tools {
                    tool.render(&mut rows, 2);
                }
            } else if self.tools.iter().any(|tool| tool.step.is_none()) {
                let count = self.tools.iter().filter(|tool| tool.step.is_none()).count();
                rows.push(heading(
                    self.earlier,
                    2,
                    self.before_open,
                    vec![span(format!("Before steps · {}", plural(count, "call"))).dark_gray()],
                ));
                for tool in self.tools.iter().filter(|tool| tool.step.is_none()) {
                    if self.before_open || tool.open || tool.running || tool.job.is_some() {
                        tool.render(&mut rows, 4);
                    }
                }
            }
            if !self.plan.assumes().is_empty() {
                rows.push(note(self.id, 3, 2, "Assumptions"));
                for (i, assume) in self.plan.assumes().iter().enumerate() {
                    rows.push(note(self.id, 4 + i, 4, &plain(assume)));
                }
            }
        } else if !self.finished
            && let Some(at) = preview
        {
            if current.is_none() {
                self.tools[at].render_output(&mut rows, 4, exploring);
            } else {
                self.tools[at].render(&mut rows, 2);
            }
        }
        // Only an explicitly opened call stays visible after execution.
        if !self.expanded {
            for (at, tool) in self.tools.iter().enumerate() {
                if tool.open && (self.finished || preview != Some(at)) {
                    tool.render(&mut rows, 2);
                }
            }
        }
        if self.archived {
            for row in &mut rows {
                row.text.insert(0, span("  "));
            }
            rows.push(note(self.id, usize::MAX - 1, 0, ""));
        }
        rows
    }

    fn render_step(&self, rows: &mut Vec<Row>, view: &StepView, current: bool) {
        let step = &view.step;
        let retired = !self.plan.steps().iter().any(|live| live.id == step.id);
        let mark = if step.done {
            span("✓ ").green()
        } else if current {
            span("› ").yellow()
        } else {
            span("○ ").dark_gray()
        };
        let title = if current {
            span(plain(&step.text)).bold()
        } else {
            span(plain(&step.text)).dark_gray()
        };
        let mut text = vec![span("  "), mark, title];
        if view.added {
            text.push(span(" new").light_cyan());
        }
        if retired {
            text.push(span(" · set aside").dark_gray());
        }
        let mut right = Line::new();
        if step.done && !step.result.is_empty() {
            right.push(span(plain(&step.result)).dark_gray());
        }
        right.push(span(if view.open { " ▾" } else { " ▸" }).dark_gray());
        rows.push(Row {
            key: (view.node, 0),
            text,
            right,
            action: Some(view.node),
            clipped: false,
        });
        if view.open {
            let mut offset = 1;
            for line in step
                .result
                .lines()
                .chain(step.changed.iter().map(String::as_str))
            {
                rows.push(note(view.node, offset, 4, &screen::sanitize(line)));
                offset += 1;
            }
            if let Some(check) = &step.check {
                rows.push(note(
                    view.node,
                    offset,
                    4,
                    &format!("{} {}", if check.passed { "✓" } else { "✗" }, check.command),
                ));
            }
        }
        for tool in self.tools.iter().filter(|tool| tool.step == Some(step.id)) {
            if view.open || tool.open || tool.running || tool.job.is_some() {
                tool.render(rows, 4);
            }
        }
    }
}

struct StepView {
    node: usize,
    step: Step,
    open: bool,
    added: bool,
}

struct Tool {
    id: usize,
    step: Option<usize>,
    name: String,
    title: String,
    started: Instant,
    running: bool,
    open: bool,
    failed: bool,
    status: String,
    output: String,
    tail: Vec<(String, bool)>,
    log: Log,
    job: Option<u64>,
}

impl Tool {
    fn new(id: usize, step: Option<usize>, name: &str, detail: &str, open: bool) -> Self {
        let detail = screen::sanitize(detail).replace('\n', " ");
        let title = match name {
            "bash" => format!("$ {detail}"),
            "job" if !detail.is_empty() => detail,
            _ => format!("{name} {detail}").trim_end().to_string(),
        };
        Self {
            id,
            step,
            name: name.to_string(),
            title,
            started: Instant::now(),
            running: true,
            open,
            failed: false,
            status: String::new(),
            output: String::new(),
            tail: Vec::new(),
            log: Log::default(),
            job: None,
        }
    }

    fn finish(&mut self, output: &str) {
        self.output = screen::sanitize(output);
        (self.status, self.failed) = outcome(&self.name, &self.output);
        self.running = false;
        if let Some(after) = output.split("goes on as job ").nth(1) {
            self.job = after.split(':').next().and_then(|id| id.parse().ok());
        } else if output.lines().last().is_some_and(|line| {
            line.starts_with("[exit code ")
                || line.contains("interrupted")
                || line.starts_with("[killed by signal ")
        }) {
            self.job = None;
        }
    }

    fn metadata(&self) -> String {
        if self.running {
            elapsed(self.started.elapsed().as_secs())
        } else if let Some(job) = self.job {
            format!("job {job}")
        } else {
            self.status.trim_start_matches(" · ").to_string()
        }
    }

    fn render(&self, rows: &mut Vec<Row>, indent: usize) {
        let title = span(self.title.clone());
        let mut row = heading(
            self.id,
            indent,
            self.open,
            vec![if self.running || self.job.is_some() {
                title.light_yellow()
            } else {
                title.dark_gray()
            }],
        );
        row.right = vec![span(self.metadata()).dark_gray()];
        rows.push(row);
        self.render_output(rows, indent + 2, false);
    }

    fn render_output(&self, rows: &mut Vec<Row>, indent: usize, preview: bool) {
        if self.open {
            if self.log.lines.is_empty() {
                for (i, text) in self.output.lines().enumerate() {
                    rows.push(note(self.id, i + 1, indent, text));
                }
            } else {
                for (i, line) in self.log.lines.iter().enumerate() {
                    let text = screen::sanitize(&String::from_utf8_lossy(&line.bytes));
                    rows.push(output_line(self.id, i + 1, indent, &text, line.stderr));
                }
                if !self.running {
                    rows.push(note(
                        self.id,
                        usize::MAX - 10,
                        indent,
                        self.status.trim_start_matches(" · "),
                    ));
                }
                if self.output.contains("whole in ") {
                    for (i, line) in self
                        .output
                        .lines()
                        .filter(|line| line.contains("whole in "))
                        .enumerate()
                    {
                        rows.push(note(self.id, usize::MAX - 20 - i, indent, line));
                    }
                }
            }
        } else if preview && self.failed {
            for (i, line) in failure_preview(&self.output).into_iter().enumerate() {
                let mut row = note(self.id, usize::MAX - 100 - i, indent, &line);
                row.clipped = true;
                rows.push(row);
            }
        } else if preview && self.tail.is_empty() && !self.output.is_empty() {
            let lines: Vec<_> = self
                .output
                .lines()
                .filter(|line| !line.starts_with("[exit code ") && !line.starts_with("[lines "))
                .collect();
            for (i, line) in lines
                .iter()
                .enumerate()
                .skip(lines.len().saturating_sub(TAIL))
            {
                let mut row = note(self.id, i + 1, indent, line);
                row.clipped = true;
                rows.push(row);
            }
        } else if self.running || self.job.is_some() || preview {
            for (i, (text, stderr)) in self
                .tail
                .iter()
                .rev()
                .take(TAIL)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .enumerate()
            {
                let mut row = output_line(self.id, usize::MAX - 200 - i, indent, text, *stderr);
                row.clipped = true;
                rows.push(row);
            }
        }
        if self.running
            && self.tail.is_empty()
            && self.log.lines.is_empty()
            && (self.name == "bash" || self.name == "job")
        {
            rows.push(note(self.id, usize::MAX - 1, indent, "No output yet"));
        }
    }
}

#[derive(Default)]
struct Log {
    lines: Vec<OutputLine>,
    partial: [Option<usize>; 2],
    carriage: [bool; 2],
}

struct OutputLine {
    bytes: Vec<u8>,
    stderr: bool,
}

impl Log {
    fn push(&mut self, stderr: bool, bytes: &[u8]) {
        let stream = usize::from(stderr);
        for &byte in bytes {
            if byte == b'\n' {
                if self.partial[stream].take().is_none() {
                    self.lines.push(OutputLine {
                        bytes: Vec::new(),
                        stderr,
                    });
                }
                self.carriage[stream] = false;
                continue;
            }
            if byte == b'\r' {
                self.carriage[stream] = true;
                continue;
            }
            let at = *self.partial[stream].get_or_insert_with(|| {
                let at = self.lines.len();
                self.lines.push(OutputLine {
                    bytes: Vec::new(),
                    stderr,
                });
                at
            });
            if std::mem::take(&mut self.carriage[stream]) {
                self.lines[at].bytes.clear();
            }
            self.lines[at].bytes.push(byte);
        }
    }
}

fn allocate(next: &mut usize) -> usize {
    let id = *next;
    *next += 1;
    id
}

fn plain(text: &str) -> String {
    screen::sanitize(text)
        .replace('`', "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn plural(count: usize, word: &str) -> String {
    format!("{count} {word}{}", if count == 1 { "" } else { "s" })
}

fn elapsed(seconds: u64) -> String {
    if seconds < 60 {
        format!("{seconds}s")
    } else {
        format!("{}m {:02}s", seconds / 60, seconds % 60)
    }
}

fn heading(id: usize, indent: usize, open: bool, text: Line) -> Row {
    let mut line = vec![
        span(format!(
            "{}{} ",
            " ".repeat(indent),
            if open { "▾" } else { "▸" }
        ))
        .dark_gray(),
    ];
    line.extend(text);
    Row {
        key: (id, 0),
        text: line,
        right: Line::new(),
        action: Some(id),
        clipped: false,
    }
}

fn note(id: usize, offset: usize, indent: usize, text: &str) -> Row {
    let text = span(format!("{}{}", " ".repeat(indent), screen::sanitize(text)));
    Row {
        key: (id, offset),
        text: vec![text.dark_gray()],
        action: None,
        right: Line::new(),
        clipped: false,
    }
}

fn output_line(id: usize, offset: usize, indent: usize, text: &str, stderr: bool) -> Row {
    let mut row = note(id, offset, indent, text);
    if stderr {
        row.text = row.text.into_iter().map(|span| span.gray()).collect();
    }
    row
}

fn outcome(name: &str, output: &str) -> (String, bool) {
    let last = output.lines().last().unwrap_or_default();
    if name == "bash" || name == "job" {
        if let Some(code) = last
            .strip_prefix("[exit code ")
            .and_then(|code| code.strip_suffix(']'))
        {
            return if code == "0" {
                (" · ok".to_string(), false)
            } else {
                (format!(" · exit {code}"), true)
            };
        }
        if last.starts_with("[killed by signal ") || last.contains("interrupted") {
            return (" · interrupted".to_string(), true);
        }
        if last.starts_with("[still running ")
            || last.starts_with("[job ") && last.contains("running")
        {
            return (" · in background".to_string(), false);
        }
    }
    if output.starts_with("error:") {
        (" · failed".to_string(), true)
    } else {
        (String::new(), false)
    }
}

fn failure_preview(output: &str) -> Vec<String> {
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
        preview.push((*error).to_string());
    }
    let start = lines.len().saturating_sub(TAIL - preview.len());
    preview.extend(lines[start..].iter().map(|line| (*line).to_string()));
    preview
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fast_exploration_call_keeps_its_preview_until_the_next_call_or_plan() {
        let mut work = Work::default();
        work.begin(false);
        work.call("grep", "follow|scroll ui/tui/screen.rs", false);
        let first = work.tasks[0].tools[0].id;
        work.output("117: scroll\n135: follow\n214: append");
        let shown = |work: &Work, id| {
            work.tasks[0]
                .render()
                .iter()
                .any(|row| row.key.0 == id && row.key.1 > 0)
        };
        assert!(shown(&work, first));
        work.call("read", "ui/tui/screen.rs", false);
        assert!(!shown(&work, first));
        let second = work.tasks[0].tools[1].id;
        work.output("file content");
        assert!(shown(&work, second));
        let mut plan = Plan::default();
        plan.lay(vec!["Fix scrolling".into()], None);
        work.plan(&plan);
        assert!(!shown(&work, second));
        let task = &mut work.tasks[0];
        task.expanded = true;
        task.before_open = true;
        task.tools[0].open = true;
        assert!(shown(&work, first));
    }

    #[test]
    fn plan_arrival_keeps_an_inspected_call_and_revisions_keep_its_parent() {
        let mut work = Work::default();
        work.begin(false);
        work.call("bash", "find .", false);
        let before = work.open_tool().unwrap();
        work.output("a.rs\n[exit code 0]");
        let mut plan = Plan::default();
        plan.lay(vec!["Find cause".into(), "Fix it".into()], None);
        work.plan(&plan);
        assert!(work.tasks[0].before_open);
        assert!(
            work.tasks[0]
                .render()
                .iter()
                .any(|row| row.action == Some(before))
        );
        assert_eq!(work.tasks[0].tools[0].step, None);
        work.call("read", "a.rs", false);
        let original = work.tasks[0].tools[1].step.unwrap();
        work.output("source");
        plan.lay(vec!["Another approach".into(), "Fix it".into()], None);
        work.plan(&plan);
        assert_eq!(work.tasks[0].tools[1].step, Some(original));
        assert!(work.tasks[0].steps.contains_key(&original));
        assert!(!plan.steps().iter().any(|step| step.id == original));
        work.toggle(Some(work.tasks[0].steps[&original].node));
        let tool = work.tasks[0].tools[1].id;
        assert_eq!(
            work.tasks[0]
                .render()
                .iter()
                .filter(|row| row.action == Some(tool))
                .count(),
            1
        );
    }

    #[test]
    fn finishing_keeps_open_output_until_it_is_closed_and_keeps_old_tasks() {
        let mut work = Work::default();
        work.begin(false);
        work.call("bash", "echo one", false);
        work.output("one\n[exit code 0]");
        let id = work.open_tool().unwrap();
        work.finish(false);
        assert!(!work.tasks[0].archived);
        assert!(work.close(Some(id)));
        assert!(work.tasks[0].expanded);
        assert!(work.close(None));
        assert!(work.tasks[0].archived);
        work.begin(false);
        work.call("bash", "echo two", false);
        work.output("two\n[exit code 0]");
        work.toggle(Some(work.tasks[0].id));
        work.toggle(Some(id));
        assert!(work.tasks[0].tools[0].open);
        assert_eq!(work.tasks[0].tools[0].output, "one\n[exit code 0]");
        assert_eq!(work.tasks[1].tools.len(), 1);
    }

    #[test]
    fn an_open_call_stays_visible_when_it_finishes_in_the_compact_view() {
        let mut work = Work::default();
        work.begin(false);
        let mut plan = Plan::default();
        plan.lay(vec!["Test".into()], None);
        work.plan(&plan);
        work.call("bash", "cargo test", false);
        let id = work.tasks[0].tools[0].id;
        work.toggle(Some(id));
        work.output("output to inspect\n[exit code 0]");
        work.finish(false);
        assert!(work.tasks[0].render().iter().any(|row| row.key == (id, 1)));
        assert!(work.close(Some(id)));
        assert!(work.tasks[0].archived);
    }

    #[test]
    fn finished_failures_fold_when_the_agent_moves_on_and_remain_inspectable() {
        for planned in [false, true] {
            let mut work = Work::default();
            work.begin(false);
            let mut plan = Plan::default();
            if planned {
                plan.lay(vec!["Check the pull request".into()], None);
                work.plan(&plan);
            }
            for i in 0..4 {
                work.call("bash", &format!("gh pr view --unknown-{i}"), false);
                work.output(&format!("unknown flag: --unknown-{i}\n[exit code 1]"));
            }
            work.call("bash", "gh pr view --json title", false);
            let task = &work.tasks[0];
            let rows = task.render();
            for failed in &task.tools[..4] {
                assert!(!rows.iter().any(|row| row.key.0 == failed.id));
            }
            assert!(
                rows.iter()
                    .flat_map(|row| &row.text)
                    .any(|span| { span.content.contains(&task.tools[4].title) })
            );
            work.output("{\"title\":\"Fix scrolling\"}\n[exit code 0]");
            plan.finish("checked");
            work.plan(&plan);
            work.finish(false);
            assert!(work.tasks[0].archived);

            work.toggle(None);
            if planned {
                let step = work.tasks[0].steps.values().next().unwrap().node;
                work.toggle(Some(step));
            }
            let failed = work.tasks[0].tools[0].id;
            work.toggle(Some(failed));
            assert!(
                work.tasks[0]
                    .render()
                    .iter()
                    .any(|row| row.key == (failed, 1))
            );
            assert!(work.tasks[0].tools[0].output.contains("--unknown-0"));
            assert!(work.tasks[0].tools[0].failed);
        }
    }

    #[test]
    fn a_job_keeps_its_original_step_and_output_when_waited_on_later() {
        let mut work = Work::default();
        work.begin(false);
        let mut plan = Plan::default();
        plan.lay(vec!["Start".into(), "Wait".into()], None);
        work.plan(&plan);
        work.call("bash", "slow command", false);
        let parent = work.tasks[0].tools[0].step;
        work.output("[still running after 1 s, goes on as job 3: wait for it]");
        plan.finish("started");
        work.plan(&plan);
        work.call("job", "job 3", false);
        assert_eq!(work.tasks[0].tools.len(), 1);
        assert_eq!(work.tasks[0].tools[0].step, parent);
        work.output("done\n[exit code 0]");
        assert!(work.tasks[0].tools[0].job.is_none());
    }

    #[test]
    fn streamed_output_keeps_split_characters_partial_lines_and_streams() {
        let mut log = Log::default();
        log.push(false, b"first\n\xc3");
        log.push(true, b"warning\n");
        log.push(false, b"\xa9\r\nprogress 1\rprogress 2\n");
        let lines: Vec<_> = log
            .lines
            .iter()
            .map(|line| (String::from_utf8(line.bytes.clone()).unwrap(), line.stderr))
            .collect();
        assert_eq!(
            lines,
            vec![
                ("first".into(), false),
                ("é".into(), false),
                ("warning".into(), true),
                ("progress 2".into(), false)
            ]
        );
    }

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
        assert!(preview.iter().any(|line| line.contains("missing input")));
        assert!(preview.iter().any(|line| line.contains("exit code 1")));
    }
}
