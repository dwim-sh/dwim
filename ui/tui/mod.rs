//! The shell: an input box at the bottom of the terminal, with the model
//! answering above it. The model runs on a thread of its own so the screen
//! stays responsive while it downloads, loads, and generates.

mod activity;
mod markdown;
mod picker;
mod providers;
pub mod screen;
mod shell;
mod slash;
mod view;
mod welcome;

use std::{
    env,
    error::Error,
    mem,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

use crossterm::event::{
    self, Event as Key, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind,
};
use ratatui::{layout::Rect, style::Stylize, text::Span};

use crate::{
    harness::{self, Event, Transcript},
    model::{Device, Model, Size},
    providers::{
        Auth, Kind,
        dwim::{self, Left},
        endpoint, keys, openai,
        openrouter::{self, login::Login},
    },
    skills::{self, Found},
    sys::browser,
    tools::plan::Plan,
    ui::{
        config::{self, Config},
        report::{Need, Report, State},
        session::{self, Settings},
        tilde,
        worker::{Reply, Request, Worker},
    },
};

use picker::{Logins, OnExit, Picker, Providers};
use screen::{Entry, Input, Line, Screen, span};
use shell::Jobs;
use slash::Command;
use view::Segment;
use welcome::{Entered, Fetched, Step, Welcome};

/// How often the screen is redrawn while the model is busy, to animate the
/// spinner.
const TICK: Duration = Duration::from_millis(80);

/// Runs the shell until the user quits, showing thinking and expanding
/// new tool entries if `verbose` is set, or once /verbose is used, and
/// keeping a transcript of the session in `transcript`, or a new file in
/// the user's state directory. The first time dwim is used, with no
/// provider named on the command line, the shell opens on a welcome in
/// place of the screen, which asks where the model is to run, and loads
/// none until it is told.
pub fn run(
    mut settings: Settings,
    verbose: bool,
    transcript: Option<&Path>,
) -> Result<(), Box<dyn Error>> {
    let log = Transcript::open(transcript)?;
    let transcript = log.path().map(Path::to_path_buf);
    // The user's own server is asked what it serves, unless the command
    // line named the model, and what it said is shown in the conversation.
    let served_note = session::follow_server(&mut settings);
    let model = settings.model;
    let first_run = settings.provider.is_none() && session::first_run();
    let provider = if first_run {
        None
    } else {
        session::provider(settings.provider, model)?
    };
    let context = settings.context.unwrap_or(openai::DEFAULT_CONTEXT);
    let device = settings.device;
    let thinking_budget = settings.thinking_budget;
    let served = settings.served.as_ref().and_then(|served| served.model);
    let shell = settings.shell.clone();
    let cwd = env::current_dir().unwrap_or_default();
    let found = skills::find(&cwd);
    settings.skills = found.skills.clone();
    let worker = Worker::spawn(settings, log, first_run);
    // The terminal is titled with the directory's name, which tells one
    // session from another on a row of tabs.
    let place = match cwd.file_name() {
        Some(name) => name.to_string_lossy().into_owned(),
        None => tilde(&cwd),
    };

    let mut app = App {
        screen: Screen::new(&format!("dwim · {place}"))?,
        model,
        provider,
        served,
        context,
        device,
        device_name: None,
        size: None,
        transcript,
        cwd,
        skills: found,
        input: Input::default(),
        picker: None,
        providers: None,
        logins: None,
        on_exit: None,
        stop_server: None,
        key_entry: None,
        signin: None,
        welcome: None,
        said: None,
        fetching: None,
        first_run,
        history: Vec::new(),
        recalled: None,
        status: match provider {
            Some(_) => Status::Connecting(Instant::now()),
            None => Status::Idle,
        },
        ready: false,
        started: Instant::now(),
        loading: Duration::ZERO,
        stats: harness::Stats::default(),
        reply: String::new(),
        segment: Segment::Text,
        reply_width: 0,
        committed: 0,
        interrupted: false,
        call: String::new(),
        verbose,
        thinking_budget,
        auto: false,
        plan: Plan::default(),
        details_button: None,
        work: activity::Work::default(),
        redirect: None,
        unheeded: false,
        message: String::new(),
        answering: false,
        unseen: None,
        lines: Vec::new(),
        blank: false,
        shell_jobs: Jobs::new(),
        shell_mode: false,
        shell,
        worker,
        mouse_released: false,
    };
    if first_run {
        app.welcome = Some(providers::welcome(|kind| app.model_at(kind)));
    } else if provider.is_none() {
        let config = Config::load()?;
        let (columns, _) = app.screen.size();
        let lines = view::nowhere(
            &session::nowhere(model, &config),
            openrouter::key().is_some(),
            columns,
        );
        app.say(&lines);
    }
    if let Some(note) = served_note {
        for line in note.lines() {
            app.say(&[vec![span(format!("● {line}")).dark_gray()]]);
        }
    }
    let result = app.run();
    let transcript = app.transcript.clone();
    // A command still running is stopped, with what it started, so that it
    // does not go on behind the shell that was quit.
    app.shell_jobs.stop_all();
    for _ in 0..40 {
        // Drain what the commands report as they are stopped, and wait
        // for them, so they do not go on behind the shell that quit.
        app.shell_jobs.poll();
        if !app.shell_jobs.any() {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    // The dwim server is stopped once the session is gone from it, if it
    // is to be: how many sessions it has is asked while this one is still
    // there, to tell this one's end from another's staying.
    let sessions = if app.stops_server() {
        dwim::running().map(|server| server.sessions)
    } else {
        None
    };
    // With no more messages to answer, and the turn in progress stopped,
    // the model's thread ends the transcript; while the model is still
    // loading, there is no transcript to end. The screen is gone by the
    // time the worker is taken from the app, so what is said from here on
    // is said on the plain terminal.
    let ready = app.ready;
    app.into_worker().finish(ready);
    if let Some(sessions) = sessions {
        match dwim::stop_unused(sessions) {
            // Another session is on the server, which is that one's to
            // stop when it exits.
            Ok(Left::Running) => {}
            Ok(Left::Stopped) => println!("Stopped the dwim server"),
            Ok(Left::Stopping) => {
                println!("The dwim server stops once it is done with what it is on")
            }
            Err(e) => eprintln!("The dwim server is not stopped: {e}"),
        }
    }
    if let Some(path) = transcript {
        println!("Transcript in {}", tilde(&path));
    }
    result
}

/// A key to a provider, or the address of the user's own server, being typed
/// or pasted in.
struct KeyEntry {
    provider: Kind,
    /// The key, or the address, so far.
    key: String,
    /// What was wrong with the last thing pasted, if it was not taken.
    refused: Option<String>,
    address: bool,
}

impl KeyEntry {
    /// Adds `text`, as pasted, to the key, unless it is not a key or part
    /// of one: a key has no spaces in it, and what does is something
    /// else the clipboard had, which is said instead, since the key is
    /// shown mostly hidden and would be kept unseen.
    fn paste(&mut self, text: &str) {
        let text = text.trim();
        if text.contains(char::is_whitespace) {
            self.refused = Some(format!(
                "That was not {}: the {} characters pasted have spaces in them",
                if self.address { "an address" } else { "a key" },
                text.chars().count()
            ));
        } else {
            self.key.push_str(text);
            self.refused = None;
        }
    }

    /// What is asked for: where the server answers, or where a key to the
    /// host is made.
    fn hint(&self) -> String {
        if self.address {
            return "Where it answers the chat completions API, as http://localhost:8080"
                .to_string();
        }
        match self.provider.auth() {
            Auth::Endpoint => {
                "Paste the key the server takes, or enter to go on without one".to_string()
            }
            Auth::ApiKey { hint, .. } => hint.to_string(),
            Auth::OAuth { .. } | Auth::None => "Paste a key made in its settings".to_string(),
        }
    }

    /// The entry as rows, and which of them the cursor is on: whose key
    /// it is, where one is made, and the key so far, hidden but for how
    /// it starts and ends, with how long it is, and what was wrong with
    /// the last thing pasted if it was not taken.
    fn rows(&self) -> (Vec<Line>, usize) {
        const SHOWN: usize = 4;
        if self.address {
            let mut rows = vec![
                vec![span("  Your server").bold()],
                Line::new(),
                vec![span(format!("  {}", self.hint())).dark_gray()],
                Line::new(),
                vec![span(format!("  › {}", self.key))],
            ];
            if let Some(refused) = &self.refused {
                rows.push(Line::new());
                rows.push(vec![span(format!("  {refused}")).yellow()]);
            }
            return (rows, 4);
        }
        // A key long enough to hide most of shows how it starts as well,
        // which is where a host's keys are alike.
        let length = self.key.chars().count();
        let start = if length >= 4 * SHOWN { SHOWN } else { 0 };
        let hidden = length.saturating_sub(start + SHOWN);
        let first: String = self.key.chars().take(start).collect();
        let last: String = self.key.chars().skip(start + hidden).collect();
        let mut key = vec![span(format!("  › {first}{}{last}", "•".repeat(hidden)))];
        if length > 0 {
            key.push(span(format!("  {length} characters")).dark_gray());
        }
        let mut rows = vec![
            vec![span(format!("  Key to {}", self.provider.name())).bold()],
            Line::new(),
            vec![span(format!("  {}", self.hint())).dark_gray()],
            Line::new(),
            key,
        ];
        if let Some(refused) = &self.refused {
            rows.push(Line::new());
            rows.push(vec![span(format!("  {refused}")).yellow()]);
        }
        (rows, 4)
    }
}

/// A sign-in to OpenRouter under way.
struct Signin {
    /// The address that sends the browser to OpenRouter, and whether the
    /// browser was opened at it.
    url: String,
    opened: bool,
    since: Instant,
    /// Set to call the sign-in off, which dropping it does.
    cancelled: Arc<AtomicBool>,
    /// The key, once the user has agreed in the browser, or why there is
    /// none.
    key: Receiver<Result<Option<String>, String>>,
}

impl Signin {
    /// The sign-in as rows, and which of them the cursor is on: what it
    /// waits for, and where to go if the browser is not there.
    fn rows(&self) -> (Vec<Line>, usize) {
        const SPINNER: [&str; 4] = ["◐", "◓", "◑", "◒"];
        let frame = SPINNER[(self.since.elapsed().as_millis() / 150) as usize % SPINNER.len()];
        let go = if self.opened {
            "If the browser did not open, go to "
        } else {
            "Open your browser at "
        };
        let rows = vec![
            vec![span("  Sign in to OpenRouter").bold()],
            Line::new(),
            vec![
                span(format!(
                    "  {frame} Waiting for you to agree in the browser…"
                )),
                span(format!(" {}s", self.since.elapsed().as_secs())).dark_gray(),
            ],
            vec![
                span(format!("    {go}")).dark_gray(),
                span(&self.url).underlined(),
            ],
            Line::new(),
            vec![
                span("    OpenRouter makes a key for dwim, which is kept on this machine")
                    .dark_gray(),
            ],
        ];
        (rows, 2)
    }
}

impl Drop for Signin {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

/// A download of a model's weights under way, started from the welcome.
struct Fetching {
    model: Model,
    /// When it started, and how many bytes of the weights were here by
    /// its first report, which tell how fast it goes.
    since: Instant,
    first: Option<u64>,
    /// How the download goes, or why it failed: hung up on once it is
    /// over.
    progress: Receiver<Result<session::Status, String>>,
}

/// What the model is doing.
enum Status {
    /// Downloading one of the model's files, since when: how many bytes so
    /// far, out of how many if that is known.
    Downloading {
        since: Instant,
        file: String,
        done: u64,
        total: Option<u64>,
    },
    /// Reaching the server, since when.
    Connecting(Instant),
    /// Waiting for a server that is not as asked for to go, since when.
    Restarting(Instant),
    /// Waiting for the server to start up, since when: how many of the
    /// model's tensors it has loaded so far, out of how many, once it says.
    Starting {
        since: Instant,
        done: usize,
        total: usize,
    },
    /// Opening a session on the server, since when.
    Opening(Instant),
    /// Reading the system prompt, since when: how many of its tokens so
    /// far, out of how many.
    Prompting {
        since: Instant,
        read: usize,
        total: usize,
    },
    Idle,
    /// Moving the conversation to another model, since when.
    Switching(Instant),
    /// Reading the prompt, before the first token of the reply.
    Reading(Instant),
    /// Running a tool the model called: the model has nothing
    /// to do until the tool's output arrives.
    Running(Instant),
    /// Waiting for the model, which another session has, since when.
    Waiting(Instant),
    Generating {
        start: Instant,
        tokens: usize,
    },
}

struct App {
    screen: Screen,
    /// The model, where it runs, if anywhere yet, and the tokens
    /// of conversation a session at a provider has room for.
    model: Model,
    provider: Option<Kind>,
    served: Option<Model>,
    context: usize,
    /// The kind of device the model runs on, and its name once it is open.
    device: Device,
    device_name: Option<String>,
    /// The room the model has for conversation, once it is sized.
    size: Option<Size>,
    /// Where the transcript is kept, if one is.
    transcript: Option<PathBuf>,
    cwd: PathBuf,
    /// Project skills found under `.agents/skills/` when the shell started.
    skills: Found,
    input: Input,
    /// The model picker, while it is open in place of the input box.
    picker: Option<Picker>,
    /// The provider picker, while it is open in place of the input box.
    providers: Option<Providers>,
    /// The sign-in picker, while it is open in place of the input box.
    logins: Option<Logins>,
    /// Whether the dwim server is to be stopped when the shell exits,
    /// while that is asked in place of the input box.
    on_exit: Option<OnExit>,
    /// The answer to that, once it is given: the shell quits on it.
    stop_server: Option<bool>,
    /// A key being entered, while it is in place of the input box.
    key_entry: Option<KeyEntry>,
    /// The sign-in to OpenRouter under way, shown in place of the input
    /// box.
    signin: Option<Signin>,
    /// The welcome of the first run, while it is open in place of the
    /// screen: a sign-in it started is shown in it.
    welcome: Option<Welcome>,
    /// The last thing said while the welcome hides the conversation,
    /// shown in it until the next key.
    said: Option<Line>,
    /// The download of weights the welcome started, while it goes on.
    fetching: Option<Fetching>,
    /// Whether dwim is used for the first time, and no provider is picked
    /// yet: the first one picked is kept, as `/model`'s pick is.
    first_run: bool,
    /// Messages sent so far, and which one is recalled into the input.
    history: Vec<String>,
    recalled: Option<usize>,
    status: Status,
    /// Whether the model is loaded, and the session ready for a message.
    /// Until it is, the slash commands that need no session still work,
    /// and `/model` picks another model to load instead.
    ready: bool,
    /// When the shell started, how long loading the model took, and where
    /// the conversation's time has gone, as of the last reply.
    started: Instant,
    loading: Duration,
    stats: harness::Stats,
    /// The part of the reply being generated, which part it is, the width
    /// a thought or a note is wrapped at, and how many of the part's
    /// entries are in the history.
    reply: String,
    segment: Segment,
    reply_width: usize,
    committed: usize,
    interrupted: bool,
    /// The name of the tool last called, whose output comes next.
    call: String,
    /// Whether thinking is shown and new tool entries start expanded.
    verbose: bool,
    /// Most tokens of a thought, if they are limited, as the harness last
    /// said.
    thinking_budget: Option<usize>,
    /// Whether auto mode is on, as the harness last said.
    auto: bool,
    /// The plan of the work, as the harness last reported it.
    plan: Plan,
    /// Where the footer expands or collapses work details.
    details_button: Option<Rect>,
    /// Tasks and their calls, retained together for live and later inspection.
    work: activity::Work,
    /// What the user wrote while the model worked: the model is stopped
    /// for it, and it is sent once the turn has ended.
    redirect: Option<String>,
    /// Whether the model has yet to answer the user's last message: until
    /// it calls plan, which it is told to do first, or the turn ends, the
    /// plan shown is from before the message. Another call says nothing of
    /// whether the message was taken in: the model may go on with the step
    /// it was at as if there were none.
    unheeded: bool,
    /// The message the model is answering, or the one it last answered,
    /// and whether the turn under way answers a message rather than doing
    /// what a command asks.
    message: String,
    answering: bool,
    /// How the last turn ended, done or with an error, until the user is
    /// back at the keyboard: what the terminal is told meanwhile.
    unseen: Option<Report>,
    /// Lines waiting to join the conversation, and whether the last line
    /// added to it was blank.
    lines: Vec<Entry>,
    blank: bool,
    /// Direct shell commands in flight, as `!` lines or shell mode runs
    /// them.
    shell_jobs: Jobs,
    /// Whether shell mode is on, as `!` at an empty prompt toggles it:
    /// every line the user types is then a command, not a message to the
    /// model.
    shell_mode: bool,
    /// The program direct commands run through, as the model's do.
    shell: Option<PathBuf>,
    worker: Worker,
    /// Whether the mouse has been handed back to the terminal, so that its
    /// own menus and selections work after a right-click: the next event is
    /// swallowed, so a menu's Escape does not interrupt a turn.
    mouse_released: bool,
}

/// Whether an event arriving while the mouse has been handed back to the
/// terminal is swallowed: anything but a paste is the terminal's answer
/// to the hand-over — a menu closing, a click — so a menu's Escape does
/// not interrupt a turn.
fn handoff_swallows(input: &Key) -> bool {
    !matches!(input, Key::Paste(_))
}

impl App {
    /// Closes the screen, leaving the model's thread.
    fn into_worker(self) -> Worker {
        self.worker
    }

    fn run(&mut self) -> Result<(), Box<dyn Error>> {
        let mut dirty = true;
        loop {
            if dirty
                || !matches!(self.status, Status::Idle)
                || self.signin.is_some()
                || self.fetching.is_some()
                || self.welcome.is_some()
            {
                self.draw()?;
                dirty = false;
            }
            self.screen.report(&self.report());
            if event::poll(TICK)? {
                let input = event::read()?;
                if self.mouse_released {
                    // The event that closed the terminal's menu or pasted
                    // back is the terminal's answer to handing the mouse
                    // over: take the mouse back, and swallow the event but
                    // for a paste, so a menu's Escape does not interrupt a
                    // turn.
                    let _ = self.screen.capture_mouse();
                    self.mouse_released = false;
                    self.unseen = None;
                    if handoff_swallows(&input) {
                        dirty = true;
                        continue;
                    }
                }
                // A key, a paste, or a click is the user back at the
                // keyboard, who has seen how the last turn ended.
                if match &input {
                    Key::Key(key) => key.kind != KeyEventKind::Release,
                    Key::Paste(_) => true,
                    Key::Mouse(mouse) => mouse.kind != MouseEventKind::Moved,
                    _ => false,
                } {
                    self.unseen = None;
                }
                match input {
                    Key::Key(key) if key.kind != KeyEventKind::Release => {
                        // Dragging already copied the text. Ctrl+C after
                        // that only clears the highlight, without quitting.
                        let copied = self.screen.has_selection()
                            && key.modifiers.contains(KeyModifiers::CONTROL)
                            && matches!(key.code, KeyCode::Char('c' | 'C'));
                        self.screen.clear_selection();
                        self.said = None;
                        if !copied && self.key(key) {
                            return Ok(());
                        }
                    }
                    Key::Paste(text) => {
                        self.screen.clear_selection();
                        match &mut self.key_entry {
                            Some(entry) => entry.paste(&screen::sanitize(&text)),
                            None => self.input.insert(&screen::sanitize(&text)),
                        }
                    }
                    Key::Mouse(mouse) => match mouse.kind {
                        MouseEventKind::ScrollUp => self.scroll(false, mouse.row as usize),
                        MouseEventKind::ScrollDown => self.scroll(true, mouse.row as usize),
                        MouseEventKind::Down(MouseButton::Right) => {
                            // The terminal's own right-click menu pastes,
                            // and Shift-drag selects with the terminal's own
                            // selection: hand the mouse back to the terminal
                            // for a moment.
                            let _ = self.screen.release_mouse_capture();
                            self.mouse_released = true;
                        }
                        MouseEventKind::Down(MouseButton::Left)
                            if mouse.modifiers.contains(KeyModifiers::SHIFT) =>
                        {
                            // Shift-drag uses the terminal's own selection.
                            let _ = self.screen.release_mouse_capture();
                            self.mouse_released = true;
                        }
                        MouseEventKind::Down(MouseButton::Left) => {
                            self.screen.press(mouse.row as usize, mouse.column as usize);
                        }
                        MouseEventKind::Drag(MouseButton::Left) => {
                            self.screen.drag(mouse.row as usize, mouse.column as usize);
                        }
                        MouseEventKind::Up(MouseButton::Left) if self.screen.release() => {
                            if self.details_button.is_some_and(|button| {
                                button.contains((mouse.column, mouse.row).into())
                            }) {
                                self.toggle_details();
                            } else {
                                if let Some(id) = self.screen.hit(mouse.row as usize) {
                                    self.work.toggle(Some(id));
                                    self.sync_work();
                                    self.screen.focus(id);
                                }
                            }
                        }
                        _ => {}
                    },
                    _ => {}
                }
                dirty = true;
            }
            loop {
                match self.worker.try_recv() {
                    Ok(reply) => self.reply(reply)?,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        return Err("the model stopped unexpectedly".into());
                    }
                }
                dirty = true;
            }
            let (progress, finished) = self.shell_jobs.poll();
            for (command, result, shell) in finished {
                self.say_command(&command, &result, shell);
            }
            dirty |= progress || self.shell_jobs.any();
            dirty |= self.signed_in();
            dirty |= self.fetched();
        }
    }

    /// Scrolls the area under the pointer, or moves through the open picker.
    fn scroll(&mut self, down: bool, row: usize) {
        if let Some(picker) = &mut self.picker {
            picker.step(down);
        } else if let Some(providers) = &mut self.providers {
            providers.step(down);
        } else if let Some(logins) = &mut self.logins {
            logins.step(down);
        } else if let Some(on_exit) = &mut self.on_exit {
            on_exit.step(down);
        } else if let Some(welcome) = &mut self.welcome {
            welcome.step(down);
        } else {
            self.screen.scroll_at(row, if down { 3 } else { -3 });
        }
    }

    /// Handles a key press, returning whether to quit.
    fn key(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let busy = !matches!(self.status, Status::Idle);
        match key.code {
            KeyCode::PageUp => self.screen.page(false),
            KeyCode::PageDown => self.screen.page(true),
            KeyCode::Home if ctrl => self.screen.oldest(),
            KeyCode::End if ctrl => self.screen.follow(),
            _ => return self.input_key(key, ctrl, busy),
        }
        false
    }

    fn input_key(&mut self, key: KeyEvent, ctrl: bool, busy: bool) -> bool {
        if self.on_exit.is_some() {
            return self.pick_on_exit(key);
        }
        if self.picker.is_some() {
            self.pick(key);
            return false;
        }
        if self.providers.is_some() {
            self.pick_provider(key);
            return false;
        }
        if self.logins.is_some() {
            self.pick_login(key);
            return false;
        }
        if self.key_entry.is_some() {
            self.enter_key(key);
            return false;
        }
        if self.signin.is_some() {
            if key.code == KeyCode::Esc || (ctrl && key.code == KeyCode::Char('c')) {
                self.signin = None;
                self.say(&view::notice("Sign-in to OpenRouter cancelled"));
            }
            return false;
        }
        if self.welcome.is_some() {
            self.pick_first(key);
            return false;
        }
        if ctrl && key.code == KeyCode::Char('o') {
            self.toggle_details();
            return false;
        }
        if key.code == KeyCode::Esc && self.work.close(self.screen.selected()) {
            self.screen.leave_selection();
            self.sync_work();
            return false;
        }
        if ctrl && key.code == KeyCode::Char('t') {
            if let Some(id) = self.work.open_tool() {
                self.sync_work();
                self.screen.focus(id);
            }
            return false;
        }
        if let Some(selected) = self.screen.selected() {
            match key.code {
                KeyCode::Up => self.screen.step_selection(false),
                KeyCode::Down => self.screen.step_selection(true),
                KeyCode::Enter | KeyCode::Char(' ') => {
                    self.work.toggle(Some(selected));
                    self.sync_work();
                }
                KeyCode::Esc => self.screen.leave_selection(),
                _ => {
                    self.screen.leave_selection();
                    return self.input_key(key, ctrl, busy);
                }
            }
            return false;
        }
        // A `!` at an empty prompt switches to shell mode, and back out of
        // it: every line typed next is a command, not a message to the
        // model. The `!` is not typed into the draft.
        if !ctrl && key.code == KeyCode::Char('!') && self.input.text().trim().is_empty() {
            self.shell_mode = !self.shell_mode;
            return false;
        }
        match key.code {
            KeyCode::Char('c') if ctrl => {
                if self.shell_mode && self.shell_jobs.any() {
                    // Shell mode: the foreground command is stopped, the
                    // way the model's command is when the turn is
                    // interrupted. One press stops the most recent one.
                    if let Some(job) = self.shell_jobs.active().last() {
                        self.shell_jobs.stop(job.id);
                    }
                } else if matches!(
                    self.status,
                    Status::Reading(_)
                        | Status::Running(_)
                        | Status::Waiting(_)
                        | Status::Generating { .. }
                ) {
                    self.interrupt();
                } else if self.shell_jobs.any() {
                    // A direct command is stopped, with what it started,
                    // the way the model's command is when the turn is
                    // interrupted. One press stops the most recent one.
                    if let Some(job) = self.shell_jobs.active().last() {
                        self.shell_jobs.stop(job.id);
                    }
                } else if !self.input.is_empty() {
                    self.input.take();
                } else {
                    return self.quit();
                }
            }
            KeyCode::Char('d') if ctrl && self.input.is_empty() => return self.quit(),
            // With no turn to stop, esc sets a plan with steps left aside.
            KeyCode::Esc if !busy && self.ready && self.waiting() => {
                self.plan.clear();
                self.work.plan(&self.plan);
                self.say(&[vec![span("● The plan is set aside").dark_gray()]]);
                self.worker.send(Request::SetPlanAside);
            }
            KeyCode::Esc => self.interrupt(),
            KeyCode::Enter
                if key
                    .modifiers
                    .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) =>
            {
                self.input.insert("\n")
            }
            KeyCode::Char('j') if ctrl => self.input.insert("\n"),
            // In shell mode, Enter runs the draft as a command, with or
            // without the model working: prompts are UNIX commands.
            KeyCode::Enter if self.shell_mode => self.submit(),
            KeyCode::Enter if matches!(self.input.text().trim(), "/details" | "/steps") => {
                self.input.take();
                self.toggle_details();
            }
            KeyCode::Enter if self.input.text().trim() == "/verbose" => {
                self.input.take();
                self.toggle_verbose();
            }
            // A direct command runs while the model works, and does not
            // change its course.
            KeyCode::Enter if self.input.text().trim().starts_with('!') => self.submit(),
            KeyCode::Enter
                if !busy || (!self.ready && self.input.text().trim().starts_with('/')) =>
            {
                self.submit()
            }
            // While the model works, a message changes its course: the
            // model is stopped to take it in, and goes on from the plan.
            KeyCode::Enter
                if self.working()
                    && !self.input.text().trim().starts_with('/')
                    && !self.input.text().trim().starts_with('!') =>
            {
                self.change_course()
            }
            KeyCode::Enter => {}
            KeyCode::Char('a') if ctrl => self.input.home(),
            KeyCode::Char('e') if ctrl => self.input.end(),
            KeyCode::Char('u') if ctrl => self.input.kill_to_start(),
            KeyCode::Char('k') if ctrl => self.input.kill_to_end(),
            KeyCode::Char('w') if ctrl => self.input.delete_word(),
            KeyCode::Backspace if key.modifiers.contains(KeyModifiers::ALT) => {
                self.input.delete_word()
            }
            KeyCode::Char(c) if !ctrl => self.input.insert(c.encode_utf8(&mut [0; 4])),
            KeyCode::Backspace => self.input.backspace(),
            KeyCode::Delete => self.input.delete(),
            KeyCode::Left => self.input.left(),
            KeyCode::Right => self.input.right(),
            KeyCode::Home => self.input.home(),
            KeyCode::End => self.input.end(),
            KeyCode::Up => self.recall(-1),
            KeyCode::Down => self.recall(1),
            _ => {}
        }
        false
    }

    /// Changes only the disclosure: the worker and the draft are left alone.
    fn toggle_details(&mut self) {
        let id = self.work.toggle(None);
        self.screen.leave_selection();
        self.sync_work();
        if self.work.expanded()
            && !self.work.live()
            && let Some(id) = id
        {
            self.screen.focus(id);
        }
    }

    fn toggle_verbose(&mut self) {
        self.verbose = !self.verbose;
        if self.verbose
            && self.segment == Segment::Thought
            && matches!(self.status, Status::Generating { .. })
        {
            self.commit(false);
        }
    }

    fn sync_work(&mut self) {
        self.work.sync(
            &mut self.screen,
            &mut self.lines,
            self.unheeded || self.redirect.is_some(),
        );
    }

    /// Handles a key press while the model picker is open: left and right
    /// change the provider, up and down move over the models it runs,
    /// enter picks, and esc closes the picker. Picking the model the
    /// session is on, where it runs, shows it; picking another, or another
    /// provider of it, moves the conversation there. Either way the pick
    /// is kept, for the sessions to come to start on.
    fn pick(&mut self, key: KeyEvent) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(picker) = &mut self.picker else {
            return;
        };
        match key.code {
            KeyCode::Up => picker.step(false),
            KeyCode::Down => picker.step(true),
            KeyCode::Char('p') if ctrl => picker.step(false),
            KeyCode::Char('n') if ctrl => picker.step(true),
            KeyCode::Left => picker.turn(false),
            KeyCode::Right | KeyCode::Tab => picker.turn(true),
            KeyCode::Esc => self.picker = None,
            KeyCode::Char('c') if ctrl => self.picker = None,
            KeyCode::Enter => {
                let picked = picker.picked();
                self.picker = None;
                let Some((provider, model)) = picked else {
                    return;
                };
                self.keep_model(provider, model);
                if Some(provider) == self.provider && model == self.model {
                    let lines = self.model_listing();
                    self.say(&lines);
                } else {
                    self.switch(provider, model);
                }
            }
            _ => {}
        }
    }

    /// Keeps `model` at `provider` in the configuration, as what the
    /// sessions to come start on, and says why if it cannot be kept.
    fn keep_model(&mut self, provider: Kind, model: Model) {
        let saved = Config::load().and_then(|mut config| {
            config.set_model(provider, model);
            config.save()
        });
        if let Err(e) = saved {
            self.say(&view::notice(format!("The pick is not kept: {e}")));
        }
    }

    /// Handles a key press while the provider picker is open: up and down
    /// move over the providers, space or enter disables the one the
    /// cursor is on, or enables it again, and esc closes the picker.
    fn pick_provider(&mut self, key: KeyEvent) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(providers) = &mut self.providers else {
            return;
        };
        match key.code {
            KeyCode::Up => providers.step(false),
            KeyCode::Down => providers.step(true),
            KeyCode::Char('p') if ctrl => providers.step(false),
            KeyCode::Char('n') if ctrl => providers.step(true),
            KeyCode::Esc => self.providers = None,
            KeyCode::Char('c') if ctrl => self.providers = None,
            KeyCode::Char(' ') | KeyCode::Enter => self.toggle_provider(),
            _ => {}
        }
    }

    /// Disables the provider the cursor of the provider picker is on, or
    /// enables it again, for this session and the ones to come. A session
    /// on the provider stays there, which is said, and one with no model
    /// yet opens at a provider enabled that a model can run at. If the
    /// configuration cannot be kept, the picker closes on why.
    fn toggle_provider(&mut self) {
        let Some(providers) = &self.providers else {
            return;
        };
        let choice = providers.choice();
        let (provider, name, disabled) = (choice.provider, choice.name, !choice.disabled);
        let ready = choice.problem.is_none();
        let saved = Config::load().and_then(|mut config| {
            config.set_disabled(provider, disabled);
            config.save()
        });
        match saved {
            Ok(()) => {
                if let Some(providers) = &mut self.providers {
                    providers.set_disabled(disabled);
                }
                if disabled && self.provider == Some(provider) {
                    self.say(&view::notice(format!(
                        "{name} is disabled · the session stays on it until /model picks another"
                    )));
                }
                if !disabled && ready && self.provider.is_none() {
                    self.providers = None;
                    self.switch(provider, self.model_at(provider));
                }
            }
            Err(e) => {
                self.providers = None;
                self.say(&view::notice(e.to_string()));
            }
        }
    }

    /// The user's configuration, as its file now has it, or nothing, after
    /// saying why, if the file cannot be read.
    fn config(&mut self) -> Option<Config> {
        match Config::load() {
            Ok(config) => Some(config),
            Err(e) => {
                self.say(&view::notice(e.to_string()));
                None
            }
        }
    }

    /// The model the session goes on with at `provider`: the one it is on
    /// if it runs there, and the first of the models that does otherwise.
    fn model_at(&self, provider: Kind) -> Model {
        if provider.supports(self.model) {
            return self.model;
        }
        Model::ALL
            .into_iter()
            .find(|&model| provider.supports(model))
            .unwrap_or(self.model)
    }

    /// Moves the conversation to `model` at `provider`.
    fn switch(&mut self, provider: Kind, model: Model) {
        self.reply.clear();
        self.committed = 0;
        self.interrupted = false;
        self.status = Status::Switching(Instant::now());
        self.worker.send(Request::Model(provider, model));
    }

    /// Whether the shell quits now that it is asked to. It does not the
    /// first time a session on the dwim server is quit with the server
    /// running: it asks whether the server is to be stopped first, and
    /// quits on the answer.
    fn quit(&mut self) -> bool {
        if self.provider != Some(Kind::Local) || self.stop_server.is_some() {
            return true;
        }
        let answered = Config::load().map_or(true, |config| config.stop_server_on_exit().is_some());
        if answered || dwim::running().is_none() {
            return true;
        }
        self.on_exit = Some(OnExit::default());
        false
    }

    /// Handles a key press while the shell asks whether the dwim server is
    /// to be stopped when it exits, returning whether to quit: up and
    /// down move between the answers, enter keeps the one the cursor is
    /// on, for this exit and the ones to come, and quits, and esc goes
    /// back to the shell. Ctrl+C or Ctrl+D quits with no answer, which
    /// leaves the server running and the question for the next exit. If
    /// the answer cannot be kept, the shell stays to say why, and the
    /// next quit goes by the answer without asking.
    fn pick_on_exit(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(on_exit) = &mut self.on_exit else {
            return false;
        };
        match key.code {
            KeyCode::Up => on_exit.step(false),
            KeyCode::Down => on_exit.step(true),
            KeyCode::Char('p') if ctrl => on_exit.step(false),
            KeyCode::Char('n') if ctrl => on_exit.step(true),
            KeyCode::Esc => self.on_exit = None,
            KeyCode::Char('c' | 'd') if ctrl => return true,
            KeyCode::Enter => {
                let stop = on_exit.stop();
                self.on_exit = None;
                self.stop_server = Some(stop);
                let kept = Config::load().and_then(|mut config| {
                    config.set_stop_server_on_exit(stop);
                    config.save()
                });
                match kept {
                    Ok(()) => return true,
                    Err(e) => self.say(&view::notice(format!("The answer is not kept: {e}"))),
                }
            }
            _ => {}
        }
        false
    }

    /// Whether the dwim server is to be stopped as the shell exits: for a
    /// session on it, as was answered on the way out, or as the
    /// configuration has it.
    fn stops_server(&self) -> bool {
        let stop = self
            .stop_server
            .or_else(|| Config::load().ok()?.stop_server_on_exit());
        self.provider == Some(Kind::Local) && stop == Some(true)
    }

    /// Handles a key press while the sign-in picker is open: up and down
    /// move over the hosts, enter signs in to the one the cursor is on,
    /// in the browser for OpenRouter and with a key made there for the
    /// others, d signs out of it, and esc closes the picker.
    fn pick_login(&mut self, key: KeyEvent) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(logins) = &mut self.logins else {
            return;
        };
        match key.code {
            KeyCode::Up => logins.step(false),
            KeyCode::Down => logins.step(true),
            KeyCode::Char('p') if ctrl => logins.step(false),
            KeyCode::Char('n') if ctrl => logins.step(true),
            KeyCode::Esc => self.logins = None,
            KeyCode::Char('c') if ctrl => self.logins = None,
            KeyCode::Char('d') => {
                let (provider, kept) = (logins.account().provider, logins.account().kept);
                self.logins = None;
                if provider == Kind::Endpoint {
                    self.forget_server(kept);
                } else {
                    self.sign_out(provider, kept);
                }
            }
            KeyCode::Enter => {
                let provider = logins.account().provider;
                self.logins = None;
                self.sign_in_at(provider);
            }
            _ => {}
        }
    }

    /// Starts signing in to `provider`: in the browser for OpenRouter, by
    /// taking the address of the user's own server, and with a key made
    /// at the provider for the others.
    fn sign_in_at(&mut self, provider: Kind) {
        match provider.auth() {
            Auth::OAuth { .. } => self.sign_in(),
            Auth::Endpoint => {
                let kept = self.config().and_then(|config| config.endpoint());
                self.key_entry = Some(KeyEntry {
                    provider,
                    key: kept.map(|address| address.url).unwrap_or_default(),
                    refused: None,
                    address: true,
                });
            }
            Auth::ApiKey { .. } | Auth::None => {
                self.key_entry = Some(KeyEntry {
                    provider,
                    key: String::new(),
                    refused: None,
                    address: false,
                })
            }
        }
    }

    /// Handles a key press while the welcome of the first run is open:
    /// left and right move over the places a model can run, down drops
    /// the hosts of the cloud down to pick one of, and esc closes the
    /// welcome, which leaves the provider for `/model` or `/login` to
    /// pick. Enter starts
    /// on the place the cursor is on: after downloading the weights, if
    /// it is this machine and they are not here, or after signing in, if
    /// it is a host there is no key to or the server has no address yet.
    fn pick_first(&mut self, key: KeyEvent) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(welcome) = &mut self.welcome else {
            return;
        };
        match key.code {
            KeyCode::Left => welcome.turn(false),
            KeyCode::Right | KeyCode::Tab => welcome.turn(true),
            KeyCode::Up => welcome.step(false),
            KeyCode::Down => welcome.step(true),
            KeyCode::Char('p') if ctrl => welcome.step(false),
            KeyCode::Char('n') if ctrl => welcome.step(true),
            KeyCode::Esc if welcome.close() => {}
            KeyCode::Esc => self.leave_welcome(),
            KeyCode::Char('c') if ctrl => self.leave_welcome(),
            KeyCode::Enter => match welcome.entered() {
                Entered::Nothing => {}
                Entered::Download(model) => self.fetch(model),
                Entered::Start(provider, model)
                    if !provider.is_local() && !session::ready(provider, model) =>
                {
                    self.sign_in_at(provider);
                    // Where such a server most often answers, to
                    // keep or to type over.
                    if let Some(entry) = &mut self.key_entry
                        && entry.address
                        && entry.key.is_empty()
                    {
                        entry.key = "http://localhost:8080".to_string();
                    }
                }
                Entered::Start(provider, model) => {
                    self.welcome = None;
                    self.switch(provider, model);
                }
            },
            _ => {}
        }
    }

    /// Closes the welcome with no provider picked: the shell says how to
    /// pick one later, as it does wherever there is no model. A download
    /// of weights under way goes on, which is said.
    fn leave_welcome(&mut self) {
        self.welcome = None;
        if self.fetching.is_some() {
            self.say(&view::notice(
                "The weights go on downloading · /model picks where to start",
            ));
        }
    }

    /// Starts downloading the weights of `model`, on a thread of its own,
    /// unless a download is under way already.
    fn fetch(&mut self, model: Model) {
        let Some(weights) = model.weights() else {
            return;
        };
        if self.fetching.is_some() {
            return;
        }
        let (sender, progress) = mpsc::channel();
        thread::spawn(move || {
            let on_status = {
                let sender = sender.clone();
                move |status| {
                    let _ = sender.send(Ok(status));
                }
            };
            if let Err(e) = session::fetch_model(model, on_status) {
                let _ = sender.send(Err(e.to_string()));
            }
        });
        self.fetching = Some(Fetching {
            model,
            since: Instant::now(),
            first: None,
            progress,
        });
        if let Some(welcome) = &mut self.welcome {
            welcome.set_weights(Fetched::Downloading {
                done: 0,
                total: weights.size(),
                left: None,
            });
        }
    }

    /// Takes in what the download of weights under way has reported, if
    /// one is: the welcome shows how far it is, and why it failed if it
    /// did. Once the weights are here, the session starts on them, if the
    /// welcome is still on this machine with no sign-in under way;
    /// elsewhere they are shown as ready, and with the welcome closed,
    /// how the download ended is said instead. Returns whether the
    /// download reported anything.
    fn fetched(&mut self) -> bool {
        let Some(fetching) = &mut self.fetching else {
            return false;
        };
        let model = fetching.model;
        let Some(files) = model.weights() else {
            self.fetching = None;
            return true;
        };
        let mut weights = None;
        let over = loop {
            match fetching.progress.try_recv() {
                Ok(Ok(session::Status::Downloading { file, done, .. })) => {
                    // The files before the one under way are here.
                    let before = files.files.iter().take_while(|other| other.name != file);
                    let done = before.map(|file| file.size).sum::<u64>() + done;
                    let total = files.size();
                    let first = *fetching.first.get_or_insert(done);
                    let rate =
                        view::rate(done.saturating_sub(first) as f64, fetching.since.elapsed());
                    let left = rate.map(|rate| (total.saturating_sub(done) as f64 / rate) as u64);
                    weights = Some(Fetched::Downloading { done, total, left });
                }
                Ok(Ok(_)) => {}
                Ok(Err(e)) => break Some(Err(e)),
                Err(TryRecvError::Empty) => break None,
                Err(TryRecvError::Disconnected) => break Some(Ok(())),
            }
        };
        match over {
            None => {
                let reported = weights.is_some();
                if let (Some(welcome), Some(weights)) = (&mut self.welcome, weights) {
                    welcome.set_weights(weights);
                }
                return reported;
            }
            Some(Ok(())) => {
                self.fetching = None;
                let stepping = self.key_entry.is_some() || self.signin.is_some();
                match &mut self.welcome {
                    Some(welcome) if welcome.on_machine() && !stepping => {
                        self.welcome = None;
                        self.switch(Kind::Local, model);
                    }
                    Some(welcome) => welcome.set_weights(providers::fetched(files)),
                    None => self.say(&view::notice(format!(
                        "The weights of {model} are downloaded"
                    ))),
                }
            }
            Some(Err(e)) => {
                self.fetching = None;
                match &mut self.welcome {
                    Some(welcome) => welcome.set_weights(Fetched::Failed(e)),
                    None => self.say(&view::notice(format!(
                        "The weights of {model} are not downloaded: {e}"
                    ))),
                }
            }
        }
        true
    }

    /// Forgets the key to `provider` kept from signing in, if one is `kept`,
    /// and says what is left: a session on the provider goes on with the key
    /// it has, and a key in the environment is still there.
    fn sign_out(&mut self, provider: Kind, kept: bool) {
        let name = provider.name();
        let env_var = provider.env_var().unwrap_or("");
        let environment = keys::from_env(provider).is_some();
        if !kept {
            self.say(&view::notice(if environment {
                format!("The key to {name} is in {env_var}: unset it to sign out")
            } else {
                format!("Not signed in to {name}")
            }));
            return;
        }
        match keys::remove(provider) {
            Ok(_) => {
                self.say(&view::notice(format!("Signed out of {name}")));
                if environment {
                    self.say(&view::notice(format!(
                        "{env_var} is set, and is still the key to {name}"
                    )));
                }
            }
            Err(e) => self.say(&view::notice(format!("Cannot sign out of {name}: {e}"))),
        }
    }

    fn forget_server(&mut self, kept: bool) {
        if !kept {
            self.say(&view::notice("No server is kept"));
            return;
        }
        let forgotten = Config::load()
            .and_then(|mut config| {
                config.set_endpoint(None);
                config.save()
            })
            .and_then(|()| keys::remove(Kind::Endpoint));
        match forgotten {
            Ok(_) => self.say(&view::notice("Forgot your server, and the key to it")),
            Err(e) => self.say(&view::notice(format!("Cannot forget your server: {e}"))),
        }
    }

    /// Handles a key press while a key is being entered: enter keeps it,
    /// esc calls it off.
    fn enter_key(&mut self, key: KeyEvent) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(entry) = &mut self.key_entry else {
            return;
        };
        match key.code {
            KeyCode::Esc => self.key_entry = None,
            KeyCode::Char('c') if ctrl => self.key_entry = None,
            KeyCode::Char('u') if ctrl => entry.key.clear(),
            KeyCode::Char(c) if !ctrl && !c.is_whitespace() => entry.key.push(c),
            KeyCode::Backspace => {
                entry.key.pop();
            }
            KeyCode::Enter if entry.address && !entry.key.is_empty() => {
                let (provider, url) = (entry.provider, std::mem::take(&mut entry.key));
                self.key_entry = None;
                if self.keep_server(url) {
                    self.key_entry = Some(KeyEntry {
                        provider,
                        key: String::new(),
                        refused: None,
                        address: false,
                    });
                }
            }
            // The user's server may take no key.
            KeyCode::Enter if entry.provider == Kind::Endpoint && !entry.address => {
                let key = std::mem::take(&mut entry.key);
                self.key_entry = None;
                if key.is_empty() {
                    self.server_given(None);
                } else {
                    match keys::store(Kind::Endpoint, &key) {
                        Ok(path) => self.server_given(Some(&path)),
                        Err(e) => self.say(&view::notice(format!("Cannot keep the key: {e}"))),
                    }
                }
            }
            KeyCode::Enter if !entry.key.is_empty() => {
                let (provider, key) = (entry.provider, std::mem::take(&mut entry.key));
                self.key_entry = None;
                match keys::store(provider, &key) {
                    Ok(path) => self.signed_in_to(provider, &path),
                    Err(e) => self.say(&view::notice(format!("Cannot keep the key: {e}"))),
                }
            }
            _ => {}
        }
    }

    /// Keeps `url` as the server's address, returning whether it was kept.
    fn keep_server(&mut self, url: String) -> bool {
        let Some(mut config) = self.config() else {
            return false;
        };
        let model = config
            .endpoint()
            .filter(|address| address.url == url)
            .and_then(|address| address.model);
        config.set_endpoint(Some(endpoint::Address { url, model }));
        match config.save() {
            Ok(()) => true,
            Err(e) => {
                self.say(&view::notice(format!("Cannot keep the address: {e}")));
                false
            }
        }
    }

    fn server_given(&mut self, key: Option<&Path>) {
        let url = self
            .config()
            .and_then(|config| config.endpoint())
            .map(|address| address.url)
            .unwrap_or_default();
        let kept =
            config::path().map_or(String::new(), |path| format!(" · kept in {}", tilde(&path)));
        self.say(&view::notice(format!("Your server is at {url}{kept}")));
        if let Some(path) = key {
            self.say(&view::notice(format!("Key to it kept in {}", tilde(path))));
        }
        self.go_on_at(Kind::Endpoint);
    }

    /// Goes on from signing in to `provider`, with the key kept at `path`:
    /// says so, and opens the session there if it has no model yet, or
    /// again with the new key if it is there already. A session
    /// elsewhere stays where it is, for `/model` to move.
    fn signed_in_to(&mut self, provider: Kind, path: &Path) {
        let name = provider.name();
        self.say(&view::notice(format!(
            "Signed in to {name} · key kept in {}",
            tilde(path)
        )));
        if let Some(env_var) = provider.env_var()
            && keys::from_env(provider).is_some()
        {
            self.say(&view::notice(format!(
                "{env_var} is set, and is used ahead of the key kept: unset it to use this one"
            )));
        }
        self.go_on_at(provider);
    }

    /// Opens the session at `provider` if it has no model yet or is already
    /// there; a session elsewhere stays, for `/model` to move.
    fn go_on_at(&mut self, provider: Kind) {
        let name = provider.name();
        if self.provider.is_some_and(|current| current != provider) {
            self.say(&view::notice(format!(
                "/model moves the conversation to {name}"
            )));
            return;
        }
        let disabled =
            self.provider.is_none() && self.config().is_none_or(|config| config.disabled(provider));
        if disabled {
            self.say(&view::notice(format!(
                "{name} is disabled · /provider enables it"
            )));
        } else {
            self.switch(provider, self.model_at(provider));
        }
    }

    /// Starts signing in to OpenRouter: opens the browser, and waits for
    /// the key on a thread of its own.
    fn sign_in(&mut self) {
        let login = match Login::start() {
            Ok(login) => login,
            Err(e) => {
                self.say(&view::notice(format!("Cannot sign in to OpenRouter: {e}")));
                return;
            }
        };
        let url = login.url();
        let opened = browser::open(&url).is_ok();
        let cancelled = Arc::new(AtomicBool::new(false));
        let (sender, key) = mpsc::channel();
        thread::spawn({
            let cancelled = cancelled.clone();
            move || {
                let _ = sender.send(login.wait(&cancelled).map_err(|e| e.to_string()));
            }
        });
        self.signin = Some(Signin {
            url,
            opened,
            since: Instant::now(),
            cancelled,
            key,
        });
    }

    /// Goes on from a sign-in to OpenRouter that is over, if it is: keeps
    /// the key, and goes on as from signing in to any host. Returns
    /// whether it was over.
    fn signed_in(&mut self) -> bool {
        let Some(signin) = &self.signin else {
            return false;
        };
        let key = match signin.key.try_recv() {
            Ok(key) => key,
            Err(TryRecvError::Empty) => return false,
            Err(TryRecvError::Disconnected) => Err("the sign-in stopped unexpectedly".to_string()),
        };
        self.signin = None;
        match key.and_then(|key| match key {
            Some(key) => keys::store(Kind::OpenRouter, &key)
                .map(Some)
                .map_err(|e| format!("cannot keep the key: {e}")),
            None => Ok(None),
        }) {
            Ok(Some(path)) => self.signed_in_to(Kind::OpenRouter, &path),
            Ok(None) => {}
            Err(e) => {
                self.lines.push(
                    vec![
                        span("● ").light_red(),
                        span(format!("error: signing in to OpenRouter: {e}")),
                    ]
                    .into(),
                );
            }
        }
        true
    }

    /// Stops the reply being generated, if any.
    fn interrupt(&mut self) {
        if self.working() {
            self.worker.interrupt();
            self.interrupted = true;
        }
    }

    /// Whether the model is at work on a turn.
    fn working(&self) -> bool {
        self.ready
            && matches!(
                self.status,
                Status::Reading(_)
                    | Status::Running(_)
                    | Status::Waiting(_)
                    | Status::Generating { .. }
            )
    }

    /// Whether a plan with steps left waits for the user.
    fn waiting(&self) -> bool {
        !self.plan.is_empty() && !self.plan.finished() && !self.working()
    }

    /// Takes what the input box holds as a message that changes the course
    /// of the work under way: stops the model, and keeps the message to
    /// send once the turn has ended. The plan is the harness's to keep, so
    /// nothing done is lost by stopping: the model gets the message with
    /// the plan as it stands, and goes on from there.
    fn change_course(&mut self) {
        let message = self.input.text().trim().to_string();
        if message.is_empty() {
            return;
        }
        self.screen.follow_conversation();
        self.input.take();
        self.recalled = None;
        if self.history.last() != Some(&message) {
            self.history.push(message.clone());
        }
        self.redirect = Some(match self.redirect.take() {
            Some(earlier) => format!("{earlier}\n\n{message}"),
            None => message,
        });
        self.interrupt();
    }

    /// Steps through the messages sent so far, like a shell's history.
    fn recall(&mut self, step: isize) {
        if self.input.text().contains('\n') || self.history.is_empty() {
            return;
        }
        let last = self.history.len() - 1;
        self.recalled = match (self.recalled, step) {
            (None, -1) => Some(last),
            (None, _) => None,
            (Some(i), -1) => Some(i.saturating_sub(1)),
            (Some(i), _) if i < last => Some(i + 1),
            (Some(_), _) => None,
        };
        let text = self
            .recalled
            .map(|i| self.history[i].clone())
            .unwrap_or_default();
        self.input.set(text);
    }

    fn submit(&mut self) {
        let message = self.input.text().trim().to_string();
        if message.is_empty() {
            return;
        }
        // Shell mode runs the whole draft as a command, like the model's
        // bash tool runs it, without the model. In either mode a leading
        // `!` is a kindness, not a requirement.
        let shell_mode = self.shell_mode;
        if shell_mode || message.starts_with('!') {
            let command = message
                .strip_prefix('!')
                .unwrap_or(&message)
                .trim()
                .to_string();
            if command.is_empty() {
                return;
            }
            self.screen.follow_conversation();
            self.input.take();
            self.recalled = None;
            // The history holds the message as it was echoed: the command,
            // in shell mode, or the line with its prefix otherwise.
            let echoed = if shell_mode { &command } else { &message };
            if self.history.last() != Some(echoed) {
                self.history.push(echoed.clone());
            }
            // The echo shows the command as the user sees it typed: the
            // bare command in shell mode, the line with its prefix otherwise.
            self.echo_direct(echoed, shell_mode);
            self.shell_jobs
                .start(&command, &self.cwd, self.shell.clone(), shell_mode);
            return;
        }
        self.screen.follow_conversation();
        self.input.take();
        self.recalled = None;
        if self.history.last() != Some(&message) {
            self.history.push(message.clone());
        }

        self.echo(&message);

        let mut skill_label = None;
        let parsed = message
            .strip_prefix('/')
            .map(|text| Command::parse(text, &self.skills.skills));
        let request = match parsed {
            None => Request::Message(message),
            Some(Ok(Command::Compact)) => Request::Compact,
            Some(Ok(Command::SetThinkingBudget(tokens))) => Request::ThinkingBudget(tokens),
            Some(Ok(Command::SetAuto(auto))) => Request::Auto(auto),
            Some(Ok(Command::Server(action))) => Request::Server(action),
            Some(Ok(Command::Skill(name, arguments))) => {
                skill_label = Some(message);
                match skills::invoke(&self.skills.skills, &name, &arguments) {
                    Ok(body) => Request::Message(body),
                    Err(error) => {
                        self.say(&view::notice(error));
                        return;
                    }
                }
            }
            Some(Ok(Command::Model)) => {
                let Some(config) = self.config() else {
                    return;
                };
                let (groups, more) = providers::providers(&config, self.provider, self.served);
                if groups.is_empty() {
                    self.say(&view::notice(
                        "No provider a model can run at · /login signs in to one, /provider enables one",
                    ));
                } else {
                    self.picker = Some(Picker::new(groups, more, self.provider, self.model));
                }
                return;
            }
            Some(Ok(Command::Provider)) => {
                let Some(config) = self.config() else {
                    return;
                };
                self.providers = Some(Providers::new(
                    providers::provider_choices(&config),
                    self.provider,
                ));
                return;
            }
            Some(Ok(Command::Login)) => {
                self.logins = Some(Logins::new(providers::accounts()));
                return;
            }
            Some(Ok(command)) => {
                self.command(command);
                return;
            }
            Some(Err(what)) => {
                self.say(&view::notice(what));
                return;
            }
        };

        if !self.ready {
            self.say(&view::notice(match self.provider {
                Some(_) => "The model is still loading · /model picks another".to_string(),
                None => view::no_provider(openrouter::key().is_some()),
            }));
            return;
        }
        self.start(request);
        if let Some(label) = skill_label {
            self.message = label;
        }
    }

    /// Prints a message from the user into the conversation.
    fn echo(&mut self, message: &str) {
        self.echo_with(message, span("› ").green());
    }

    /// Prints a direct command into the conversation, like a message, but
    /// with the prompt colored in shell mode.
    fn echo_direct(&mut self, message: &str, shell_mode: bool) {
        let prompt = if shell_mode {
            span("› ").yellow()
        } else {
            span("› ").green()
        };
        self.echo_with(message, prompt);
    }

    fn echo_with(&mut self, message: &str, prompt: Span<'static>) {
        self.lines.push(Line::new().into());
        for (i, line) in message.split('\n').enumerate() {
            let lead = if i == 0 { prompt.clone() } else { span("  ") };
            let text = line.to_string();
            self.lines.push(Entry::Flow(Rc::new(move |columns| {
                let indent = 2.min(columns / 3);
                let mut rows =
                    screen::wrap_indented(&vec![lead.clone(), span(text.clone())], columns, indent);
                if let Some(first) = rows.first_mut() {
                    first.indent = 2.min(columns);
                }
                rows
            })));
        }
        self.lines.push(Line::new().into());
    }

    /// Asks the model's thread for `request`, a turn, starting a reply.
    fn start(&mut self, request: Request) {
        if matches!(request, Request::Message(_)) {
            let resume = !self.plan.is_empty() && !self.plan.finished();
            self.work.begin(resume);
            if !resume {
                self.plan.clear();
            }
            self.sync_work();
        }
        let (columns, _) = self.screen.size();
        self.reply.clear();
        self.segment = Segment::Text;
        self.reply_width = columns.saturating_sub(2);
        self.committed = 0;
        self.interrupted = false;
        self.unheeded = matches!(request, Request::Message(_));
        self.answering = false;
        if let Request::Message(message) = &request {
            self.message = message.clone();
            self.answering = true;
        }
        self.unseen = None;
        self.status = Status::Reading(Instant::now());
        self.worker.send(request);
    }

    fn reply(&mut self, reply: Reply) -> Result<(), Box<dyn Error>> {
        match reply {
            Reply::Status(status) => self.status_update(status),
            Reply::Ready(loading) => {
                self.loading = loading;
                self.ready = true;
                self.status = Status::Idle;
            }
            Reply::Reopened => self.status = Status::Reading(Instant::now()),
            Reply::Event(event) => self.event(event),
            Reply::Done(stats) => {
                self.stats = stats;
                self.reply.truncate(self.reply.trim_end().len());
                self.commit(true);
                self.work.finish(self.interrupted);
                self.unheeded = false;
                self.status = Status::Idle;
                let answered = mem::take(&mut self.answering) && !self.interrupted;
                // What the user wrote while the model worked is the next
                // message, which the model was stopped for.
                match self.redirect.take() {
                    Some(message) if self.ready => {
                        self.finish();
                        self.echo(&message);
                        self.start(Request::Message(message));
                    }
                    _ if self.interrupted => {
                        self.lines
                            .push(vec![span("  ⎿ Interrupted").dark_gray()].into());
                    }
                    // The reply is there to read, unless the turn failed.
                    _ if answered && self.unseen.is_none() => {
                        self.unseen = Some(Report {
                            state: State::Done,
                            progress: None,
                            message: self.message.clone(),
                        });
                    }
                    _ => {}
                }
            }
            Reply::Notice(text) => {
                self.finish();
                self.lines
                    .push(vec![span(format!("● {text}")).dark_gray()].into());
            }
            Reply::ThinkingBudget(tokens) => {
                self.thinking_budget = tokens;
                self.finish();
                self.lines
                    .push(vec![span(format!("● {}", view::budget_set(tokens))).dark_gray()].into());
            }
            Reply::Auto(auto) => {
                self.auto = auto;
                self.finish();
                self.lines
                    .push(vec![span(format!("● {}", view::auto_notice(auto))).dark_gray()].into());
            }
            Reply::Model {
                model,
                provider,
                served,
            } => {
                let notice = match self.provider {
                    Some(_) => view::switched(model, provider),
                    None => view::provider_notice(provider, model),
                };
                self.model = model;
                self.provider = Some(provider);
                self.served = served;
                self.welcome = None;
                // The first provider picked is where the sessions to
                // come start, whichever way it was picked.
                if self.first_run {
                    self.first_run = false;
                    self.keep_model(provider, model);
                }
                // Picked while the model was loading: the pick loads now.
                if !self.ready {
                    self.status = Status::Switching(Instant::now());
                }
                self.finish();
                self.lines
                    .push(vec![span(format!("● {notice}")).dark_gray()].into());
            }
            Reply::Error(e) => {
                if self.work.active() {
                    self.work.output(&format!("error: {e}"));
                }
                self.finish();
                self.lines
                    .push(vec![span("● ").light_red(), span(format!("error: {e}"))].into());
                self.unseen = Some(failed(e));
            }
            Reply::Unopened(e) => {
                self.finish();
                self.lines
                    .push(vec![span("● ").light_red(), span(format!("error: {e}"))].into());
                self.unseen = Some(failed(e));
                self.provider = None;
                self.device_name = None;
                self.size = None;
                self.status = Status::Idle;
            }
            Reply::Failed(e) => return Err(e.into()),
        }
        Ok(())
    }

    /// Shows what the server is doing while the session waits on it.
    fn status_update(&mut self, status: session::Status) {
        match status {
            session::Status::Downloading { file, done, total } => {
                // Time each file on its own, so the speed is of this one.
                let since = match &self.status {
                    Status::Downloading {
                        since, file: last, ..
                    } if *last == file => *since,
                    _ => Instant::now(),
                };
                self.status = Status::Downloading {
                    since,
                    file,
                    done,
                    total,
                };
            }
            session::Status::Device(name) => self.device_name = Some(name),
            session::Status::Sized(size) => self.size = Some(size),
            session::Status::Weights { done, total } => {
                let since = match self.status {
                    Status::Starting { since, .. } => since,
                    _ => Instant::now(),
                };
                self.status = if done >= total {
                    Status::Opening(Instant::now())
                } else {
                    Status::Starting { since, done, total }
                };
            }
            session::Status::Restarting => self.status = Status::Restarting(Instant::now()),
            session::Status::Starting => {
                self.status = Status::Starting {
                    since: Instant::now(),
                    done: 0,
                    total: 0,
                };
            }
            session::Status::Opening => {
                // A server this session started opens it once loaded.
                if !matches!(self.status, Status::Starting { .. }) {
                    self.status = Status::Opening(Instant::now());
                }
            }
            session::Status::Prompting { read, total } => {
                let since = match self.status {
                    Status::Prompting { since, .. } => since,
                    _ => Instant::now(),
                };
                self.status = Status::Prompting { since, read, total };
            }
            session::Status::Busy => {
                let since = match self.status {
                    Status::Reading(since) | Status::Waiting(since) => since,
                    _ => Instant::now(),
                };
                self.status = Status::Waiting(since);
            }
        }
    }

    /// Shows something that happened in the turn.
    fn event(&mut self, event: Event) {
        // The model has answered the message once a call of plan goes
        // through, even with the steps unchanged, which reports no plan.
        if let Event::Output(output) = &event
            && self.call == "plan"
            && !output.starts_with("error:")
        {
            self.unheeded = false;
        }
        if let Some(notice) = event.notice() {
            self.finish();
            if event == Event::Compacting {
                self.lines
                    .push(vec![span("● ").dark_gray(), span(notice).dark_gray()].into());
                self.status = Status::Reading(Instant::now());
            } else {
                self.lines
                    .push(vec![span(format!("  ⎿ {notice}")).dark_gray()].into());
                self.lines.push(Line::new().into());
                if let Event::Compacted { .. } = event {
                    self.status = Status::Reading(Instant::now());
                }
            }
            return;
        }
        match event {
            Event::Thought(text) => self.generated(Segment::Thought, &text),
            Event::Text(text) => self.generated(Segment::Text, &text),
            Event::Note(text) => self.generated(Segment::Note, &text),
            Event::Token => {
                self.status = match self.status {
                    Status::Generating { start, tokens } => Status::Generating {
                        start,
                        tokens: tokens + 1,
                    },
                    _ => Status::Generating {
                        start: Instant::now(),
                        tokens: 1,
                    },
                };
            }
            Event::Plan(plan) => {
                self.finish();
                self.work.plan(&plan);
                self.plan = plan;
                self.sync_work();
            }
            // Steps update in the work view. A failed planning call is
            // retained there with the other calls.
            Event::Call { name, .. } if name == "plan" || name == "done" => {
                self.call = name;
                self.status = Status::Reading(Instant::now());
            }
            Event::Output(output)
                if (self.call == "plan" || self.call == "done")
                    && !output.starts_with("error:") => {}
            Event::Call { name, detail } => {
                self.finish();
                self.work.call(&name, &detail, self.verbose);
                self.call = name;
                self.status = Status::Running(Instant::now());
                self.sync_work();
            }
            Event::Progress(progress) => self.work.progress(&progress),
            Event::Output(output) => {
                if !self.work.active() {
                    self.finish();
                    self.work.call(&self.call, "", self.verbose);
                }
                self.work.output(&output);
                self.status = Status::Reading(Instant::now());
                self.sync_work();
            }
            Event::Cut | Event::Compacting | Event::Compacted { .. } => {}
        }
    }

    /// Adds a piece of the reply to the part being generated, or starts
    /// the next part if it is of a different kind.
    fn generated(&mut self, segment: Segment, text: &str) {
        if segment != self.segment {
            self.finish();
            self.segment = segment;
        }
        let text = screen::sanitize(text);
        // The model tends to open with blank lines.
        let text = if self.reply.is_empty() {
            text.trim_start()
        } else {
            &text
        };
        self.reply.push_str(text);
        if !matches!(self.status, Status::Generating { .. }) {
            self.status = Status::Generating {
                start: Instant::now(),
                tokens: 0,
            };
        }
        self.commit(false);
    }

    /// Prints the rest of the part of the reply being generated, with a
    /// blank line after it if there was anything to print, and starts over.
    fn finish(&mut self) {
        self.reply.truncate(self.reply.trim_end().len());
        self.commit(true);
        if self.committed > 0 {
            self.lines.push(Line::new().into());
        }
        self.reply.clear();
        self.committed = 0;
    }

    /// Prints what is finished of the part of the reply being generated:
    /// all of it once the reply is done, and otherwise what more text
    /// cannot change. Blank lines are held back until something follows
    /// them.
    fn commit(&mut self, done: bool) {
        if self.segment == Segment::Thought && !self.verbose {
            return;
        }
        let (entries, finished) = self.entries(done);
        let end = entries[..finished]
            .iter()
            .rposition(|entry| !entry.is_blank())
            .map_or(0, |i| i + 1);
        if end > self.committed {
            let committed = self.committed;
            self.lines
                .extend(entries.into_iter().take(end).skip(committed));
            self.committed = end;
        }
    }

    /// The part of the reply being generated as entries of the
    /// conversation, and how many of them are finished. The reply itself
    /// is Markdown, whose blocks lay themselves out: one is finished when
    /// the text after it cannot change it, which the parser says. A
    /// thought or a note is plain text wrapped in lines, finished but for
    /// the last, which may still grow.
    fn entries(&self, done: bool) -> (Vec<Entry>, usize) {
        if self.segment == Segment::Text {
            let (blocks, finished) = markdown::parse(&self.reply, done);
            let entries = blocks.into_iter().map(|block| block.entry(2)).collect();
            return (entries, finished);
        }
        let lines = screen::wrap(&self.reply, self.reply_width);
        let finished = if done { lines.len() } else { lines.len() - 1 };
        let entries = lines
            .into_iter()
            .enumerate()
            .map(|line| view::aside_line(line).into())
            .collect();
        (entries, finished)
    }

    /// Runs a slash command that the shell answers by itself, printing
    /// what it has to say: a report under a bullet, the way a tool's output
    /// follows its call, or one line.
    fn command(&mut self, command: Command) {
        let (columns, _) = self.screen.size();
        let lines = match command {
            Command::Stats => {
                let details =
                    session::accounting(&self.stats, self.loading, self.started.elapsed());
                view::report(
                    vec![span("● "), span("This session").bold()],
                    details,
                    columns,
                )
            }
            Command::Transcript => view::notice(match &self.transcript {
                Some(path) => format!("Transcript in {}", tilde(path)),
                None => "No transcript is kept".to_string(),
            }),
            Command::Skills if self.skills.skills.is_empty() && self.skills.skipped.is_empty() => {
                view::notice("No skills in .agents/skills")
            }
            Command::Skills => {
                let shown = |path: &Path| {
                    path.strip_prefix(&self.cwd)
                        .map(|rel| rel.display().to_string())
                        .unwrap_or_else(|_| tilde(path))
                };
                let skills = self.skills.skills.iter().map(|skill| {
                    format!(
                        "{}: {} ({})",
                        skill.name,
                        skill.description,
                        shown(&skill.dir)
                    )
                });
                let skipped = self
                    .skills
                    .skipped
                    .iter()
                    .map(|(path, reason)| format!("skipped {}: {reason}", shown(path)));
                view::report(
                    vec![span("● "), span("Skills").bold()],
                    skills.chain(skipped),
                    columns,
                )
            }
            Command::Help => view::help(columns),
            Command::Details => {
                self.toggle_details();
                return;
            }
            Command::Verbose => {
                self.toggle_verbose();
                return;
            }
            Command::ThinkingBudget => view::notice(view::budget_notice(self.thinking_budget)),
            Command::Auto => view::notice(view::auto_notice(self.auto)),
            Command::ServerOnExit => view::notice(server_on_exit(None)),
            Command::SetServerOnExit(stop) => view::notice(server_on_exit(Some(stop))),
            Command::Model
            | Command::Provider
            | Command::Login
            | Command::Compact
            | Command::SetThinkingBudget(_)
            | Command::SetAuto(_)
            | Command::Server(_)
            | Command::Skill(..) => {
                return;
            }
        };
        self.say(&lines);
    }

    /// The model the session is on: where it runs, and the room it has.
    fn model_listing(&self) -> Vec<Line> {
        let (columns, _) = self.screen.size();
        let Some(provider) = self.provider else {
            return view::notice(view::no_provider(openrouter::key().is_some()));
        };
        if provider.is_local() {
            view::model_listing(
                self.model,
                self.device,
                self.device_name.as_deref(),
                self.size.as_ref(),
                columns,
            )
        } else {
            view::provider_listing(provider, self.model, self.context, columns)
        }
    }

    /// Adds finished lines to the conversation.
    fn say(&mut self, lines: &[Line]) {
        self.lines.extend(lines.iter().cloned().map(Entry::Line));
    }

    /// Prints what a direct command printed, as the command itself, and
    /// how it ended, once it is over. In shell mode the header is
    /// colored, the line is shown without the `!` prefix.
    fn say_command(&mut self, command: &str, result: &Result<String, String>, shell: bool) {
        let (columns, _) = self.screen.size();
        let header = if shell {
            vec![span("● "), span(command).yellow().bold()]
        } else {
            vec![span("● "), span(format!("! {command}")).bold()]
        };
        let details = match result {
            Ok(output) => output
                .lines()
                .map(|line| line.to_string())
                .collect::<Vec<_>>(),
            Err(error) => vec![error.clone()],
        };
        let lines = view::report(header, details, columns);
        self.say(&lines);
    }

    fn draw(&mut self) -> Result<(), Box<dyn Error>> {
        let (columns, rows) = self.screen.size();
        self.details_button = None;
        self.sync_work();
        if self.welcome.is_some() {
            return self.draw_welcome(columns, rows);
        }
        self.screen.show_cursor(true);
        let mut streaming = Vec::new();

        // What is not finished of the reply being generated. An empty reply
        // has nothing yet: after its thought, the model writes blank lines, or a
        // tool call, which is shown only once it is complete, and a bullet
        // alone would stand for either.
        if matches!(self.status, Status::Generating { .. })
            && (self.segment == Segment::Text || self.verbose)
            && !self.reply.is_empty()
        {
            let (entries, _) = self.entries(false);
            streaming.extend(entries.into_iter().skip(self.committed));
        }
        let mut live = Vec::new();
        // A blank line between the conversation and the input box, unless
        // the conversation already ends in one: the message a reply is to,
        // and a tool's output, do.
        let blank = self.lines.last().map_or(self.blank, Entry::is_blank);
        if self.work.live() || !streaming.is_empty() || !blank {
            live.push(Line::new());
        }
        let working = self.working();
        if let Some(message) = &self.redirect {
            for (i, text) in screen::wrap(message, columns.saturating_sub(4))
                .into_iter()
                .enumerate()
            {
                let prefix = if i == 0 { "› " } else { "  " };
                live.push(vec![span(format!("{prefix}{text}")).dark_gray()]);
            }
            live.push(vec![
                span("  ⎿ stopping the model to take this in").dark_gray(),
            ]);
            live.push(Line::new());
        }
        // The commands the user started directly, with the last lines they
        // have printed, like a tool's output as it streams.
        for job in self.shell_jobs.active() {
            let head = if job.shell {
                job.command.clone()
            } else {
                format!("! {}", job.command)
            };
            live.push(vec![span("● ").dark_gray(), span(head).dark_gray()]);
            for text in job.tail() {
                live.push(vec![span(format!("  {text}")).dark_gray()]);
            }
            live.push(Line::new());
        }
        if let Some(status) = self.status() {
            live.push(status);
        }

        // A picker, or the sign-in, in place of the input box while it is
        // open.
        let panel = if let Some(picker) = &self.picker {
            Some((
                picker.rows(),
                "  ↑↓ model · ←→ provider · enter to select · esc to cancel",
            ))
        } else if let Some(providers) = &self.providers {
            Some((
                providers.rows(),
                "  ↑↓ provider · space to enable or disable · esc to close",
            ))
        } else if let Some(logins) = &self.logins {
            Some((
                logins.rows(),
                "  ↑↓ provider · enter to sign in · d to sign out · esc to cancel",
            ))
        } else if let Some(on_exit) = &self.on_exit {
            Some((
                on_exit.rows(columns),
                "  ↑↓ to choose · enter to confirm and exit · esc to go back",
            ))
        } else if let Some(entry) = &self.key_entry {
            let keys = if entry.address {
                "  enter to keep the address · esc to cancel"
            } else {
                "  enter to keep the key · esc to cancel"
            };
            Some((entry.rows(), keys))
        } else {
            self.signin
                .as_ref()
                .map(|signin| (signin.rows(), "  esc to cancel"))
        };
        if let Some(((rows, row), keys)) = panel {
            live.push(vec![span("─".repeat(columns)).dark_gray()]);
            let cursor = (live.len() + row, 2);
            live.extend(rows);
            live.push(Line::new());
            live.push(vec![span(keys).dark_gray()]);
            let lines = std::mem::take(&mut self.lines);
            if let Some(last) = lines.last() {
                self.blank = last.is_blank();
            }
            self.screen.draw(&lines, &streaming, &live, cursor, None)?;
            return Ok(());
        }

        // Keep room for the conversation by limiting the draft to a third
        // of the screen, scrolled to show the cursor.
        let width = columns.saturating_sub(2).max(1);
        let (text, (row, column)) = self.input.layout(width);
        let height = rows
            .saturating_sub(live.len() + 3)
            .max(1)
            .min((rows / 3).max(1));
        let first = (row + 1).saturating_sub(height);
        live.push(vec![span("─".repeat(columns)).dark_gray()]);
        let box_start = live.len();
        let cursor = (live.len() + row - first, 2 + column);
        let prompt_info = (!self.input.is_empty()).then(|| {
            let text_input = self.input.text().to_string();
            let ranges = screen::wrap_ranges(&text_input, width)
                .into_iter()
                .skip(first)
                .take(height)
                .collect();
            screen::PromptInfo {
                first: box_start,
                ranges,
                text: text_input,
            }
        });
        for (i, line) in text.into_iter().enumerate().skip(first).take(height) {
            let prompt = match i {
                0 if self.shell_mode => span("› ").yellow(),
                0 => span("› ").green(),
                _ => span("  "),
            };
            let content = if self.input.is_empty() && self.shell_mode {
                span("Run a command…").dark_gray()
            } else if self.input.is_empty() && self.provider.is_none() {
                span("Type /login to connect a model").dark_gray()
            } else if self.input.is_empty() && working {
                span("Add a thought…").dark_gray()
            } else if self.input.is_empty() && self.waiting() {
                span("Say go on, or what to change in the plan").dark_gray()
            } else if self.input.is_empty() {
                span("Ask anything, or describe what to build").dark_gray()
            } else {
                span(line)
            };
            live.push(vec![prompt, content]);
        }
        live.push(vec![span("─".repeat(columns)).dark_gray()]);
        live.push(self.footer());
        if live.len() > rows {
            self.details_button = None;
        }

        let lines = std::mem::take(&mut self.lines);
        if let Some(last) = lines.last() {
            self.blank = last.is_blank();
        }
        self.screen
            .draw(&lines, &streaming, &live, cursor, prompt_info.as_ref())?;
        Ok(())
    }

    /// What the terminal is told the shell is doing: waiting on a sign-in,
    /// at work, with the step of the plan under way or the message being
    /// answered, and how far along that is where there is a measure of
    /// it, or at rest, with how the last turn ended until the user has
    /// seen it.
    fn report(&self) -> Report {
        if self.signin.is_some() {
            return Report {
                state: State::Blocked(Need::Auth),
                progress: None,
                message: "Sign in to OpenRouter in the browser".to_string(),
            };
        }
        let percent =
            |done: u64, total: u64| (total > 0).then(|| (done.min(total) * 100 / total) as u8);
        let (message, progress) = match &self.status {
            Status::Idle => match self.shell_jobs.active().first() {
                Some(job) => (format!("! {}", job.command), None),
                None => return self.unseen.clone().unwrap_or_default(),
            },
            Status::Downloading { done, total, .. } => (
                self.doing_what(),
                total.and_then(|total| percent(*done, total)),
            ),
            Status::Starting { done, total, .. } => {
                (self.doing_what(), percent(*done as u64, *total as u64))
            }
            Status::Prompting { read, total, .. } => {
                (self.doing_what(), percent(*read as u64, *total as u64))
            }
            _ if !self.working() || !self.answering => (self.doing_what(), None),
            // The plan is from before the message until the model has
            // taken the message in.
            _ => match self.plan.under_way() {
                Some(step) if !self.unheeded => (
                    self.plan.steps()[step].text.clone(),
                    percent(self.plan.done() as u64, self.plan.steps().len() as u64),
                ),
                _ => (self.message.clone(), None),
            },
        };
        Report {
            state: State::Working,
            progress,
            message,
        }
    }

    /// What the model is doing while it's busy, as the status line puts
    /// it.
    fn doing_what(&self) -> String {
        self.doing().map(|(_, verb, _)| verb).unwrap_or_default()
    }

    /// Draws the welcome of the first run in place of the screen, `columns`
    /// by `rows`, with the sign-in under way in it, if one is. The
    /// conversation is behind the welcome, so the last thing said
    /// meanwhile is shown in it too, as a failed sign-in is. The cursor
    /// is hidden unless something is being typed.
    fn draw_welcome(&mut self, columns: usize, rows: usize) -> Result<(), Box<dyn Error>> {
        let lines = std::mem::take(&mut self.lines);
        if let Some(last) = lines.last() {
            self.blank = last.is_blank();
        }
        let said = lines.iter().rev().find_map(|entry| match entry {
            Entry::Line(line) if !line.is_empty() => Some(line.clone()),
            _ => None,
        });
        if said.is_some() {
            self.said = said;
        }
        let step = match (&self.key_entry, &self.signin) {
            (Some(entry), _) if entry.address => Step::Address {
                text: &entry.key,
                refused: entry.refused.as_deref(),
            },
            (Some(entry), _) => Step::Key {
                hint: entry.hint(),
                typed: entry.key.chars().count(),
                refused: entry.refused.as_deref(),
            },
            (None, Some(signin)) => Step::Browser {
                since: signin.since,
                url: &signin.url,
                opened: signin.opened,
            },
            (None, None) => Step::Pick,
        };
        let Some(welcome) = &self.welcome else {
            return Ok(());
        };
        let (live, cursor) = welcome.rows(columns, rows, &step, self.said.as_ref());
        self.screen.show_cursor(cursor.is_some());
        self.screen
            .draw(&lines, &[], &live, cursor.unwrap_or_default(), None)?;
        Ok(())
    }

    /// The line over the input box: what the model is doing, with a
    /// spinner, while it's busy. While the model loads, which the footer
    /// tells of, it says what can be done meanwhile instead. In shell
    /// mode, it says what the mode is and how to leave it.
    fn status(&self) -> Option<Line> {
        if self.shell_mode {
            return Some(vec![
                span("● Shell mode").bold().yellow(),
                span(" · type a command · ! at an empty prompt exits").dark_gray(),
            ]);
        }
        if !self.ready {
            let doing = match self.status {
                Status::Downloading { .. } => "downloading",
                _ => "loading",
            };
            return match self.provider {
                None => Some(vec![
                    span("● No model yet"),
                    span(format!(
                        " · {}",
                        view::connect_hint(openrouter::key().is_some())
                    ))
                    .dark_gray(),
                ]),
                Some(Kind::Local) => Some(vec![
                    span(format!("● Local model is {doing}")),
                    span(" · /model picks another model or provider").dark_gray(),
                ]),
                Some(_) => None,
            };
        }
        let (frame, verb, details) = self.doing()?;
        Some(vec![
            span(format!("{frame} ")).light_yellow(),
            span(verb).bold(),
            span(format!("  {details}")).dark_gray(),
        ])
    }

    /// The directory at the left, with the details hint and provider/model
    /// at the right. The hint stays available in a narrow terminal.
    fn footer(&mut self) -> Line {
        let (columns, rows) = self.screen.size();
        let action = if self.work.expanded() {
            "Ctrl+O less"
        } else if self.work.available() {
            "Ctrl+O details"
        } else {
            ""
        };
        let left = if self.screen.scrolling() {
            "Scrolled up · Ctrl+End: bottom".to_string()
        } else {
            tilde(&self.cwd)
        };
        let loading = if !self.shell_mode {
            match self.doing() {
                Some((frame, verb, details)) if !self.ready => {
                    let details: Vec<&str> = details.split_whitespace().collect();
                    Some(format!("{frame} {verb} {}", details.join(" ")))
                }
                _ => None,
            }
        } else {
            None
        };
        let right = if self.shell_mode {
            "shell · ! exits".to_string()
        } else {
            match (&loading, self.provider) {
                (Some(loading), _) => loading.clone(),
                (None, Some(provider)) => format!("{provider}/{}", self.model),
                (None, None) => String::new(),
            }
        };
        let width = |text: &str| screen::width(&vec![span(text)]);
        if !action.is_empty() {
            let action = screen::truncate(&vec![span(action)], columns);
            let action_width = screen::width(&action);
            let right = if width(&left) + action_width + width(&right) + 4 <= columns {
                right
            } else {
                String::new()
            };
            let gap = if right.is_empty() { 0 } else { 2 };
            let start = columns - action_width - width(&right) - gap;
            let mut line = screen::truncate(&vec![span(left).dark_gray()], start.saturating_sub(2));
            line.push(span(" ".repeat(start - screen::width(&line))));
            line.extend(action.into_iter().map(|span| span.light_cyan()));
            if !right.is_empty() {
                let styled = if self.shell_mode {
                    span(format!("  {right}")).yellow()
                } else {
                    span(format!("  {right}")).dark_gray()
                };
                line.push(styled);
            }
            self.details_button = Some(Rect::new(
                (self.screen.left() + start) as u16,
                rows.saturating_sub(1) as u16,
                action_width as u16,
                1,
            ));
            return line;
        }
        if self.shell_mode {
            let pad = columns.saturating_sub(width(&left) + width(&right) + 2);
            let mut line: Line = vec![span(left.clone()).dark_gray()];
            if pad >= 2 {
                line.push(span(" ".repeat(pad)));
                line.push(span(right.clone()).yellow());
            } else {
                line.push(span(right.clone()).yellow());
            }
            return screen::truncate(&line, columns);
        }
        let line = match columns.checked_sub(width(&left) + width(&right)) {
            _ if right.is_empty() => left,
            Some(pad) if pad >= 2 => format!("{left}{}{right}", " ".repeat(pad)),
            _ if loading.is_some() => format!("  {right}"),
            _ => left,
        };
        screen::truncate(&vec![span(line).dark_gray()], columns)
    }

    /// What the model is doing while it's busy: a frame of the spinner,
    /// what it is doing, and how that goes.
    fn doing(&self) -> Option<(&'static str, String, String)> {
        const SPINNER: [&str; 4] = ["◐", "◓", "◑", "◒"];
        let seconds = |since: Instant| format!("{}s", since.elapsed().as_secs());
        let percent = |done: usize, total: usize| match total {
            0 => "  0%".to_string(),
            _ => format!("{:>3}%", done * 100 / total),
        };
        let frame =
            |since: Instant| SPINNER[(since.elapsed().as_millis() / 150) as usize % SPINNER.len()];
        let (verb, since, details) = match self.status {
            Status::Idle => return None,
            Status::Running(since) => ("Running…", since, seconds(since)),
            Status::Downloading {
                since, done, total, ..
            } => (
                "Downloading model…",
                since,
                view::download_details(done, total, since.elapsed()),
            ),
            Status::Connecting(since) => ("Connecting to dwim server…", since, seconds(since)),
            Status::Restarting(since) => ("Restarting dwim server…", since, seconds(since)),
            Status::Opening(since) => ("Opening a session…", since, seconds(since)),
            Status::Starting { since, done, total } => (
                "Starting dwim server…",
                since,
                match total {
                    0 => seconds(since),
                    _ => format!("{} · {}", percent(done, total).trim_start(), seconds(since)),
                },
            ),
            Status::Prompting { since, read, total } => (
                "Reading system prompt…",
                since,
                format!("{} · {}", percent(read, total), seconds(since)),
            ),
            Status::Switching(since) => ("Switching model…", since, seconds(since)),
            Status::Reading(since) => ("Reading…", since, seconds(since)),
            Status::Waiting(since) => (
                "Waiting for the model…",
                since,
                format!("another session has it · {}", seconds(since)),
            ),
            Status::Generating { start, tokens } => (
                match self.segment {
                    Segment::Thought => "Thinking…",
                    Segment::Text => "Writing reply…",
                    Segment::Note => "Compacting…",
                },
                start,
                {
                    let mut details = seconds(start);
                    if self.verbose
                        && let Some(rate) = view::rate(tokens as f64, start.elapsed())
                    {
                        details.push_str(&format!(" · {rate:.1} tok/s"));
                    }
                    details
                },
            ),
        };
        Some((frame(since), verb.to_string(), details))
    }
}

/// Keeps whether the dwim server is to be stopped when the shell exits,
/// if `stop` says, and returns what to tell of it, as the `/server
/// on-exit` command asks.
fn server_on_exit(stop: Option<bool>) -> String {
    let kept = Config::load().and_then(|mut config| match stop {
        Some(stop) => {
            config.set_stop_server_on_exit(stop);
            config.save().map(|()| Some(stop))
        }
        None => Ok(config.stop_server_on_exit()),
    });
    match kept {
        Ok(Some(true)) => {
            "The dwim server is stopped when the last shell on it exits · /server on-exit keep changes that"
                .to_string()
        }
        Ok(Some(false)) => {
            "The dwim server keeps running when the shell exits · /server on-exit stop changes that"
                .to_string()
        }
        Ok(None) => {
            "The shell asks whether to stop the dwim server the first time it exits · /server on-exit stop or keep says now"
                .to_string()
        }
        Err(e) => e.to_string(),
    }
}

/// What the terminal is told of a turn that failed with `error`.
fn failed(error: String) -> Report {
    Report {
        state: State::Error,
        progress: None,
        message: error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn does_not_take_pasted_prose_for_a_key() {
        let mut entry = KeyEntry {
            provider: Kind::OpenRouter,
            key: String::new(),
            refused: None,
            address: false,
        };
        entry.paste("Model picker: runs at the gateway, not a key\n");
        assert!(entry.key.is_empty());
        assert!(entry.refused.is_some());
        entry.paste(" vck_0123456789abcdef\n");
        assert_eq!(entry.key, "vck_0123456789abcdef");
        assert!(entry.refused.is_none());
    }

    #[test]
    fn the_event_that_closes_a_menu_is_swallowed_but_a_paste_is_not() {
        let escape = Key::Key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(handoff_swallows(&escape));
        let click = Key::Mouse(crossterm::event::MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 1,
            row: 1,
            modifiers: KeyModifiers::NONE,
        });
        assert!(handoff_swallows(&click));
        let paste = Key::Paste("hello".to_string());
        assert!(!handoff_swallows(&paste));
    }
}
