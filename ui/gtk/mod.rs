//! The GTK interface. Widgets stay on the main thread; the shared worker
//! owns the model and sends back the events of each turn.

mod column;
mod conversation;

use std::{
    cell::{Cell, RefCell},
    env,
    error::Error,
    path::Path,
    rc::Rc,
    sync::mpsc::TryRecvError,
    time::{Duration, Instant},
};

use gtk4::{
    Align, Application, ApplicationWindow, Box as GtkBox, Button, CssProvider, EventControllerKey,
    HeaderBar, Image, Label, Orientation, Overlay, PolicyType, ScrolledWindow, Spinner, TextView,
    WrapMode, gdk, gio, glib, prelude::*,
};

use crate::{
    harness::{Event, Transcript},
    ui::{
        config::Config,
        session::{self, Settings, Status},
        tilde,
        worker::{Reply, Request, Worker},
    },
};

use column::Column;
use conversation::Conversation;

/// How often the window takes what the model's thread has reported.
const POLL: Duration = Duration::from_millis(30);

/// Most replies taken at a time, which leaves GTK time for input even
/// when the model produces tokens faster than the display draws them.
const BATCH: usize = 256;

/// What to do about a model with nowhere to run, as the GTK interface
/// has no `/login` of its own.
const SIGN_IN: &str =
    "Sign in with /login in the terminal interface, or set a provider's API key, then retry.";

/// Runs a graphical session in the current directory. An initial prompt
/// is sent once the model is ready.
pub fn run(
    settings: Settings,
    thinking: bool,
    transcript: Option<&Path>,
    prompt: &str,
) -> Result<(), Box<dyn Error>> {
    gtk4::init()?;
    let style = CssProvider::new();
    style.load_from_data(include_str!("style.css"));
    gtk4::style_context_add_provider_for_display(
        &gdk::Display::default().ok_or("No graphical display is available")?,
        &style,
        gtk4::STYLE_PROVIDER_PRIORITY_APPLICATION,
    );
    if let Some(settings) = gtk4::Settings::default() {
        settings.set_gtk_application_prefer_dark_theme(true);
    }
    let log = Transcript::open(transcript)?;
    let application = Application::builder()
        .application_id("sh.dwim.Dwim")
        // Each process has its own working directory and session.
        .flags(gio::ApplicationFlags::NON_UNIQUE)
        .build();
    let initial = RefCell::new(Some((settings, log, prompt.to_string())));
    application.connect_activate(move |application| {
        if let Some(window) = application.active_window() {
            window.present();
            return;
        }
        if let Some((settings, log, prompt)) = initial.borrow_mut().take() {
            App::open(application, settings, log, thinking, &prompt);
        }
    });
    // The command line has already been parsed by dwim.
    let status = application.run_with_args(&["dwim"]);
    if status != glib::ExitCode::SUCCESS {
        return Err(format!("GTK exited with status {}", i32::from(status)).into());
    }
    Ok(())
}

/// A window and the session it has.
struct App {
    window: ApplicationWindow,
    conversation: Conversation,
    /// Where the user writes a message.
    input: TextView,
    /// Sends the message, or stops the turn in progress.
    send: Button,
    /// Shown once the context window is full.
    compact: Button,
    /// Shown while the session could not be opened.
    retry: Button,
    /// What the session is doing, beside the spinner in `activity`.
    status: Label,
    spinner: Spinner,
    activity: GtkBox,
    placeholder: Label,
    hint: Label,
    /// When the turn in progress began.
    started: Cell<Option<Instant>>,
    /// The model's thread, until the window closes.
    worker: RefCell<Option<Worker>>,
    settings: Settings,
    /// Whether the session is open.
    ready: Cell<bool>,
    /// Whether the session is being opened or a turn is in progress.
    busy: Cell<bool>,
    /// Whether the user stopped the turn in progress.
    interrupted: Cell<bool>,
    /// Whether the model's thread is gone.
    failed: Cell<bool>,
    /// Whether the turn in progress reported an error.
    turn_failed: Cell<bool>,
    /// The command line's prompt, until the session is open to send it.
    initial_prompt: RefCell<Option<String>>,
}

impl App {
    /// Opens the window and starts the session.
    fn open(
        application: &Application,
        settings: Settings,
        log: Transcript,
        thinking: bool,
        prompt: &str,
    ) {
        let window = ApplicationWindow::builder()
            .application(application)
            .title("dwim")
            .default_width(1040)
            .default_height(740)
            .build();
        window.add_css_class("dwim");
        let header = HeaderBar::new();
        let name = Label::new(Some("dwim"));
        name.add_css_class("brand");
        header.pack_start(&name);
        let cwd = env::current_dir().unwrap_or_default();
        let directory = GtkBox::new(Orientation::Horizontal, 8);
        directory.add_css_class("directory");
        directory.append(&Image::from_icon_name("folder-symbolic"));
        let path_label = Label::new(Some(&tilde(&cwd)));
        path_label.set_ellipsize(gtk4::pango::EllipsizeMode::Middle);
        path_label.set_max_width_chars(60);
        directory.append(&path_label);
        directory.set_tooltip_text(Some(&cwd.display().to_string()));
        header.set_title_widget(Some(&directory));
        window.set_titlebar(Some(&header));

        let body = GtkBox::new(Orientation::Vertical, 0);
        let conversation = Conversation::new(thinking);
        body.append(conversation.widget());
        let footer = GtkBox::new(Orientation::Vertical, 8);
        footer.set_margin_top(16);
        footer.set_margin_bottom(22);
        let activity = GtkBox::new(Orientation::Horizontal, 8);
        let spinner = Spinner::new();
        activity.append(&spinner);
        let status = Label::new(Some("Connecting…"));
        status.set_xalign(0.0);
        status.set_hexpand(true);
        status.set_ellipsize(gtk4::pango::EllipsizeMode::End);
        status.add_css_class("status");
        activity.append(&status);
        let retry = Button::with_label("Retry connection");
        retry.add_css_class("recovery");
        retry.set_visible(false);
        activity.append(&retry);
        let compact = Button::with_label("Compact session");
        compact.add_css_class("recovery");
        compact.set_visible(false);
        activity.append(&compact);
        footer.append(&activity);

        let composer = GtkBox::new(Orientation::Vertical, 8);
        composer.add_css_class("composer");
        let input = TextView::builder()
            .wrap_mode(WrapMode::WordChar)
            .accepts_tab(false)
            .build();
        input.update_property(&[gtk4::accessible::Property::Label("Message to dwim")]);
        let input_scroll = ScrolledWindow::builder()
            .child(&input)
            .hexpand(true)
            .min_content_height(40)
            .max_content_height(130)
            .propagate_natural_height(true)
            .hscrollbar_policy(PolicyType::Never)
            .build();
        let overlay = Overlay::new();
        overlay.set_child(Some(&input_scroll));
        let placeholder = Label::new(None);
        placeholder.add_css_class("placeholder");
        placeholder.set_halign(Align::Start);
        placeholder.set_valign(Align::Start);
        placeholder.set_can_target(false);
        overlay.add_overlay(&placeholder);
        composer.append(&overlay);
        let composer_bottom = GtkBox::new(Orientation::Horizontal, 8);
        let model = Label::new(Some(settings.model.name()));
        model.set_xalign(0.0);
        model.set_hexpand(true);
        model.add_css_class("model");
        let provider = settings
            .provider
            .map_or("automatic".to_string(), |p| p.to_string());
        model.set_tooltip_text(Some(&format!("Provider: {provider}")));
        composer_bottom.append(&model);
        let send = Button::from_icon_name("go-up-symbolic");
        send.add_css_class("submit");
        composer_bottom.append(&send);
        composer.append(&composer_bottom);
        footer.append(&composer);
        let hint = Label::new(None);
        hint.set_xalign(1.0);
        hint.add_css_class("hint");
        footer.append(&hint);
        body.append(&Column::new(&footer));
        window.set_child(Some(&body));

        let app = Rc::new(Self {
            window,
            conversation,
            input,
            send,
            compact,
            retry,
            status,
            spinner,
            activity,
            placeholder,
            hint,
            started: Cell::new(None),
            worker: RefCell::new(None),
            settings,
            ready: Cell::new(false),
            busy: Cell::new(false),
            interrupted: Cell::new(false),
            failed: Cell::new(false),
            turn_failed: Cell::new(false),
            initial_prompt: RefCell::new((!prompt.is_empty()).then(|| prompt.to_string())),
        });
        app.connect();
        app.start(log);
        app.window.present();
        app.input.grab_focus();

        glib::timeout_add_local(POLL, move || {
            for _ in 0..BATCH {
                let Some(reply) = app.worker.borrow().as_ref().map(Worker::try_recv) else {
                    return glib::ControlFlow::Break;
                };
                match reply {
                    Ok(reply) => app.receive(reply),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        if !app.failed.replace(true) {
                            app.error(
                                "The model worker stopped. Close this window and run dwim --gtk again.",
                            );
                            app.ready.set(false);
                            app.set_busy(false);
                        }
                        break;
                    }
                }
            }
            glib::ControlFlow::Continue
        });
    }

    /// Connects the buttons, the keys, and closing the window.
    fn connect(self: &Rc<Self>) {
        let app = Rc::downgrade(self);
        self.send.connect_clicked(move |_| {
            if let Some(app) = app.upgrade() {
                if app.busy.get() {
                    app.interrupt();
                } else {
                    app.submit();
                }
            }
        });
        let app = Rc::downgrade(self);
        self.input.buffer().connect_changed(move |_| {
            if let Some(app) = app.upgrade() {
                app.controls();
            }
        });
        let keys = EventControllerKey::new();
        let app = Rc::downgrade(self);
        keys.connect_key_pressed(move |_, key, _, modifiers| {
            if let Some(app) = app.upgrade()
                && matches!(key, gdk::Key::Return | gdk::Key::KP_Enter)
                && !modifiers.contains(gdk::ModifierType::SHIFT_MASK)
            {
                app.submit();
                return glib::Propagation::Stop;
            }
            glib::Propagation::Proceed
        });
        self.input.add_controller(keys);
        let keys = EventControllerKey::new();
        let app = Rc::downgrade(self);
        keys.connect_key_pressed(move |_, key, _, _| {
            if key == gdk::Key::Escape
                && let Some(app) = app.upgrade()
                && app.busy.get()
            {
                app.interrupt();
                return glib::Propagation::Stop;
            }
            glib::Propagation::Proceed
        });
        self.window.add_controller(keys);
        let app = Rc::downgrade(self);
        self.compact.connect_clicked(move |_| {
            if let Some(app) = app.upgrade() {
                app.compact.set_visible(false);
                app.request(Request::Compact);
            }
        });
        let app = Rc::downgrade(self);
        self.retry.connect_clicked(move |_| {
            if let Some(app) = app.upgrade() {
                match session::provider(app.settings.provider, app.settings.model) {
                    Ok(Some(provider)) => {
                        app.retry.set_visible(false);
                        app.request(Request::Model(provider, app.settings.model));
                        app.status.set_text("Connecting…");
                    }
                    Ok(None) => app.error(&app.nowhere()),
                    Err(error) => app.error(&error.to_string()),
                }
            }
        });
        let app = Rc::downgrade(self);
        self.window.connect_close_request(move |_| {
            if let Some(app) = app.upgrade() {
                app.shutdown();
            }
            glib::Propagation::Proceed
        });
    }

    /// Starts the model's thread, which opens the session.
    fn start(&self, log: Transcript) {
        if let Some(path) = log.path() {
            self.status
                .set_tooltip_text(Some(&format!("Transcript: {}", path.display())));
        }
        *self.worker.borrow_mut() = Some(Worker::spawn(self.settings.clone(), log, false));
        self.set_busy(true);
        // The thread waits for a provider if the model has none, and
        // reports any other reason it cannot open the session itself.
        if let Ok(None) = session::provider(self.settings.provider, self.settings.model) {
            self.error(&self.nowhere());
            self.retry.set_visible(true);
            self.set_busy(false);
        }
    }

    /// Why the model has nowhere to run, and what to do about it.
    fn nowhere(&self) -> String {
        let why = Config::load().map_or_else(
            |e| e.to_string(),
            |config| session::nowhere(self.settings.model, &config),
        );
        format!("{why}\n{SIGN_IN}")
    }

    /// Sends what the user wrote, if the session is free to take it.
    fn submit(&self) {
        if !self.ready.get() || self.busy.get() {
            return;
        }
        let buffer = self.input.buffer();
        let text = buffer.text(&buffer.start_iter(), &buffer.end_iter(), false);
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        self.conversation.user(text);
        self.request(Request::Message(text.to_string()));
        buffer.set_text("");
        self.input.grab_focus();
    }

    /// Asks the model's thread for something, as a turn in progress.
    fn request(&self, request: Request) {
        self.interrupted.set(false);
        self.turn_failed.set(false);
        self.started.set(Some(Instant::now()));
        self.status.set_text("Working…");
        self.set_busy(true);
        if let Some(worker) = self.worker.borrow().as_ref() {
            worker.send(request);
        }
    }

    /// Stops the turn in progress.
    fn interrupt(&self) {
        if self.busy.get() && self.ready.get() {
            self.interrupted.set(true);
            if let Some(worker) = self.worker.borrow().as_ref() {
                worker.interrupt();
            }
            self.status.set_text("Stopping…");
            self.controls();
        }
    }

    /// Shows what the model's thread has reported.
    fn receive(&self, reply: Reply) {
        match reply {
            Reply::Ready(_) => {
                self.ready.set(true);
                self.status.set_text("Ready");
                self.set_busy(false);
                let prompt = self.initial_prompt.borrow_mut().take();
                if let Some(prompt) = prompt {
                    self.conversation.user(&prompt);
                    self.request(Request::Message(prompt));
                }
            }
            Reply::Event(event) => {
                if !self.interrupted.get() {
                    match &event {
                        Event::Thought(_) => self.status.set_text("Thinking…"),
                        Event::Text(_) => self.status.set_text("Replying…"),
                        Event::Call { name, .. } => {
                            self.status.set_text(&format!("Running {name}…"))
                        }
                        Event::Progress(progress) => {
                            self.status.set_text(&format!("Running… {}", progress.line))
                        }
                        Event::Compacting => self.status.set_text("Compacting conversation…"),
                        _ => {}
                    }
                }
                if matches!(event, Event::Cut) {
                    self.compact.set_visible(true);
                }
                self.conversation.event(event);
            }
            Reply::Done(_) => {
                let elapsed = self
                    .started
                    .take()
                    .map_or(0, |start| start.elapsed().as_secs());
                self.conversation.complete(&if self.interrupted.get() {
                    "Stopped. You can continue in this session.".to_string()
                } else if self.turn_failed.get() {
                    "Request failed. You can try again.".to_string()
                } else if self.compact.is_visible() {
                    "Compact this session to continue.".to_string()
                } else {
                    format!("Finished in {elapsed}s")
                });
                self.status.set_text("Ready");
                self.set_busy(false);
            }
            Reply::Status(status) => {
                if !self.interrupted.get() {
                    self.status.set_text(&status_text(status));
                }
            }
            Reply::Notice(text) => self.conversation.notice(&text),
            Reply::Error(error) => self.error(&error),
            Reply::Unopened(error) => {
                self.ready.set(false);
                self.error(&error);
                self.retry.set_visible(true);
                self.set_busy(false);
            }
            Reply::Failed(error) => {
                self.ready.set(false);
                self.failed.set(true);
                self.error(&error);
                self.set_busy(false);
            }
            Reply::Reopened | Reply::Model { .. } | Reply::ThinkingBudget(_) | Reply::Auto(_) => {}
        }
    }

    /// Shows an error in the conversation.
    fn error(&self, message: &str) {
        self.turn_failed.set(true);
        self.status.set_text("Could not complete the request");
        self.conversation.notice(message);
    }

    /// Sets whether the session is at work, and the controls to match.
    fn set_busy(&self, busy: bool) {
        self.busy.set(busy);
        self.spinner.set_spinning(busy);
        self.controls();
    }

    /// Sets the controls to what the session can do now.
    fn controls(&self) {
        let idle = self.ready.get() && !self.busy.get();
        let running = self.ready.get() && self.busy.get();
        let buffer = self.input.buffer();
        let draft = buffer.text(&buffer.start_iter(), &buffer.end_iter(), false);
        self.placeholder.set_visible(draft.is_empty());
        self.placeholder.set_text(if running {
            "Draft your next message…"
        } else {
            "Ask dwim to work on something…"
        });
        self.send.set_icon_name(if running {
            "media-playback-stop-symbolic"
        } else {
            "go-up-symbolic"
        });
        self.send.set_tooltip_text(Some(if running {
            "Stop response (Esc)"
        } else {
            "Send message (Enter)"
        }));
        self.send
            .update_property(&[gtk4::accessible::Property::Label(if running {
                "Stop response"
            } else {
                "Send message"
            })]);
        self.send.set_sensitive(if running {
            !self.interrupted.get()
        } else {
            idle && !draft.trim().is_empty()
        });
        self.compact.set_sensitive(idle);
        self.activity
            .set_visible(self.busy.get() || !self.ready.get() || self.compact.is_visible());
        self.hint.set_text(if running {
            "Esc to stop"
        } else {
            "Enter to send · Shift Enter for a new line"
        });
    }

    /// Hangs up on the model's thread as the window closes.
    fn shutdown(&self) {
        if let Some(worker) = self.worker.borrow_mut().take() {
            worker.finish(self.ready.get());
        }
    }
}

/// What the server is doing while the session waits on it.
fn status_text(status: Status) -> String {
    match status {
        Status::Downloading { file, done, total } => match total {
            Some(total) => format!(
                "Downloading {file} · {:.0}%",
                100.0 * done as f64 / total.max(1) as f64
            ),
            None => format!("Downloading {file} · {} MiB", done / (1024 * 1024)),
        },
        Status::Device(device) => format!("Loading on {device}…"),
        Status::Sized(size) => format!("Preparing {} tokens of context…", size.context),
        Status::Weights { done, total } => format!("Loading model · {done}/{total}"),
        Status::Prompting { read, total } => format!("Reading system prompt · {read}/{total}"),
        Status::Busy => "Waiting for another session…".to_string(),
        Status::Restarting => "Restarting model server…".to_string(),
        Status::Starting => "Starting model server…".to_string(),
        Status::Opening => "Opening conversation…".to_string(),
    }
}
