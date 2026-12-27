//! The session transcript, with streamed replies and folded thinking and tools.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use gtk4::{
    Align, Box as GtkBox, Expander, Label, Orientation, PolicyType, ScrolledWindow, Spinner,
    TextBuffer, TextView, WrapMode, glib, pango, prelude::*,
};

use crate::{harness::Event, ui::gtk::column::Column};

/// The conversation, as a scrolling column of the user's messages and
/// the model's replies.
pub struct Conversation {
    scroll: ScrolledWindow,
    rows: GtkBox,
    /// The reply being shown, until the turn is over.
    assistant: RefCell<Option<GtkBox>>,
    /// The piece of the reply being streamed, and which kind it is.
    active: RefCell<Option<(Segment, TextBuffer)>>,
    /// The tool call whose output has not come yet.
    tool: RefCell<Option<TextBuffer>>,
    /// The tool calls in a row being shown together.
    activity: RefCell<Option<Activity>>,
    /// Whether thinking is shown unfolded.
    thinking: bool,
    /// Whether the view stays at the bottom as the conversation grows.
    follow: Rc<Cell<bool>>,
    /// What is shown until the conversation begins.
    welcome: GtkBox,
}

/// Consecutive tool calls, folded under one line that counts them.
struct Activity {
    rows: GtkBox,
    label: Label,
    spinner: Spinner,
    count: usize,
}

/// A kind of streamed text, each shown in a part of its own.
#[derive(Clone, Copy, PartialEq)]
enum Segment {
    Text,
    Thought,
    Note,
}

impl Conversation {
    /// An empty conversation, with thinking unfolded if `thinking` is set.
    pub fn new(thinking: bool) -> Self {
        let rows = GtkBox::new(Orientation::Vertical, 28);
        rows.set_margin_top(40);
        rows.set_margin_bottom(12);
        let welcome = GtkBox::new(Orientation::Vertical, 8);
        welcome.add_css_class("welcome");
        welcome.append(&label("◈", "mark"));
        welcome.append(&label("What would you like to work on?", "welcome-title"));
        welcome.append(&label("Ask dwim to work in this directory.", "muted"));
        rows.append(&welcome);
        let scroll = ScrolledWindow::builder()
            .child(&Column::new(&rows))
            .vexpand(true)
            .hscrollbar_policy(PolicyType::Never)
            .build();
        let follow = Rc::new(Cell::new(true));
        let adjustment = scroll.vadjustment();
        let upper = Rc::new(Cell::new(adjustment.upper()));
        adjustment.connect_value_changed({
            let follow = follow.clone();
            let upper = upper.clone();
            move |adjustment| {
                let at_bottom =
                    adjustment.value() + adjustment.page_size() >= adjustment.upper() - 32.0;
                // Returning to the bottom resumes following even while a
                // range update is pending. Only moves away from the bottom
                // need the guard against GTK adjusting growing content.
                if at_bottom || adjustment.upper() == upper.get() {
                    follow.set(at_bottom);
                }
            }
        });
        adjustment.connect_changed({
            let follow = follow.clone();
            move |adjustment| {
                // Allocate the viewport before moving its contents.
                let adjustment = adjustment.clone();
                let follow = follow.clone();
                let upper = upper.clone();
                glib::idle_add_local_once(move || {
                    if follow.get() {
                        adjustment
                            .set_value((adjustment.upper() - adjustment.page_size()).max(0.0));
                    }
                    upper.set(adjustment.upper());
                });
            }
        });
        Self {
            scroll,
            rows,
            assistant: RefCell::new(None),
            active: RefCell::new(None),
            tool: RefCell::new(None),
            activity: RefCell::new(None),
            thinking,
            follow,
            welcome,
        }
    }

    /// The widget to put in a window.
    pub fn widget(&self) -> &ScrolledWindow {
        &self.scroll
    }

    /// Adds a message from the user, and scrolls to it.
    pub fn user(&self, text: &str) {
        self.finish();
        self.follow.set(true);
        self.welcome.set_visible(false);
        let message = label(text, "user-message");
        message.set_selectable(true);
        message.set_halign(Align::End);
        message.set_max_width_chars(72);
        message.set_margin_start(64);
        self.rows.append(&message);
    }

    /// Adds something the interface itself says, in the reply.
    pub fn notice(&self, text: &str) {
        self.active.borrow_mut().take();
        self.end_activity();
        self.welcome.set_visible(false);
        let message = label(text, "muted");
        message.set_selectable(true);
        self.response().append(&message);
    }

    /// Shows an event of the turn in progress.
    pub fn event(&self, event: Event) {
        match event {
            Event::Text(text) => self.stream(Segment::Text, &text),
            Event::Thought(text) => self.stream(Segment::Thought, &text),
            Event::Note(text) => self.stream(Segment::Note, &text),
            Event::Call { name, detail, .. } => {
                self.active.borrow_mut().take();
                let mut activity = self.activity.borrow_mut();
                let group = activity.get_or_insert_with(|| {
                    let rows = GtkBox::new(Orientation::Vertical, 6);
                    rows.add_css_class("tool-list");
                    let title = GtkBox::new(Orientation::Horizontal, 8);
                    title.add_css_class("activity-summary");
                    let spinner = Spinner::new();
                    title.append(&spinner);
                    let label = label("", "muted");
                    title.append(&label);
                    let expander = Expander::builder()
                        .label_widget(&title)
                        .child(&rows)
                        .build();
                    self.response().append(&expander);
                    Activity {
                        rows,
                        label,
                        spinner,
                        count: 0,
                    }
                });
                group.count += 1;
                group.label.set_text(&format!("Running {name}"));
                group.spinner.set_visible(true);
                group.spinner.start();
                let view = text_view(true);
                view.add_css_class("tool-output");
                view.set_top_margin(12);
                view.set_bottom_margin(12);
                view.set_left_margin(12);
                view.set_right_margin(12);
                let buffer = view.buffer();
                append(&buffer, &detail);
                let title = label(
                    &format!("{name}  {}", detail.lines().next().unwrap_or("")),
                    "small",
                );
                title.set_wrap(false);
                title.set_ellipsize(pango::EllipsizeMode::End);
                let expander = Expander::builder()
                    .label_widget(&title)
                    .child(&view)
                    .build();
                group.rows.append(&expander);
                *self.tool.borrow_mut() = Some(buffer);
            }
            Event::Output(output) => {
                if let Some(buffer) = self.tool.borrow_mut().take() {
                    append(&buffer, "\n\n");
                    append(&buffer, &output);
                } else {
                    let buffer = self.folded("Tool output", false, true);
                    append(&buffer, &output);
                }
                if let Some(activity) = self.activity.borrow().as_ref() {
                    activity.settled();
                }
            }
            Event::Compacting => self.notice("Compacting older messages…"),
            Event::Compacted { before, after } => self.notice(&format!(
                "Conversation compacted from {before} to {after} tokens."
            )),
            Event::Cut => {
                self.notice("The context window is full. Compact this session to continue.")
            }
            Event::Plan(plan) if !plan.is_empty() => {
                let mut text = plan
                    .steps()
                    .iter()
                    .map(|step| format!("{} {}", if step.done { "✓" } else { "○" }, step.text))
                    .collect::<Vec<_>>()
                    .join("\n");
                if !plan.assumes().is_empty() {
                    text.push_str("\n\n");
                    text.push_str(&plan.assumes().join("\n"));
                }
                let buffer = self.folded("Plan", false, false);
                append(&buffer, &text);
            }
            Event::Token
            | Event::Step { .. }
            | Event::Stepped { .. }
            | Event::Progress(_)
            | Event::Plan(_) => {}
        }
    }

    /// Ends the reply with a line on how the turn went.
    pub fn complete(&self, text: &str) {
        self.response().append(&label(text, "completion"));
        self.finish();
    }

    /// Ends the reply, so what comes next starts another.
    pub fn finish(&self) {
        self.active.borrow_mut().take();
        self.end_activity();
        self.assistant.borrow_mut().take();
    }

    /// Ends the run of tool calls being shown together.
    fn end_activity(&self) {
        self.tool.borrow_mut().take();
        if let Some(activity) = self.activity.borrow_mut().take() {
            activity.settled();
        }
    }

    /// Adds streamed text to the part of its kind, starting one if the
    /// kind changed.
    fn stream(&self, segment: Segment, text: &str) {
        if text.is_empty() {
            return;
        }
        self.end_activity();
        let mut active = self.active.borrow_mut();
        if active.as_ref().is_none_or(|(kind, _)| *kind != segment) {
            let buffer = match segment {
                Segment::Text => {
                    let view = text_view(false);
                    view.update_property(&[gtk4::accessible::Property::Label("dwim reply")]);
                    self.response().append(&view);
                    view.buffer()
                }
                Segment::Thought => self.folded("Thinking", self.thinking, false),
                Segment::Note => self.folded("Compaction summary", false, false),
            };
            *active = Some((segment, buffer));
        }
        append(&active.as_ref().unwrap().1, text);
    }

    /// A folded part of the reply under `title`, and the text in it.
    fn folded(&self, title: &str, expanded: bool, monospace: bool) -> TextBuffer {
        let view = text_view(monospace);
        view.set_margin_start(20);
        view.set_margin_top(8);
        view.update_property(&[gtk4::accessible::Property::Label(title)]);
        let expander = Expander::builder()
            .label(title)
            .child(&view)
            .expanded(expanded)
            .build();
        expander.add_css_class("thought");
        self.response().append(&expander);
        view.buffer()
    }

    /// The reply being shown, started if there is none.
    fn response(&self) -> GtkBox {
        self.welcome.set_visible(false);
        self.assistant
            .borrow_mut()
            .get_or_insert_with(|| {
                let row = GtkBox::new(Orientation::Vertical, 12);
                let heading = GtkBox::new(Orientation::Horizontal, 8);
                heading.append(&label("◈", "mark"));
                heading.append(&label("dwim", "assistant-name"));
                heading.set_margin_bottom(1);
                row.append(&heading);
                self.rows.append(&row);
                row
            })
            .clone()
    }
}

impl Activity {
    /// Shows that no tool is running, and how many have.
    fn settled(&self) {
        self.spinner.stop();
        self.spinner.set_visible(false);
        self.label.set_text(&format!(
            "{} tool {}",
            self.count,
            if self.count == 1 { "call" } else { "calls" }
        ));
    }
}

/// A wrapping, left-aligned label with a style class.
fn label(text: &str, class: &str) -> Label {
    let label = Label::new(Some(text));
    label.set_xalign(0.0);
    label.set_wrap(true);
    label.set_wrap_mode(pango::WrapMode::WordChar);
    label.add_css_class(class);
    label
}

/// A read-only view of text that can be selected and added to.
fn text_view(monospace: bool) -> TextView {
    TextView::builder()
        .editable(false)
        .cursor_visible(false)
        .wrap_mode(WrapMode::WordChar)
        .monospace(monospace)
        .pixels_above_lines(3)
        .pixels_below_lines(3)
        .build()
}

/// Adds text at the end of a buffer.
fn append(buffer: &TextBuffer, text: &str) {
    buffer.insert(&mut buffer.end_iter(), text);
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[gtk4::test]
    fn streamed_reply_keeps_thinking_and_tool_output_separate() {
        let conversation = Conversation::new(false);
        conversation.user("Explain café.rs");
        conversation.event(Event::Thought("Read ".into()));
        let thought = conversation.active.borrow().as_ref().unwrap().1.clone();
        conversation.event(Event::Thought("the file first.".into()));
        conversation.event(Event::Text("I’ll check it.".into()));
        let first = conversation.active.borrow().as_ref().unwrap().1.clone();
        conversation.event(Event::Call {
            arguments: Default::default(),
            name: "read".into(),
            detail: "café.rs".into(),
        });
        let tool = conversation.tool.borrow().as_ref().unwrap().clone();
        conversation.event(Event::Output("fn main() {}".into()));
        conversation.event(Event::Text("It has ".into()));
        conversation.event(Event::Text("an empty main.".into()));
        let last = conversation.active.borrow().as_ref().unwrap().1.clone();
        conversation.finish();

        assert_eq!(text(&thought), "Read the file first.");
        assert_eq!(text(&first), "I’ll check it.");
        assert!(text(&tool).contains("café.rs"));
        assert!(text(&tool).contains("fn main() {}"));
        assert_eq!(text(&last), "It has an empty main.");
        let expander = conversation
            .rows
            .last_child()
            .unwrap()
            .first_child()
            .unwrap()
            .next_sibling()
            .unwrap()
            .downcast::<Expander>()
            .unwrap();
        assert!(!expander.is_expanded());
    }

    #[gtk4::test]
    fn follow_up_does_not_append_to_the_previous_reply() {
        let conversation = Conversation::new(true);
        conversation.event(Event::Text("Previous reply".into()));
        let previous = conversation.active.borrow().as_ref().unwrap().1.clone();
        conversation.event(Event::Thought("Previous thought".into()));
        conversation.finish();
        conversation.user("Follow up");
        conversation.event(Event::Text("Fresh reply".into()));
        let current = conversation.active.borrow().as_ref().unwrap().1.clone();
        assert_eq!(text(&previous), "Previous reply");
        assert_eq!(text(&current), "Fresh reply");
    }

    #[gtk4::test]
    fn consecutive_tools_keep_their_own_output_in_one_disclosure() {
        let conversation = Conversation::new(false);
        conversation.user("Read two files");
        conversation.event(Event::Call {
            arguments: Default::default(),
            name: "read".into(),
            detail: "one.rs".into(),
        });
        let first = conversation.tool.borrow().as_ref().unwrap().clone();
        conversation.event(Event::Output("first file".into()));
        let group = conversation
            .activity
            .borrow()
            .as_ref()
            .unwrap()
            .rows
            .clone();
        conversation.event(Event::Call {
            arguments: Default::default(),
            name: "read".into(),
            detail: "two.rs".into(),
        });
        let second = conversation.tool.borrow().as_ref().unwrap().clone();
        conversation.event(Event::Output("second file".into()));
        assert_eq!(conversation.activity.borrow().as_ref().unwrap().rows, group);
        let disclosure = conversation
            .response()
            .last_child()
            .unwrap()
            .downcast::<Expander>()
            .unwrap();
        assert!(!disclosure.is_expanded());
        disclosure.set_expanded(true);
        assert!(text(&first).contains("first file"));
        assert!(!text(&first).contains("second file"));
        assert!(text(&second).contains("second file"));
        conversation.event(Event::Text("Both files are read.".into()));
        assert!(conversation.activity.borrow().is_none());
    }

    #[gtk4::test]
    fn streamed_content_follows_the_bottom_until_the_user_scrolls_up() {
        let conversation = Conversation::new(false);
        let window = gtk4::Window::builder()
            .default_width(400)
            .default_height(250)
            .child(conversation.widget())
            .build();
        conversation.user("Read this");
        window.present();
        conversation.event(Event::Text("A line of output.\n".repeat(40)));
        layout(&conversation);
        conversation.finish();
        conversation.user("One more question");
        layout(&conversation);
        conversation.event(Event::Thought("I will answer that.".into()));
        layout(&conversation);
        conversation.event(Event::Text("Another answer.\n".repeat(10)));
        layout(&conversation);
        let adjustment = conversation.scroll.vadjustment();
        assert!(adjustment.upper() > adjustment.page_size());
        assert_at_bottom(&conversation);

        adjustment.set_value(0.0);
        conversation.event(Event::Text("Another line.\n".repeat(20)));
        layout(&conversation);
        assert_eq!(adjustment.value(), 0.0);

        // Return to the bottom as the range changes, before the deferred
        // scroll updates its cached range. Further output must follow.
        let resume = adjustment.connect_changed({
            let upper = adjustment.upper();
            let pending = Cell::new(true);
            move |adjustment| {
                if adjustment.upper() > upper && pending.replace(false) {
                    adjustment.set_value(adjustment.upper() - adjustment.page_size());
                }
            }
        });
        conversation.event(Event::Text("Returning to the bottom.\n".repeat(20)));
        layout(&conversation);
        adjustment.disconnect(resume);
        conversation.event(Event::Text("The final line.\n".repeat(20)));
        layout(&conversation);
        assert_at_bottom(&conversation);
        window.close();
    }

    #[track_caller]
    fn assert_at_bottom(conversation: &Conversation) {
        let adjustment = conversation.scroll.vadjustment();
        assert!(
            (adjustment.value() + adjustment.page_size() - adjustment.upper()).abs() < 1.0,
            "scroll value {}, page size {}, upper {}, following {}",
            adjustment.value(),
            adjustment.page_size(),
            adjustment.upper(),
            conversation.follow.get(),
        );
        let bounds = conversation
            .rows
            .last_child()
            .unwrap()
            .compute_bounds(&conversation.scroll)
            .unwrap();
        assert!(bounds.y() + bounds.height() <= conversation.scroll.height() as f32);
    }

    fn layout(conversation: &Conversation) {
        let run = glib::MainLoop::new(None, false);
        let clock = conversation.scroll.frame_clock().unwrap();
        let painted = Rc::new(Cell::new(false));
        let signal = clock.connect_after_paint({
            let painted = painted.clone();
            move |_| painted.set(true)
        });
        // Inspect painted frames only after GTK's deferred text layout and
        // scrolling callbacks. Continuously requesting frames can starve
        // those idle callbacks on a slow renderer.
        let settled =
            glib::timeout_add_local_full(Duration::from_millis(1), glib::Priority::LOW, {
                let previous = Cell::new(None);
                let scroll = conversation.scroll.clone();
                let rows = conversation.rows.clone();
                let run = run.clone();
                move || {
                    if painted.replace(false) {
                        let adjustment = scroll.vadjustment();
                        let bounds = rows.last_child().unwrap().compute_bounds(&scroll).unwrap();
                        let state = (
                            adjustment.value(),
                            adjustment.page_size(),
                            adjustment.upper(),
                            bounds.y() + bounds.height(),
                        );
                        if previous.replace(Some(state)) == Some(state) {
                            run.quit();
                            return glib::ControlFlow::Break;
                        }
                        scroll.queue_draw();
                    }
                    glib::ControlFlow::Continue
                }
            });
        let expired = Rc::new(Cell::new(false));
        let timeout = glib::timeout_add_local_once(Duration::from_secs(5), {
            let expired = expired.clone();
            let run = run.clone();
            move || {
                expired.set(true);
                run.quit();
            }
        });
        conversation.scroll.queue_draw();
        run.run();
        clock.disconnect(signal);
        if expired.get() {
            settled.remove();
        } else {
            timeout.remove();
        }
        assert!(
            !expired.get(),
            "GTK did not finish laying out the conversation"
        );
    }

    fn text(buffer: &TextBuffer) -> String {
        buffer
            .text(&buffer.start_iter(), &buffer.end_iter(), false)
            .to_string()
    }
}
