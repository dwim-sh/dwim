//! The welcome the shell opens on the first time dwim is used, in place
//! of the whole screen: the robot, hovering, and under it one line to
//! pick where the model runs on, this machine, the cloud or the user's
//! own server, with what the one the cursor is on is, and what it
//! requires.

use std::{env, time::Instant};

use ratatui::{
    style::{Color, Style, Stylize},
    text::Span,
};

use crate::{model::Model, providers::Kind};

use super::{
    screen::{self, Line, span},
    view,
};

/// Where to start, and which the cursor is on: this machine, the cloud,
/// at one of its hosts, or the user's own server.
pub struct Welcome {
    machine: Offer,
    /// The hosts, of which there is one at least, and which of them the
    /// cloud shows.
    hosts: Vec<Offer>,
    host: usize,
    /// The host the cursor is on in the list of them, while it is dropped
    /// down.
    dropped: Option<usize>,
    server: Offer,
    place: Place,
    /// When the welcome opened, which the robot's hovering goes by.
    since: Instant,
    /// Whether the terminal takes colours of 24 bits, and not only the
    /// 256 the robot is drawn in otherwise.
    truecolor: bool,
}

/// A place the model can run.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Machine,
    Cloud,
    Server,
}

/// A provider to start on, the model that would run there, and how
/// things stand with it.
pub struct Offer {
    pub provider: Kind,
    pub name: &'static str,
    pub model: Model,
    pub standing: Standing,
}

/// How things stand with a provider offered.
pub enum Standing {
    /// No model runs there, and why: it is not to be started on.
    Unsupported(String),
    /// The model runs on this machine, from weights that are downloaded
    /// or not.
    Weights(Fetched),
    /// The model can run there as things are: there is a key to the
    /// host, or the address of the server is kept.
    Ready,
    /// The host wants a key first, or the server its address.
    Wanted,
}

/// How much of a model's weights are on this machine.
pub enum Fetched {
    /// None of them, which are this many bytes to download.
    Missing(u64),
    /// Some of the files.
    Partial,
    /// All of them.
    Here,
    /// They are being downloaded: how many bytes so far, out of how many,
    /// and the seconds left, once that can be told.
    Downloading {
        done: u64,
        total: u64,
        left: Option<u64>,
    },
    /// The download failed, and why.
    Failed(String),
}

/// What enter does at the place the cursor is on.
#[derive(Debug, PartialEq)]
pub enum Entered {
    /// Start on the model at the provider, which may want a key first.
    Start(Kind, Model),
    /// Download the model's weights, and start on it once they are here.
    Download(Model),
    /// Nothing: no model runs there, or its weights are on their way.
    Nothing,
}

/// The step under way at the place the cursor is on, which is shown
/// under it.
pub enum Step<'a> {
    /// None: the places are to pick from.
    Pick,
    /// A sign-in in the browser, since when, at this address, which the
    /// browser was `opened` at or was not.
    Browser {
        since: Instant,
        url: &'a str,
        opened: bool,
    },
    /// A key being entered, of this many characters so far: what is
    /// asked for, and what was wrong with the last thing pasted.
    Key {
        hint: String,
        typed: usize,
        refused: Option<&'a str>,
    },
    /// An address being entered, and what was wrong with the last.
    Address {
        text: &'a str,
        refused: Option<&'a str>,
    },
}

impl Welcome {
    /// A welcome that offers this `machine`, the `hosts` and the user's
    /// own `server`, on this machine if a model can run on it, and on the
    /// cloud otherwise.
    pub fn new(machine: Offer, hosts: Vec<Offer>, server: Offer) -> Self {
        let place = match machine.standing {
            Standing::Unsupported(_) => Place::Cloud,
            _ => Place::Machine,
        };
        Self {
            machine,
            hosts,
            host: 0,
            dropped: None,
            server,
            place,
            since: Instant::now(),
            truecolor: truecolor(),
        }
    }

    /// Moves the cursor to the next place, to the right or to the left,
    /// if there is one that way, and the hosts are not dropped down.
    pub fn turn(&mut self, right: bool) {
        if self.dropped.is_some() {
            return;
        }
        self.place = match (self.place, right) {
            (Place::Machine, true) | (Place::Server, false) => Place::Cloud,
            (Place::Cloud, true) => Place::Server,
            (Place::Cloud, false) => Place::Machine,
            (place, _) => place,
        };
    }

    /// Drops the hosts of the cloud down, if the cursor is on it and the
    /// step is down; with them down, moves over them, down or up, coming
    /// round at the ends.
    pub fn step(&mut self, down: bool) {
        let hosts = self.hosts.len();
        match self.dropped {
            Some(at) if hosts > 0 => {
                self.dropped = Some((at + if down { 1 } else { hosts - 1 }) % hosts);
            }
            None if down && self.place == Place::Cloud && hosts > 1 => {
                self.dropped = Some(self.host);
            }
            _ => {}
        }
    }

    /// Puts the hosts back up, if they are dropped down, with the cloud
    /// at the host it was, and says whether they were.
    pub fn close(&mut self) -> bool {
        self.dropped.take().is_some()
    }

    /// What enter does at the place the cursor is on. With the hosts
    /// dropped down, it picks the one the cursor is on, and no more.
    pub fn entered(&mut self) -> Entered {
        if let Some(at) = self.dropped.take() {
            self.host = at;
            return Entered::Nothing;
        }
        let offer = self.offer();
        match &offer.standing {
            Standing::Unsupported(_) | Standing::Weights(Fetched::Downloading { .. }) => {
                Entered::Nothing
            }
            Standing::Weights(Fetched::Here) | Standing::Ready | Standing::Wanted => {
                Entered::Start(offer.provider, offer.model)
            }
            Standing::Weights(_) => Entered::Download(offer.model),
        }
    }

    /// Whether the cursor is on this machine.
    pub fn on_machine(&self) -> bool {
        self.place == Place::Machine
    }

    /// Shows the weights of the model that runs on this machine as
    /// `fetched`.
    pub fn set_weights(&mut self, fetched: Fetched) {
        if let Standing::Weights(weights) = &mut self.machine.standing {
            *weights = fetched;
        }
    }

    /// The welcome as rows that fill a screen of `columns` by `height`,
    /// and where the cursor is in them, if something is being typed: the
    /// robot, as large as there is room for, or the name alone where
    /// there is none; the places on a line, the one the cursor is on
    /// lit; what that place is and what it requires, or the `step` under
    /// way there, with what was last `said`, if anything; and the keys.
    pub fn rows(
        &self,
        columns: usize,
        height: usize,
        step: &Step,
        said: Option<&Line>,
    ) -> (Vec<Line>, Option<(usize, usize)>) {
        let mut below = vec![
            Line::new(),
            centered(self.selector(step), columns),
            Line::new(),
        ];
        let (details, cursor) = self.details(step, said, columns);
        let at = below.len();
        below.extend(details);
        below.push(centered(self.keys(step, columns), columns));

        let room = height.saturating_sub(below.len());
        let fits = |art: &[&str]| room > art.len() / 2 && columns >= art[0].len();
        let arts: [&[&str]; 3] = [&BODY, &SMALL, &HEAD];
        let mut rows = match arts.into_iter().find(|art| fits(art)) {
            Some(art) => self.drawing(art, columns),
            None => vec![centered(vec![span("dwim").bold()], columns)],
        };
        let top = rows.len();
        rows.extend(below);

        let above = height.saturating_sub(rows.len()) / 2;
        let under = height.saturating_sub(rows.len() + above);
        let cursor = cursor.map(|(row, column)| (above + top + at + row, column));
        let mut screen = vec![Line::new(); above];
        screen.extend(rows.iter().map(|row| screen::truncate(row, columns)));
        screen.extend(vec![Line::new(); under]);
        (screen, cursor)
    }

    /// The robot of `art`, two of its pixels to a cell, in the middle of
    /// `columns`: it appears from the top down, then hovers, a pixel up
    /// and a pixel down, its mint breathing, with rings of light
    /// drifting out from it.
    fn drawing(&self, art: &[&str], columns: usize) -> Vec<Line> {
        let (wide, high) = (art[0].len(), art.len());
        let left = (columns - wide) / 2;
        let time = self.since.elapsed().as_secs_f32();
        let drop = (1.0 + (time / 1.1).sin().round()) as usize;
        // In eighths, so that the mint is not redrawn at every turn.
        let glow = ((0.16 + 0.16 * (time / 0.65).sin()) * 8.0).round() / 8.0;
        let shown = (time * 60.0) as usize;
        let pixel = |x: usize, y: usize| {
            let y = y.checked_sub(drop).filter(|y| *y < shown)?;
            let (ink, glows) = ink(*art.get(y)?.as_bytes().get(x)?)?;
            Some(self.paint(if glows { mix(ink, WHITE, glow) } else { ink }))
        };
        let (across, down) = (columns as f32 / 2.0, high as f32 / 4.0);
        let mut rows = Vec::new();
        for row in 0..high / 2 + 1 {
            let mut line = Line::new();
            let mut blank = 0;
            for column in 0..columns {
                let x = column.checked_sub(left).filter(|x| *x < wide);
                let halves = x.map(|x| (pixel(x, 2 * row), pixel(x, 2 * row + 1)));
                let cell = match halves {
                    Some((Some(up), Some(down))) => {
                        Some(Span::styled("▀", Style::new().fg(up).bg(down)))
                    }
                    Some((Some(up), None)) => Some(Span::styled("▀", Style::new().fg(up))),
                    Some((None, Some(down))) => Some(Span::styled("▄", Style::new().fg(down))),
                    // The rings come out from behind the robot.
                    None if (column + row) % 2 == 0 && column + 1 != left => {
                        self.ring(column as f32 - across, row as f32 - down, time)
                    }
                    _ => None,
                };
                match cell {
                    Some(cell) => {
                        line.push(span(" ".repeat(blank)));
                        line.push(cell);
                        blank = 0;
                    }
                    None => blank += 1,
                }
            }
            rows.push(line);
        }
        rows
    }

    /// A dot of one of the rings of light that drift out from the robot,
    /// if one passes this far `across` and `down` from its middle at this
    /// `time`: fainter the further out it is.
    fn ring(&self, across: f32, down: f32, time: f32) -> Option<Span<'static>> {
        const REACH: f32 = 24.0;
        // A cell is about twice as high as it is wide.
        let distance = (across / 2.1).hypot(down);
        (0..3).find_map(|ring| {
            let out = ((time / 6.0 + ring as f32 / 3.0) % 1.0) * REACH;
            let faded = mix(MINT, DARK, 0.3 + 0.68 * out / REACH);
            (out > 4.0 && (distance - out).abs() < 0.32)
                .then(|| Span::styled("·", Style::new().fg(self.paint(faded))))
        })
    }

    /// The places on a line, the one the cursor is on lit, and the rest
    /// dimmed while a step is under way; this machine too where no model
    /// runs on it.
    fn selector(&self, step: &Step) -> Line {
        let picking = matches!(step, Step::Pick);
        let places = [
            (Place::Machine, "This machine"),
            (Place::Cloud, "Cloud"),
            (Place::Server, "Your server"),
        ];
        let mut line = Line::new();
        for (place, title) in places {
            if !line.is_empty() {
                line.push(span("  "));
            }
            let title = format!("  {title}  ");
            let unsupported = place == Place::Machine && !self.supported();
            line.push(if place == self.place {
                let lit = Style::new().fg(Color::Black).bg(self.paint(MINT));
                Span::styled(title, lit.bold())
            } else if unsupported || !picking {
                span(title).dark_gray()
            } else {
                span(title)
            });
        }
        line
    }

    /// Five lines on the place the cursor is on, each in the middle of
    /// `columns`: two of what it is, a gap, the one line of what it
    /// requires, which the `step` under way takes over, and a line under
    /// it for what was wrong with the last thing typed, what was last
    /// `said`, or a word on the step. With the hosts dropped down, their
    /// list lies over the last three. Also where the cursor is in the
    /// lines, if something is being typed.
    fn details(
        &self,
        step: &Step,
        said: Option<&Line>,
        columns: usize,
    ) -> (Vec<Line>, Option<(usize, usize)>) {
        // How wide the prose runs, and what is typed, which starts at
        // the same column whatever its length.
        const PROSE: usize = 58;
        const TYPED: usize = 40;
        let middle = |line: Line| centered(line, columns);
        let under = |refused: Option<&str>, hint: Option<String>| match (refused, said, hint) {
            (Some(refused), ..) => middle(vec![span(refused.to_string()).yellow()]),
            (None, Some(said), _) => middle(said.clone()),
            (None, None, Some(hint)) => middle(vec![span(hint).dark_gray()]),
            (None, None, None) => Line::new(),
        };
        let prose = self.prose();
        let mut lines: Vec<Line> = screen::wrap(&prose, PROSE.min(columns).max(1))
            .into_iter()
            .take(2)
            .map(|line| middle(vec![span(line.to_string())]))
            .collect();
        lines.resize(3, Line::new());
        let offer = self.offer();
        let mint = self.paint(MINT);
        let mut cursor = None;
        match step {
            Step::Pick if self.place == Place::Cloud => {
                lines.truncate(2);
                lines.extend(self.host_field(columns, said));
            }
            Step::Pick => lines.extend([middle(self.requires()), under(None, None)]),
            Step::Browser { since, url, opened } => {
                let waiting = vec![
                    span(format!("{} ", spinner(*since))).fg(mint),
                    span(format!(
                        "Waiting for you to sign in to {} in your browser.",
                        offer.name
                    )),
                ];
                let go = if *opened {
                    "If the browser did not open, go to"
                } else {
                    "Open your browser at"
                };
                lines.extend([middle(waiting), under(None, Some(format!("{go} {url}")))]);
            }
            Step::Key {
                hint,
                typed,
                refused,
            } => {
                let label = match offer.provider {
                    Kind::Endpoint => "API key ".to_string(),
                    _ => format!("{} API key ", offer.name),
                };
                let room = TYPED - 16;
                let asked = label.chars().count() + 2;
                let left = columns.saturating_sub(asked + room) / 2;
                let dots = (*typed).min(room);
                let field = vec![
                    span(" ".repeat(left)),
                    span(label),
                    span("› ").fg(mint),
                    span("•".repeat(dots)),
                ];
                cursor = Some((lines.len(), left + asked + dots));
                lines.extend([field, under(*refused, Some(hint.clone()))]);
            }
            Step::Address { text, refused } => {
                let left = columns.saturating_sub(TYPED) / 2;
                let text = tail(text, TYPED - 11);
                let field = vec![
                    span(" ".repeat(left)),
                    span("Address "),
                    span("› ").fg(mint),
                    span(text.clone()),
                ];
                cursor = Some((lines.len(), left + 10 + text.chars().count()));
                lines.extend([field, under(*refused, None)]);
            }
        }
        (lines, cursor)
    }

    /// The gap, what the cloud requires and the line under it, in the
    /// middle of `columns`: the requirement ends in the host as a field
    /// that drops down, and with the hosts dropped down their list lies
    /// over the field, the one the cursor is on lit. What was last `said`
    /// is under the field otherwise.
    fn host_field(&self, columns: usize, said: Option<&Line>) -> [Line; 3] {
        // The field is as wide as the longest name of a host, so that it
        // stays where it is whichever is picked.
        let longest = self.hosts.iter().map(|host| host.name.chars().count());
        let wide = longest.max().unwrap_or(0) + 1;
        let (field, lit) = (self.paint(FIELD), self.paint(LIT));
        let mint = self.paint(MINT);
        let padded = |name: &str| format!("{name:<wide$}");
        let before = self.requires();
        let across = screen::width(&before) + 1 + wide + 3;
        let left = columns.saturating_sub(across) / 2;
        let Some(at) = self.dropped else {
            let mut line = vec![span(" ".repeat(left))];
            line.extend(before);
            line.extend([
                span(format!("  {}", padded(self.offer().name))).bg(field),
                span("▾ ").fg(mint).bg(field),
            ]);
            let under = said.map_or(Line::new(), |said| centered(said.clone(), columns));
            return [Line::new(), line, under];
        };
        // The list starts a row above the field, so that the second host
        // is level with it.
        let mut rows = self.hosts.iter().enumerate().map(|(i, host)| {
            let (mark, back) = if i == at {
                (" ❯ ", lit)
            } else {
                ("   ", field)
            };
            let name = span(padded(host.name)).bg(back);
            let name = if i == at { name.bold() } else { name };
            let mut row = if i == 1 {
                let mut row = vec![span(" ".repeat(left))];
                row.extend(before.clone());
                row
            } else {
                vec![span(" ".repeat(left + screen::width(&before)))]
            };
            row.extend([span(mark).fg(mint).bg(back), name]);
            row
        });
        [(); 3].map(|()| rows.next().unwrap_or_default())
    }

    /// What the place the cursor is on is, in a sentence or two.
    fn prose(&self) -> String {
        let offer = self.offer();
        let model = offer.model.title();
        match (self.place, &offer.standing) {
            (_, Standing::Unsupported(why)) => format!("{}.", sentence(why)),
            (Place::Machine, _) => format!(
                "Use the {model} model running locally on this machine, for private and \
                 offline coding."
            ),
            (Place::Cloud, _) => format!(
                "Use the {model} model hosted by a cloud provider. There is nothing to \
                 download."
            ),
            (Place::Server, _) => "Use a model on your own server, such as vLLM or llama.cpp. \
                                   It must serve an OpenAI-compatible chat completions API."
                .to_string(),
        }
    }

    /// What the place the cursor is on requires before a model runs
    /// there, or that it is ready, on a line; for the cloud, a line that
    /// the name of the host ends.
    fn requires(&self) -> Line {
        let offer = self.offer();
        let mint = self.paint(MINT);
        let wanted = |text: String| vec![span("○ ").dark_gray(), span(text)];
        let ready = |text: &str| vec![span("● ").fg(mint), span(text.to_string())];
        match (self.place, &offer.standing) {
            (_, Standing::Unsupported(_)) => {
                wanted("Local model not supported on this machine.".to_string())
            }
            (Place::Machine, Standing::Weights(Fetched::Missing(bytes))) => {
                wanted(format!("Requires {} download.", sized(*bytes)))
            }
            (Place::Machine, Standing::Weights(Fetched::Partial)) => {
                wanted("Requires the rest of its download.".to_string())
            }
            (Place::Machine, Standing::Weights(Fetched::Downloading { done, total, left })) => {
                const BAR: usize = 24;
                let total = (*total).max(1);
                let done = (*done).min(total);
                let filled = (done as u128 * BAR as u128 / total as u128) as usize;
                let left = left.map_or(String::new(), |seconds| {
                    format!(" · {} left", view::time_left(seconds))
                });
                vec![
                    span("━".repeat(filled)).fg(mint),
                    span("━".repeat(BAR - filled)).dark_gray(),
                    span(format!("  {}%{left}", done * 100 / total)).dark_gray(),
                ]
            }
            (Place::Machine, Standing::Weights(Fetched::Failed(why))) => {
                vec![span(format!("○ The download failed: {why}")).yellow()]
            }
            (Place::Machine, _) => ready("Downloaded and ready to run."),
            (Place::Cloud, Standing::Wanted) => wanted("Requires an account with".to_string()),
            (Place::Cloud, _) => ready("Ready with your key to"),
            (Place::Server, Standing::Wanted) => {
                wanted("Requires its address, such as http://localhost:8080.".to_string())
            }
            (Place::Server, _) => ready("Ready at the address you gave."),
        }
    }

    /// The keys there are, for the `step` under way, closer together
    /// where `columns` are too few: enter says what it does at the place
    /// the cursor is on.
    fn keys(&self, step: &Step, columns: usize) -> Line {
        let mut keys = Vec::new();
        match step {
            Step::Browser { .. } => keys.push(("esc", "back")),
            Step::Key { .. } | Step::Address { .. } => {
                keys.extend([("enter", "connect"), ("esc", "back")]);
            }
            Step::Pick if self.dropped.is_some() => {
                keys.extend([("↑↓", "choose"), ("enter", "select"), ("esc", "close")]);
            }
            Step::Pick => {
                keys.push(("←→", "move"));
                if self.place == Place::Cloud {
                    keys.push(("↓", "providers"));
                }
                let offer = self.offer();
                match (&offer.standing, offer.provider) {
                    (Standing::Unsupported(_), _) => {}
                    (Standing::Weights(Fetched::Downloading { .. }), _) => {}
                    (Standing::Weights(Fetched::Here) | Standing::Ready, _) => {
                        keys.push(("enter", "start"));
                    }
                    (Standing::Weights(Fetched::Missing(_)), _) => {
                        keys.push(("enter", "download and start"));
                    }
                    (Standing::Weights(_), _) => keys.push(("enter", "resume and start")),
                    (Standing::Wanted, Kind::OpenRouter) => keys.push(("enter", "sign in")),
                    (Standing::Wanted, Kind::Endpoint) => keys.push(("enter", "connect")),
                    (Standing::Wanted, _) => keys.push(("enter", "paste key")),
                }
                keys.push(("esc", "later"));
            }
        }
        let spaced = |gap: &str| {
            let mut line = Line::new();
            for (i, (key, what)) in keys.iter().enumerate() {
                let gap = if i > 0 { gap } else { "" };
                line.push(span(format!("{gap}{key} ")));
                line.push(span(*what).dark_gray());
            }
            line
        };
        let line = spaced("    ");
        if screen::width(&line) > columns {
            spaced("  ")
        } else {
            line
        }
    }

    /// The provider offered at the place the cursor is on.
    fn offer(&self) -> &Offer {
        match self.place {
            Place::Machine => &self.machine,
            Place::Cloud => self.hosts.get(self.host).unwrap_or(&self.server),
            Place::Server => &self.server,
        }
    }

    /// Whether a model runs on this machine.
    fn supported(&self) -> bool {
        !matches!(self.machine.standing, Standing::Unsupported(_))
    }

    /// The colour the terminal has for `ink`: itself, or the nearest of
    /// its 256.
    fn paint(&self, ink: Rgb) -> Color {
        if self.truecolor {
            Color::Rgb(ink.0, ink.1, ink.2)
        } else {
            Color::Indexed(indexed(ink))
        }
    }
}

/// Whether the terminal says it takes colours of 24 bits.
fn truecolor() -> bool {
    env::var("COLORTERM").is_ok_and(|colors| colors == "truecolor" || colors == "24bit")
}

/// As much of the end of `text` as there is `room` for, led by an
/// ellipsis if that is not all of it.
fn tail(text: &str, room: usize) -> String {
    let length = text.chars().count();
    if length <= room {
        return text.to_string();
    }
    let kept = text.chars().skip(length - room.saturating_sub(1));
    std::iter::once('…').chain(kept).collect()
}

/// `bytes` to download as a sentence has them: in whole gigabytes, after
/// the article they take.
fn sized(bytes: u64) -> String {
    let gigabytes = ((bytes as f64 / 1e9).round() as u64).max(1);
    let article = match gigabytes {
        8 | 11 | 18 | 80..=89 => "an",
        _ => "a",
    };
    format!("{article} {gigabytes} GB")
}

/// `text` as a sentence starts: with a capital.
fn sentence(text: &str) -> String {
    let mut letters = text.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => String::new(),
    }
}

/// `line`, cut to `columns`, in the middle of them.
fn centered(line: Line, columns: usize) -> Line {
    let line = screen::truncate(&line, columns);
    let mut centered = vec![span(" ".repeat((columns - screen::width(&line)) / 2))];
    centered.extend(line);
    centered
}

/// The frame of the spinner for something under way `since`.
fn spinner(since: Instant) -> &'static str {
    const SPINNER: [&str; 4] = ["◐", "◓", "◑", "◒"];
    SPINNER[(since.elapsed().as_millis() / 150) as usize % SPINNER.len()]
}

/// A colour: red, green and blue.
type Rgb = (u8, u8, u8);

/// The robot's inks, the white its mint breathes towards, the dark the
/// rings of light fade to, and what is behind the field of the host and
/// behind the host the cursor is on in the list.
const CREAM: Rgb = (245, 241, 228);
const SLATE: Rgb = (36, 40, 49);
const MINT: Rgb = (62, 232, 181);
const WHITE: Rgb = (255, 255, 255);
const DARK: Rgb = (10, 11, 14);
const FIELD: Rgb = (27, 30, 37);
const LIT: Rgb = (42, 47, 57);

/// The ink a character of the robot's drawing stands for, and whether it
/// breathes, as the mint does; nothing for a pixel left clear.
fn ink(character: u8) -> Option<(Rgb, bool)> {
    match character {
        b'#' => Some((CREAM, false)),
        b'+' => Some((mix(CREAM, SLATE, 1.0 / 3.0), false)),
        b'=' => Some((mix(CREAM, SLATE, 2.0 / 3.0), false)),
        b'.' => Some((SLATE, false)),
        b'o' => Some((MINT, true)),
        b'c' => Some((mix(MINT, SLATE, 0.5), true)),
        b'e' => Some((mix(MINT, CREAM, 0.5), true)),
        _ => None,
    }
}

/// The colour `share` of the way from `from` to `to`.
fn mix(from: Rgb, to: Rgb, share: f32) -> Rgb {
    let channel = |from: u8, to: u8| {
        (from as f32 + (to as f32 - from as f32) * share.clamp(0.0, 1.0)).round() as u8
    };
    (
        channel(from.0, to.0),
        channel(from.1, to.1),
        channel(from.2, to.2),
    )
}

/// The nearest to `ink` of the 256 colours a terminal has: one of its
/// cube of six levels to a channel, or one of its greys.
fn indexed(ink: Rgb) -> u8 {
    const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let level = |value: u8| {
        let far = |&i: &usize| (LEVELS[i] as i32 - value as i32).abs();
        (0..LEVELS.len()).min_by_key(far).unwrap_or(0)
    };
    let far = |other: Rgb| {
        let channel = |a: u8, b: u8| (a as i32 - b as i32).pow(2);
        channel(ink.0, other.0) + channel(ink.1, other.1) + channel(ink.2, other.2)
    };
    let (red, green, blue) = (level(ink.0), level(ink.1), level(ink.2));
    let cube = (LEVELS[red], LEVELS[green], LEVELS[blue]);
    let mean = (ink.0 as u32 + ink.1 as u32 + ink.2 as u32) / 3;
    let step = (mean.saturating_sub(8) / 10).min(23) as u8;
    let grey = 8 + 10 * step;
    if far((grey, grey, grey)) < far(cube) {
        232 + step
    } else {
        (16 + 36 * red + 6 * green + blue) as u8
    }
}

/// The robot, sitting, as rows of pixels: `.github/assets/hero.png`
/// averaged down by area to 28 by 30, each pixel the nearest of the inks
/// [`ink`] has a character for. Two rows of it make a row of cells.
const BODY: [&str; 30] = [
    "           .====.           ",
    "        .=+######+=.        ",
    "       .+##########+.       ",
    "      .####++++++####.      ",
    "     .+#+=........=+#+.     ",
    "     =#+............+#=     ",
    "    .+#..............#+.    ",
    "   =+++..............+++=   ",
    "  .c#+=..ccc....ccc..=+#c.  ",
    "  co#+=.coooc..coooc.=+#oc  ",
    "  co#+=.o..co..oc..o.=+#oc  ",
    "   =#+=..............=+#=   ",
    "   =+++..............+++=   ",
    "    .+#+............+#+.    ",
    "     .+##++++++++++##+.     ",
    "       .============.       ",
    "        ..#=....=#=.        ",
    "       ..=########=..       ",
    "       ++=##+cc+##=++       ",
    "      =##=##=oo=##=##=      ",
    ". .   =##=##+oo=##=##=   . .",
    ". ..+++=#.+######+.#=+++.. .",
    "...=###== =######= ==###=...",
    "  .++===...+####+...===++.  ",
    "   .=##++#+.====.+#++##=    ",
    "   =####+=#+....+#=+####=   ",
    "   =######====.===######=   ",
    "   .+#####+=###==+#####+.   ",
    "    .+####=.###=.=####=.    ",
    "       .==..===...==.       ",
];

/// The robot again at 24 by 26, for a screen of 24 rows.
const SMALL: [&str; 26] = [
    "         .====.         ",
    "       =+######+=       ",
    "      =##########=      ",
    "     =##+======+##=     ",
    "    .#+..........+#.    ",
    "    =#............#=    ",
    "   #=+............++#   ",
    "  c++=.coo....ooc.=++c  ",
    "  o++=.occo..occo.=++o  ",
    "  c++=.c..c..c..c.=++c  ",
    "  .#++............++#.  ",
    "   ==#=..........=#==   ",
    "    .+#++++++++++#+.    ",
    "      .==========.      ",
    "       .++====++.       ",
    "      =.###++###.=      ",
    "     .#++#+oo+#++#.     ",
    " ..  =##+#+oo+#+##=  .. ",
    ". .=+=++=##++##=++=+=. .",
    "...###== ###### ==###...",
    "  =+=+===.+##+.=====+=  ",
    "   =##++#+....+#++##=   ",
    "   +####=+=..=+=####+   ",
    "   +#####.##=+.#####+   ",
    "   .+####.###=.####+    ",
    "     .===.====.===.     ",
];

/// The robot's head alone, 22 by 16, for a screen too low for the rest.
const HEAD: [&str; 16] = [
    "        .===..        ",
    "      =+######+=      ",
    "    .+##########+.    ",
    "   .+###++++++###+.   ",
    "   =#+=........=##=   ",
    "  .#+............##.  ",
    " .=#=............=#=. ",
    ".#=#..............#=#.",
    "c+=+..coc....coc..+=+c",
    "o+=+.cococ..ooooc.+=+o",
    "o+=+.cc..c..c..cc.+=+o",
    "c#=+..............#=+c",
    " +=#=............=#=+ ",
    "  .##=..........=##.  ",
    "   =+############+=   ",
    "     ..=.........     ",
];

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn offer(provider: Kind, standing: Standing) -> Offer {
        Offer {
            provider,
            name: "",
            model: Model::InklingMini,
            standing,
        }
    }

    fn welcome(machine: Standing) -> Welcome {
        Welcome::new(
            offer(Kind::Local, machine),
            vec![
                offer(Kind::OpenRouter, Standing::Wanted),
                offer(Kind::Vercel, Standing::Wanted),
            ],
            offer(Kind::Endpoint, Standing::Wanted),
        )
    }

    #[test]
    fn does_not_start_on_a_machine_without_the_memory_for_the_model() {
        let mut welcome = welcome(Standing::Unsupported("16 GiB".to_string()));
        assert_eq!(
            welcome.entered(),
            Entered::Start(Kind::OpenRouter, Model::InklingMini)
        );
        welcome.turn(false);
        assert_eq!(welcome.entered(), Entered::Nothing);
    }

    #[test]
    fn picks_a_host_of_the_cloud_from_the_list_dropped_down() {
        let mut welcome = welcome(Standing::Weights(Fetched::Here));
        // Only the cloud has a list to drop down.
        welcome.step(true);
        assert_eq!(
            welcome.entered(),
            Entered::Start(Kind::Local, Model::InklingMini)
        );
        welcome.turn(true);
        welcome.step(true);
        welcome.step(true);
        // The places stay where they are with the list down, and enter
        // picks from it before it starts anything.
        welcome.turn(true);
        assert_eq!(welcome.entered(), Entered::Nothing);
        assert_eq!(
            welcome.entered(),
            Entered::Start(Kind::Vercel, Model::InklingMini)
        );
        // The list comes round at its end, and esc leaves the host as it
        // was.
        welcome.step(true);
        welcome.step(true);
        assert_eq!(welcome.entered(), Entered::Nothing);
        assert_eq!(
            welcome.entered(),
            Entered::Start(Kind::OpenRouter, Model::InklingMini)
        );
        welcome.step(true);
        welcome.step(true);
        assert!(welcome.close());
        assert!(!welcome.close());
        assert_eq!(
            welcome.entered(),
            Entered::Start(Kind::OpenRouter, Model::InklingMini)
        );
    }

    #[test]
    fn downloads_weights_that_are_not_here_before_it_starts_on_them() {
        let mut welcome = welcome(Standing::Weights(Fetched::Missing(1)));
        assert_eq!(welcome.entered(), Entered::Download(Model::InklingMini));
        welcome.set_weights(Fetched::Downloading {
            done: 0,
            total: 1,
            left: None,
        });
        assert_eq!(welcome.entered(), Entered::Nothing);
        welcome.set_weights(Fetched::Failed("no network".to_string()));
        assert_eq!(welcome.entered(), Entered::Download(Model::InklingMini));
        welcome.set_weights(Fetched::Here);
        assert_eq!(
            welcome.entered(),
            Entered::Start(Kind::Local, Model::InklingMini)
        );
    }

    #[test]
    fn fills_a_screen_of_any_size_and_keeps_the_cursor_on_it() {
        let mut welcome = welcome(Standing::Weights(Fetched::Missing(18_000_000_000)));
        // Long enough ago that the robot is all there, and hovering.
        welcome.since = Instant::now() - Duration::from_secs(3);
        let address = "http://a-long-name-of-a-server.example.com:8080/v1";
        let steps = [
            Step::Pick,
            Step::Key {
                hint: "Paste a key".to_string(),
                typed: 64,
                refused: None,
            },
            Step::Address {
                text: address,
                refused: Some("That was not an address"),
            },
        ];
        for (columns, height) in [(120, 40), (76, 24), (60, 18), (30, 9), (3, 2)] {
            for step in &steps {
                // On the cloud, with its hosts down and with them up.
                welcome.turn(true);
                welcome.step(height % 2 == 0);
                let (rows, cursor) = welcome.rows(columns, height, step, None);
                assert!(rows.iter().all(|row| screen::width(row) <= columns));
                assert!(rows.len() >= height);
                assert_eq!(cursor.is_some(), !matches!(step, Step::Pick));
                if let Some((row, column)) = cursor {
                    assert!(row < rows.len());
                    assert!(column <= columns.max(40));
                }
            }
        }
    }

    #[test]
    fn draws_the_robot_only_where_there_is_room_for_it() {
        let mut welcome = welcome(Standing::Weights(Fetched::Here));
        welcome.since = Instant::now() - Duration::from_secs(3);
        let drawn = |columns, height| {
            let (rows, _) = welcome.rows(columns, height, &Step::Pick, None);
            let blocks = |row: &Line| row.iter().any(|span| span.content.contains('▀'));
            rows.iter().filter(|row| blocks(row)).count()
        };
        assert!(drawn(76, 30) > drawn(76, 24));
        assert!(drawn(76, 24) > drawn(76, 18));
        assert!(drawn(76, 18) > 0);
        assert_eq!(drawn(76, 12), 0);
    }
}
