//! Answers an app's requests about one project, until it hangs up.

use std::{
    error::Error,
    io::{self, BufRead, Write},
    path::PathBuf,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use crate::{
    bridge::{Message, Request, maps::Maps},
    project::{self, Source},
    work::{Event, Kept, Kind, Work},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// How often the map is read again while a command runs that may be
/// changing files.
const LOOK: Duration = Duration::from_secs(2);

/// What there is to act on.
enum Input {
    Asked(Request),
    /// What the agent of a work did, and which work's: one that is over
    /// may still have something to say.
    Did(usize, Event),
    /// A copy is ready for a work, or could not be made: for the work with
    /// this number.
    Ready(usize, std::result::Result<Work, String>),
    HungUp,
}

/// What a work that is to come is at.
enum Next {
    None,
    /// Its copy is being made, and what to ask once it is, if that has been
    /// said.
    Making(Option<String>),
    /// Its copy is ready, and nothing was asked yet.
    Made(Work),
}

/// Reads requests from standard input and answers on standard output.
/// Works are kept in `works`.
pub fn serve(works: PathBuf) -> Result<()> {
    let (inputs, input) = mpsc::channel();
    thread::spawn({
        let inputs = inputs.clone();
        move || {
            for line in io::stdin().lock().lines().map_while(|line| line.ok()) {
                match serde_json::from_str(&line) {
                    Ok(request) => drop(inputs.send(Input::Asked(request))),
                    Err(e) => send(&Message::Failed {
                        to: "request",
                        reason: e.to_string(),
                    }),
                }
            }
            let _ = inputs.send(Input::HungUp);
        }
    });
    let mut bridge = Bridge {
        works,
        inputs,
        maps: Maps::new(send),
        source: None,
        work: None,
        next: Next::None,
        count: 0,
        doing: None,
        looked: Instant::now(),
    };
    for input in input {
        match input {
            Input::Asked(request) => {
                let to = request.name();
                if let Err(e) = bridge.answer(request) {
                    send(&Message::Failed {
                        to,
                        reason: e.to_string(),
                    });
                }
            }
            Input::Did(work, event) if work == bridge.count && bridge.work.is_some() => {
                bridge.follow(&event);
            }
            Input::Did(..) => {}
            Input::Ready(work, made) if work == bridge.count => {
                if let Err(e) = bridge.ready(made) {
                    send(&Message::Failed {
                        to: "ask",
                        reason: e.to_string(),
                    });
                }
            }
            Input::Ready(_, Ok(work)) => work.remove()?,
            Input::Ready(..) => {}
            // The agent ends as the work is dropped, which stays on disk.
            Input::HungUp => break,
        }
    }
    if let Next::Made(work) = bridge.next {
        work.remove()?;
    }
    Ok(())
}

struct Bridge {
    works: PathBuf,
    inputs: mpsc::Sender<Input>,
    maps: Maps,
    /// The project, once one is open.
    source: Option<Source>,
    work: Option<Work>,
    next: Next,
    /// How many works there have been, which tells one from the next.
    count: usize,
    /// What the agent is doing.
    doing: Option<Kind>,
    /// When the map was last asked for while a command ran.
    looked: Instant,
}

impl Bridge {
    fn answer(&mut self, request: Request) -> Result<()> {
        match request {
            Request::Open { dir, since } => {
                let mut source = Source {
                    dir: dir.into(),
                    since: since.unwrap_or_else(|| "HEAD".to_string()),
                    ledger: None,
                };
                source.dir = source.root()?;
                self.forget();
                self.work = Work::unfinished(&source.dir, &self.works);
                self.source = Some(source);
                if let Some(work) = &self.work {
                    send(&Message::Work {
                        asked: work.asked().last().map_or("", String::as_str),
                    });
                }
                self.look(true);
            }
            Request::Reload => self.look(true),
            Request::Code { path } => {
                let source = self.shown().ok_or("no project is open")?;
                send(&Message::Code(&project::code(&source, &path)?));
            }
            Request::Prepare => self.prepare()?,
            Request::Ask { text, about } => self.ask(match about {
                Some(about) => format!("About `{about}`: {text}"),
                None => text,
            })?,
            Request::Stop => match &mut self.next {
                // Nothing was done yet.
                Next::Making(asked @ Some(_)) => {
                    *asked = None;
                    send(&Message::Closed { kept: None });
                }
                _ => self.at_work()?.stop()?,
            },
            Request::Keep => match self.at_work()?.keep()? {
                Kept::Files(files) => self.close(Some(files))?,
                Kept::Refused(files) => send(&Message::Refused { files: &files }),
            },
            Request::Discard => self.close(None)?,
        }
        Ok(())
    }

    fn ask(&mut self, text: String) -> Result<()> {
        send(&Message::Work { asked: &text });
        if self.work.is_some() {
            return self.say(&text);
        }
        match std::mem::replace(&mut self.next, Next::None) {
            Next::Made(work) if work.is_current() => {
                self.work = Some(work);
                self.say(&text)
            }
            // The project was changed while the user wrote.
            Next::Made(work) => {
                work.remove()?;
                self.make(Some(text))
            }
            Next::Making(_) => {
                self.next = Next::Making(Some(text));
                Ok(())
            }
            Next::None => self.make(Some(text)),
        }
    }

    fn say(&mut self, text: &str) -> Result<()> {
        let (inputs, count) = (self.inputs.clone(), self.count);
        self.at_work()?.say(text, move |event| {
            let _ = inputs.send(Input::Did(count, event));
        })
    }

    /// Makes a copy ready, unless there is one.
    fn prepare(&mut self) -> Result<()> {
        if self.work.is_some() || !matches!(self.next, Next::None) {
            return Ok(());
        }
        self.make(None)
    }

    /// Starts making a copy, on another thread, for a work that is `asked`
    /// for already or soon will be.
    fn make(&mut self, asked: Option<String>) -> Result<()> {
        let source = self.source.as_ref().ok_or("no project is open")?;
        self.count += 1;
        self.next = Next::Making(asked);
        let (project, works) = (source.dir.clone(), self.works.clone());
        let (inputs, count) = (self.inputs.clone(), self.count);
        thread::spawn(move || {
            let made = Work::new(&project, &works).map_err(|e| e.to_string());
            let _ = inputs.send(Input::Ready(count, made));
        });
        Ok(())
    }

    /// Goes on with the work whose copy was `made`.
    fn ready(&mut self, made: std::result::Result<Work, String>) -> Result<()> {
        let Next::Making(asked) = std::mem::replace(&mut self.next, Next::None) else {
            return Ok(());
        };
        match (made, asked) {
            (Ok(work), Some(text)) => {
                self.work = Some(work);
                self.say(&text)
            }
            (Ok(work), None) => {
                self.next = Next::Made(work);
                Ok(())
            }
            (Err(e), Some(_)) => Err(e.into()),
            // It is tried again, and then told, once something is asked.
            (Err(_), None) => Ok(()),
        }
    }

    /// Lets go of what was under way for the project that was open.
    fn forget(&mut self) {
        self.count += 1;
        self.work = None;
        self.doing = None;
        if let Next::Made(work) = std::mem::replace(&mut self.next, Next::None) {
            let _ = work.remove();
        }
    }

    /// Passes on what the agent did, and has the map read again if that may
    /// have changed a file.
    fn follow(&mut self, event: &Event) {
        send(&Message::Agent { event });
        let changes = matches!(self.doing, Some(Kind::Run | Kind::Write | Kind::Other));
        match event {
            Event::Doing { kind, .. } => {
                // The step before it is done.
                if changes {
                    self.look(false);
                }
                self.doing = Some(*kind);
                self.looked = Instant::now();
            }
            Event::Printing { .. } if changes && self.looked.elapsed() > LOOK => {
                self.looked = Instant::now();
                self.look(false);
            }
            Event::Did if changes => {
                self.doing = None;
                self.look(false);
            }
            Event::Over { .. } | Event::Failed { .. } => {
                self.doing = None;
                self.look(false);
            }
            _ => {}
        }
    }

    /// Does away with the work, and shows the project again.
    fn close(&mut self, kept: Option<usize>) -> Result<()> {
        let work = self.work.take().ok_or("nothing is under way")?;
        self.doing = None;
        send(&Message::Closed { kept });
        self.look(false);
        work.remove()
    }

    fn at_work(&mut self) -> Result<&mut Work> {
        self.work
            .as_mut()
            .ok_or_else(|| "nothing is under way".into())
    }

    /// Asks for the map of what is shown.
    fn look(&self, afresh: bool) {
        if let Some(source) = self.shown() {
            self.maps.ask(source, afresh);
        }
    }

    /// The project, or its copy if there is work.
    fn shown(&self) -> Option<Source> {
        let Some(work) = &self.work else {
            return self.source.clone();
        };
        let (ledger, since) = work.before();
        Some(Source {
            dir: work.dir(),
            since: since.to_string(),
            ledger: Some(ledger),
        })
    }
}

impl Request {
    /// What the request is called in the messages.
    fn name(&self) -> &'static str {
        match self {
            Request::Open { .. } => "open",
            Request::Reload => "reload",
            Request::Code { .. } => "code",
            Request::Prepare => "prepare",
            Request::Ask { .. } => "ask",
            Request::Stop => "stop",
            Request::Keep => "keep",
            Request::Discard => "discard",
        }
    }
}

fn send(message: &Message) {
    if let Ok(line) = message.line() {
        let _ = writeln!(io::stdout().lock(), "{line}");
    }
}
