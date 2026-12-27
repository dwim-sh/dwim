//! Answers an app's requests about one project, until it hangs up.

use std::{
    collections::BTreeMap,
    error::Error,
    io::{self, BufRead, Write},
    path::PathBuf,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use crate::{
    bridge::{Message, Request, maps::Maps},
    folder::Folder,
    project::{self, Source},
    work::{self, Event, Kept, Kind, Work, steps::Steps},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// How often the map is read again while a command runs that may be
/// changing files.
const LOOK: Duration = Duration::from_secs(2);

/// What there is to act on.
enum Input {
    Asked(Request),
    /// What the agent of the work with this id did: one that is over may
    /// still have something to say.
    Did(String, Event),
    /// The copy for the work with this id is ready, or could not be made.
    Ready(String, std::result::Result<Work, String>),
    HungUp,
}

/// A work, and what is known of it while it is open.
struct Job {
    state: State,
    /// What the agent is doing.
    doing: Option<Kind>,
    /// When what changed was last looked at while a command ran.
    looked: Instant,
    /// What the agent says, since the last step it took.
    said: String,
    /// Whether what it did last was to say something.
    saying: bool,
    /// What it did since something was asked.
    steps: Steps,
}

enum State {
    /// Its copy is being made, and what to ask once it is, if that has been
    /// said.
    Making(Option<String>),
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
                        work: None,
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
        jobs: BTreeMap::new(),
        spare: None,
        shown: None,
    };
    for input in input {
        match input {
            Input::Asked(request) => {
                let (to, work) = request.name();
                if let Err(e) = bridge.answer(request) {
                    send(&Message::Failed {
                        to,
                        work: work.as_deref(),
                        reason: e.to_string(),
                    });
                }
            }
            Input::Did(id, event) => bridge.follow(&id, &event),
            Input::Ready(id, made) => {
                if let Err(e) = bridge.ready(&id, made) {
                    bridge.jobs.remove(&id);
                    send(&Message::Failed {
                        to: "copy",
                        work: Some(&id),
                        reason: e.to_string(),
                    });
                    bridge.leave(&id);
                }
            }
            Input::HungUp => break,
        }
    }
    bridge.forget();
    Ok(())
}

struct Bridge {
    works: PathBuf,
    inputs: mpsc::Sender<Input>,
    maps: Maps,
    /// The project, once one is open.
    source: Option<Source>,
    /// The works in it, by their ids, which sort by their age.
    jobs: BTreeMap<String, Job>,
    /// The work whose copy is ready, or soon is, for what is asked next.
    spare: Option<String>,
    /// The work that is shown, or none for the project itself.
    shown: Option<String>,
}

impl Bridge {
    fn answer(&mut self, request: Request) -> Result<()> {
        match request {
            Request::Open { dir, since } => self.open(dir, since)?,
            Request::Show { work } => {
                self.shown = work.filter(|id| self.jobs.contains_key(id));
                self.look(false);
            }
            Request::Reload => self.look(true),
            Request::Code { path } => {
                let source = self.source_of(self.shown.as_deref());
                let source = source.ok_or("no project is open")?;
                send(&Message::Code(&project::code(&source, &path)?));
            }
            Request::Prepare => {
                if self.spare.is_none() {
                    self.spare = Some(self.make()?);
                }
            }
            Request::Ask { work, text, about } => {
                let text = about.map_or(text.clone(), |place| work::about(&place, &text));
                match work {
                    Some(id) => self.say(&id, &text)?,
                    None => self.begin(text)?,
                }
            }
            Request::Rename { work, name } => self.work(&work)?.rename(&name)?,
            Request::Stop { work } => {
                if let Some(State::Making(_)) = self.jobs.get(&work).map(|job| &job.state) {
                    // Nothing was done yet. Its copy is deleted once made.
                    self.jobs.remove(&work);
                    send(&Message::Closed {
                        work: &work,
                        kept: None,
                    });
                    self.leave(&work);
                } else {
                    self.work(&work)?.stop()?;
                }
            }
            Request::Keep { work } => match self.work(&work)?.keep()? {
                Kept::Files(files) => self.close(&work, Some(files))?,
                Kept::Refused(files) => send(&Message::Refused {
                    work: &work,
                    files: &files,
                }),
            },
            Request::Discard { work } => self.close(&work, None)?,
        }
        Ok(())
    }

    fn open(&mut self, dir: String, since: Option<String>) -> Result<()> {
        let mut source = Source {
            dir: dir.into(),
            since: since.unwrap_or_else(|| "HEAD".to_string()),
            ledger: None,
        };
        source.dir = source.root()?;
        if let Some(folder) = Folder::open(&source.dir)? {
            // For the first copy not to wait for it. One that needs it says
            // why it failed.
            thread::spawn(move || folder.record().map_err(|e| e.to_string()));
        }
        self.forget();
        let left = Work::unfinished(&source.dir, &self.works);
        self.source = Some(source);
        self.look(true);
        for work in left {
            let id = work.id();
            self.jobs.insert(id.clone(), Job::new(State::Made(work)));
            self.tell(&id, false);
            self.count(&id);
        }
        Ok(())
    }

    /// Asks for something new, in a copy of the project as it is now.
    fn begin(&mut self, text: String) -> Result<()> {
        let mut id = self.spare.take();
        if let Some(spare) = &id
            && let Some(State::Made(work)) = self.jobs.get(spare).map(|job| &job.state)
            && !work.is_current()
        {
            // The project was changed while the user wrote.
            self.drop_job(spare.clone())?;
            id = None;
        }
        let id = match id {
            Some(id) => id,
            None => self.make()?,
        };
        self.shown = Some(id.clone());
        send(&Message::Work {
            work: &id,
            name: work::without_place(&text),
            asked: work::without_place(&text),
            said: "",
            working: true,
        });
        match self.jobs.get_mut(&id).map(|job| &mut job.state) {
            Some(State::Making(asked)) => *asked = Some(text),
            _ => {
                if let Err(e) = self.say(&id, &text) {
                    send(&Message::Failed {
                        to: "ask",
                        work: Some(&id),
                        reason: e.to_string(),
                    });
                }
                self.look(false);
            }
        }
        Ok(())
    }

    fn say(&mut self, id: &str, text: &str) -> Result<()> {
        let (inputs, to) = (self.inputs.clone(), id.to_string());
        self.work(id)?.say(text, move |event| {
            let _ = inputs.send(Input::Did(to.clone(), event));
        })?;
        if let Some(job) = self.jobs.get_mut(id) {
            job.steps = Steps::default();
        }
        self.tell(id, true);
        Ok(())
    }

    /// Starts making a copy, on another thread, for a new work, and returns
    /// the work's id.
    fn make(&mut self) -> Result<String> {
        let source = self.source.as_ref().ok_or("no project is open")?;
        let id = Work::next_id();
        let (project, works) = (source.dir.clone(), self.works.clone());
        let (inputs, to) = (self.inputs.clone(), id.clone());
        thread::spawn(move || {
            let made = Work::new(&project, &works, &to).map_err(|e| e.to_string());
            if let Err(mpsc::SendError(Input::Ready(_, Ok(work)))) =
                inputs.send(Input::Ready(to, made))
            {
                let _ = work.remove();
            }
        });
        self.jobs.insert(id.clone(), Job::new(State::Making(None)));
        Ok(id)
    }

    /// Goes on with the work whose copy was `made`.
    fn ready(&mut self, id: &str, made: std::result::Result<Work, String>) -> Result<()> {
        let Some(job) = self.jobs.get_mut(id) else {
            // It was stopped, or another project was opened.
            return made.map_or(Ok(()), Work::remove);
        };
        let asked = match &mut job.state {
            State::Making(asked) => asked.take(),
            State::Made(_) => None,
        };
        match (made, asked) {
            (Ok(work), asked) => {
                job.state = State::Made(work);
                if let Some(text) = asked {
                    self.say(id, &text)?;
                    self.look_at(id);
                }
                Ok(())
            }
            (Err(e), Some(_)) => Err(e.into()),
            // It is tried again, and then told, once something is asked.
            (Err(_), None) => {
                self.jobs.remove(id);
                self.spare = None;
                Ok(())
            }
        }
    }

    /// Lets go of the project that was open. Its works stay on disk, their
    /// agents end.
    fn forget(&mut self) {
        if let Some(spare) = self.spare.take() {
            let _ = self.drop_job(spare);
        }
        self.jobs.clear();
        self.shown = None;
    }

    /// Passes on what the agent of a work did, and has what changed read
    /// again if that may have changed a file.
    fn follow(&mut self, id: &str, event: &Event) {
        let Some(job) = self.jobs.get_mut(id) else {
            return;
        };
        send(&Message::Agent { work: id, event });
        if let Some((at, step)) = job.steps.hear(event) {
            send(&Message::Step {
                work: id,
                at,
                text: step.text.trim(),
                ok: step.ok,
            });
        }
        let changes = matches!(job.doing, Some(Kind::Run | Kind::Write | Kind::Other));
        let mut look = false;
        match event {
            Event::Said { text } => {
                if !job.saying {
                    job.said.clear();
                }
                job.said.push_str(text);
            }
            Event::Doing { kind, .. } => {
                // The step before it is done.
                look = changes;
                job.doing = Some(*kind);
                job.looked = Instant::now();
            }
            Event::Printing { .. } if changes && job.looked.elapsed() > LOOK => {
                job.looked = Instant::now();
                look = true;
            }
            Event::Did if changes => {
                job.doing = None;
                look = true;
            }
            Event::Over { .. } | Event::Failed { .. } => {
                job.doing = None;
                look = true;
                if let State::Made(work) = &mut job.state {
                    let _ = work.heard(&job.said);
                }
                job.said.clear();
            }
            _ => {}
        }
        job.saying = matches!(event, Event::Said { .. });
        if look {
            self.look_at(id);
        }
    }

    /// Does away with a work that is over.
    fn close(&mut self, id: &str, kept: Option<usize>) -> Result<()> {
        self.work(id)?;
        send(&Message::Closed { work: id, kept });
        let gone = self.drop_job(id.to_string());
        self.leave(id);
        // The project itself has changed.
        if kept.is_some() && self.shown.is_none() {
            self.look(false);
        }
        gone
    }

    fn drop_job(&mut self, id: String) -> Result<()> {
        match self.jobs.remove(&id).map(|job| job.state) {
            Some(State::Made(work)) => work.remove(),
            _ => Ok(()),
        }
    }

    /// Shows the project again if the work that is gone was shown.
    fn leave(&mut self, id: &str) {
        if self.shown.as_deref() == Some(id) {
            self.shown = None;
            self.look(false);
        }
    }

    fn work(&mut self, id: &str) -> Result<&mut Work> {
        match self.jobs.get_mut(id).map(|job| &mut job.state) {
            Some(State::Made(work)) => Ok(work),
            Some(State::Making(_)) => Err("its copy of the project is not ready yet".into()),
            None => Err("this work is not there any more".into()),
        }
    }

    /// Says what is known of a work.
    fn tell(&self, id: &str, working: bool) {
        if let Some(State::Made(work)) = self.jobs.get(id).map(|job| &job.state) {
            send(&Message::Work {
                work: id,
                name: work.name(),
                asked: work
                    .asked()
                    .last()
                    .map_or("", |text| work::without_place(text)),
                said: work.said(),
                working,
            });
        }
    }

    /// Asks for the map of what is shown.
    fn look(&self, afresh: bool) {
        if let Some(source) = self.source_of(self.shown.as_deref()) {
            self.maps.ask(self.shown.clone(), source, afresh);
        }
    }

    /// Asks for the map of a work if it is shown, and else only for what
    /// changed in it.
    fn look_at(&self, id: &str) {
        if self.shown.as_deref() == Some(id) {
            self.look(false);
        } else {
            self.count(id);
        }
    }

    fn count(&self, id: &str) {
        if let Some(source) = self.source_of(Some(id)) {
            self.maps.count(id.to_string(), source);
        }
    }

    /// Where the project is, or the copy of a work that has one.
    fn source_of(&self, work: Option<&str>) -> Option<Source> {
        let job = work.and_then(|id| self.jobs.get(id));
        let Some(State::Made(work)) = job.map(|job| &job.state) else {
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

impl Job {
    fn new(state: State) -> Self {
        Self {
            state,
            doing: None,
            looked: Instant::now(),
            said: String::new(),
            saying: false,
            steps: Steps::default(),
        }
    }
}

impl Request {
    /// What the request is called in the messages, and the work it is
    /// about.
    fn name(&self) -> (&'static str, Option<String>) {
        match self {
            Request::Open { .. } => ("open", None),
            Request::Show { work } => ("show", work.clone()),
            Request::Reload => ("reload", None),
            Request::Code { .. } => ("code", None),
            Request::Prepare => ("prepare", None),
            Request::Ask { work, .. } => ("ask", work.clone()),
            Request::Rename { work, .. } => ("rename", Some(work.clone())),
            Request::Stop { work } => ("stop", Some(work.clone())),
            Request::Keep { work } => ("keep", Some(work.clone())),
            Request::Discard { work } => ("discard", Some(work.clone())),
        }
    }
}

fn send(message: &Message) {
    if let Ok(line) = message.line() {
        let _ = writeln!(io::stdout().lock(), "{line}");
    }
}
