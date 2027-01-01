//! Answers an app's requests about one project, until it hangs up.

use std::{
    collections::BTreeMap,
    error::Error,
    io::{self, BufRead, Write},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use crate::{
    bridge::{Message, Request, maps::Maps},
    folder::Folder,
    project::{self, Source},
    prose,
    work::{
        self, Event, Kind, Landed, Work,
        result::{self, Printed, Row, State as Is, Wanted},
        steps::Steps,
    },
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// How often what the agent is saying is shown.
const PAINT: Duration = Duration::from_millis(100);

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
    Ready(String, std::result::Result<Box<Work>, String>),
    /// The command of the work with this id has ended.
    Printed(String, std::result::Result<Printed, String>),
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
    /// When what it says was last shown.
    painted: Instant,
    /// The program whose result it is about, if it is about one.
    program: Option<Program>,
}

enum State {
    /// Its copy is being made, and what to do once it is, if that has been
    /// said.
    Making(Option<String>),
    Made(Box<Work>),
}

/// A command that is run for a work, again whenever the agent has changed
/// something.
struct Program {
    command: String,
    /// What it printed last.
    now: Printed,
    problem: Option<String>,
    /// Stops the run under way, if there is one.
    running: Option<Arc<AtomicBool>>,
    /// Whether to run it once more after that.
    again: bool,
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
            Input::Printed(id, printed) => bridge.printed(&id, printed),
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
                if let Some(id) = self.shown.clone()
                    && let Some(program) = self.jobs[&id].program.as_ref()
                    && program.never_ran()
                {
                    self.check(&id);
                }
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
                    Some(id) => {
                        self.say(&id, &text)?;
                        self.look_at(&id);
                    }
                    None => self.begin(text)?,
                }
            }
            Request::Again { work } => {
                self.work(&work)?;
                self.check(&work);
            }
            Request::Want { work, text } => self.want(&work, text)?,
            Request::Rename { work, name } => self.work(&work)?.rename(&name)?,
            Request::Stop { work } => {
                if let Some(State::Making(_)) = self.jobs.get(&work).map(|job| &job.state) {
                    // Nothing was done yet. Its copy is deleted once made.
                    self.jobs.remove(&work);
                    send(&Message::Closed { work: &work });
                    self.leave(&work);
                } else {
                    let program = self.jobs.get(&work).and_then(|job| job.program.as_ref());
                    let running = program.and_then(|program| program.running.as_ref());
                    if let Some(stop) = running {
                        stop.store(true, Ordering::Relaxed);
                    }
                    let ran = running.is_some();
                    let stopped = self.work(&work)?.stop();
                    // There may have been only the command to stop.
                    if !ran {
                        stopped?;
                    }
                }
            }
            Request::Delete { work } => {
                self.work(&work)?;
                send(&Message::Closed { work: &work });
                let gone = self.drop_job(work.clone());
                self.leave(&work);
                gone?;
            }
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
            let command = work.shows().map(str::to_string);
            let mut job = Job::new(State::Made(Box::new(work)));
            job.program = command.map(Program::new);
            self.jobs.insert(id.clone(), job);
            self.tell(&id, false);
            self.count(&id);
        }
        Ok(())
    }

    /// Asks for something new, in a copy of the project as it is now.
    fn begin(&mut self, asked: String) -> Result<()> {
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
            name: work::without_place(&asked),
            asked: work::without_place(&asked),
            said: "",
            landed: false,
            working: true,
        });
        match self.jobs.get_mut(&id).map(|job| &mut job.state) {
            Some(State::Making(next)) => *next = Some(asked),
            _ => {
                if let Err(e) = self.say(&id, &asked) {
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

    /// Has the agent make the program of a work print `text`.
    fn want(&mut self, id: &str, text: String) -> Result<()> {
        let program = self.jobs.get(id).and_then(|job| job.program.as_ref());
        let program = program.ok_or("nothing is shown")?;
        let wanted = Wanted {
            command: program.command.clone(),
            before: program.now.text.clone(),
            wanted: text,
        };
        let (inputs, to) = (self.inputs.clone(), id.to_string());
        self.work(id)?.want(wanted, move |event| {
            let _ = inputs.send(Input::Did(to.clone(), event));
        })?;
        if let Some(job) = self.jobs.get_mut(id) {
            job.steps = Steps::default();
        }
        self.tell(id, true);
        self.tell_result(id);
        self.look_at(id);
        Ok(())
    }

    /// Runs the command of a work, on another thread, if it has one. If it
    /// is running already, what it prints may be out of date: it is run
    /// once more after that.
    fn check(&mut self, id: &str) {
        let Some(Job {
            state: State::Made(work),
            program: Some(program),
            ..
        }) = self.jobs.get_mut(id)
        else {
            return;
        };
        if program.running.is_some() {
            program.again = true;
            return;
        }
        match work.shell(&program.command) {
            Ok(command) => {
                let stop = Arc::new(AtomicBool::new(false));
                program.running = Some(stop.clone());
                let (inputs, to) = (self.inputs.clone(), id.to_string());
                thread::spawn(move || {
                    let _ = inputs.send(Input::Printed(to, result::run(command, &stop)));
                });
            }
            Err(e) => program.problem = Some(e.to_string()),
        }
        self.tell_result(id);
    }

    fn printed(&mut self, id: &str, printed: std::result::Result<Printed, String>) {
        let Some(program) = self.jobs.get_mut(id).and_then(|job| job.program.as_mut()) else {
            return;
        };
        program.running = None;
        match printed {
            Ok(printed) => (program.now, program.problem) = (printed, None),
            Err(reason) => program.problem = Some(reason),
        }
        let again = std::mem::take(&mut program.again);
        self.tell_result(id);
        if again {
            self.check(id);
        }
    }

    /// Says what the command of a work prints, next to what it should.
    fn tell_result(&self, id: &str) {
        let Some(Job {
            state: State::Made(work),
            program: Some(program),
            ..
        }) = self.jobs.get(id)
        else {
            return;
        };
        let wanted = work.wanted().filter(|w| w.command == program.command);
        let rows = match wanted {
            Some(wanted) => wanted.rows(&program.now.text),
            None => {
                let lines = program.now.text.lines();
                let row = |line: &str| Row {
                    state: Is::Same,
                    text: line.to_string(),
                };
                lines.map(row).collect()
            }
        };
        send(&Message::Result {
            work: id,
            command: &program.command,
            running: program.running.is_some(),
            ok: program.now.ok,
            wanted: wanted.is_some(),
            rows: &rows,
            problem: program.problem.as_deref(),
        });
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
            let made = Work::new(&project, &works, &to);
            let made = made.map(Box::new).map_err(|e| e.to_string());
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
    fn ready(&mut self, id: &str, made: std::result::Result<Box<Work>, String>) -> Result<()> {
        let Some(job) = self.jobs.get_mut(id) else {
            // It was stopped, or another project was opened.
            return made.map_or(Ok(()), |work| work.remove());
        };
        let asked = match &mut job.state {
            State::Making(asked) => asked.take(),
            State::Made(_) => None,
        };
        match (made, asked) {
            (Ok(work), asked) => {
                job.state = State::Made(work);
                if let Some(asked) = asked {
                    self.say(id, &asked)?;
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
        // That it is over is told once the project has what was done.
        if matches!(event, Event::Over { stopped: false }) {
            self.land(id);
        }
        let Some(job) = self.jobs.get_mut(id) else {
            return;
        };
        send(&Message::Agent { work: id, event });
        if job.saying && !matches!(event, Event::Said { .. }) {
            job.paint(id);
        }
        if let Some((at, step)) = job.steps.hear(event) {
            send(&Message::Step {
                work: id,
                at,
                text: step.text.trim(),
                ok: step.ok,
            });
        }
        let changes = matches!(job.doing, Some(Kind::Run | Kind::Write | Kind::Other));
        let (mut look, mut check) = (false, false);
        match event {
            Event::Said { text } => {
                // After more thought it goes on, in another paragraph.
                if !job.saying && !job.said.is_empty() {
                    job.said.push_str("\n\n");
                }
                job.said.push_str(text);
                if job.painted.elapsed() > PAINT {
                    job.paint(id);
                }
            }
            Event::Doing { kind, .. } => {
                // What it said was about this step, and not its answer.
                job.said.clear();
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
                (look, check) = (true, true);
            }
            Event::Over { .. } | Event::Failed { .. } => {
                job.doing = None;
                (look, check) = (true, true);
                if let State::Made(work) = &mut job.state {
                    let (said, command) = result::shown(&job.said);
                    let _ = work.heard(&said);
                    // The user has typed over what one command prints: that
                    // one stays.
                    if let Some(command) = command.filter(|_| work.wanted().is_none()) {
                        let _ = work.show(&command);
                        if job.program.as_ref().is_none_or(|p| p.command != command) {
                            job.program = Some(Program::new(command));
                        }
                    }
                }
                job.said.clear();
            }
            _ => {}
        }
        job.saying = matches!(event, Event::Said { .. });
        if look {
            self.look_at(id);
        }
        if check {
            self.check(id);
        }
    }

    /// Puts what was done in a work in the project: all of it or, if the
    /// user changed the same lines, nothing.
    fn land(&mut self, id: &str) {
        match self.work(id).and_then(Work::land) {
            Ok(Landed::Files(count)) => {
                send(&Message::Landed { work: id, count });
                // The project itself has changed.
                if count > 0 && self.shown.is_none() {
                    self.look(false);
                }
            }
            Ok(Landed::Refused(files)) => send(&Message::Refused {
                work: id,
                files: &files,
            }),
            Err(e) => send(&Message::Failed {
                to: "land",
                work: Some(id),
                reason: e.to_string(),
            }),
        }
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
                    .filter(|text| work.wanted().is_none_or(|w| w.request() != **text))
                    .map_or("", |text| work::without_place(text)),
                said: work.said(),
                landed: work.has_landed(),
                working,
            });
            send(&Message::Prose {
                work: id,
                blocks: &prose::read(work.said()),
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
            painted: Instant::now(),
            program: None,
        }
    }

    /// Shows what the agent of the work has said.
    fn paint(&mut self, id: &str) {
        self.painted = Instant::now();
        send(&Message::Prose {
            work: id,
            blocks: &prose::read(&result::shown(&self.said).0),
        });
    }
}

impl Program {
    fn new(command: String) -> Self {
        Self {
            command,
            now: Printed::default(),
            problem: None,
            running: None,
            again: false,
        }
    }

    fn never_ran(&self) -> bool {
        self.running.is_none() && self.problem.is_none() && self.now == Printed::default()
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        if let Some(stop) = &self.running {
            stop.store(true, Ordering::Relaxed);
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
            Request::Again { work } => ("again", Some(work.clone())),
            Request::Want { work, .. } => ("want", Some(work.clone())),
            Request::Rename { work, .. } => ("rename", Some(work.clone())),
            Request::Stop { work } => ("stop", Some(work.clone())),
            Request::Delete { work } => ("delete", Some(work.clone())),
        }
    }
}

fn send(message: &Message) {
    if let Ok(line) = message.line() {
        let _ = writeln!(io::stdout().lock(), "{line}");
    }
}
