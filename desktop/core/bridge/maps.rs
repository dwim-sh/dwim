//! Reads projects on a thread of its own, so that nothing waits for it.

use std::{
    collections::{BTreeMap, HashMap},
    sync::mpsc,
    thread,
};

use crate::{
    bridge::Message,
    project::{self, Map, Source},
};

/// Where maps, and what works have changed, are asked for.
pub struct Maps {
    asked: mpsc::Sender<Asked>,
}

enum Asked {
    Map {
        /// The work whose copy it is of, or none for the project itself.
        work: Option<String>,
        source: Source,
        afresh: bool,
    },
    Changes {
        work: String,
        source: Source,
    },
}

impl Maps {
    /// Has what is asked for sent by `send`.
    pub fn new(send: impl Fn(&Message) + Send + 'static) -> Self {
        let (asked, all) = mpsc::channel();
        thread::spawn(move || {
            // The last map of each work, and of the project.
            let mut last: HashMap<Option<String>, Map> = HashMap::new();
            while let Ok(first) = all.recv() {
                // Only the newest map that came meanwhile matters, and what
                // each work has changed once.
                let mut map = None;
                let mut changes = BTreeMap::new();
                for asked in std::iter::once(first).chain(all.try_iter()) {
                    match asked {
                        Asked::Map {
                            work,
                            source,
                            afresh,
                        } => {
                            if afresh {
                                last.clear();
                            }
                            map = Some((work, source));
                        }
                        Asked::Changes { work, source } => drop(changes.insert(work, source)),
                    }
                }
                if let Some((work, source)) = map {
                    // A work seen for the first time is laid out as the
                    // project is.
                    let before = last.get(&work).or_else(|| last.get(&None));
                    match project::map(&source, before) {
                        Ok(map) => {
                            send(&Message::Map {
                                work: work.as_deref(),
                                map: &map,
                            });
                            last.insert(work, map);
                        }
                        Err(e) => send(&Message::Failed {
                            to: "map",
                            work: work.as_deref(),
                            reason: e.to_string(),
                        }),
                    }
                }
                for (work, source) in changes {
                    // A copy may be gone by now, with nothing to tell.
                    if let Ok(files) = project::changes(&source) {
                        send(&Message::Changed {
                            work: &work,
                            files: &files,
                        });
                    }
                }
            }
        });
        Self { asked }
    }

    /// Asks for the map of the project at `source`, which is the copy of
    /// `work` if there is one: laid out `afresh`, or with what was on the
    /// last one in its place.
    pub fn ask(&self, work: Option<String>, source: Source, afresh: bool) {
        let _ = self.asked.send(Asked::Map {
            work,
            source,
            afresh,
        });
    }

    /// Asks what `work` has changed in its copy at `source`.
    pub fn count(&self, work: String, source: Source) {
        let _ = self.asked.send(Asked::Changes { work, source });
    }
}
