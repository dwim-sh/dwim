//! Reads maps on a thread of its own, so that nothing waits for one.

use std::{sync::mpsc, thread};

use crate::{
    bridge::Message,
    project::{self, Map, Source},
};

/// Where maps are asked for.
pub struct Maps {
    asked: mpsc::Sender<(Source, bool)>,
}

impl Maps {
    /// Has the maps asked for sent by `send`.
    pub fn new(send: impl Fn(&Message) + Send + 'static) -> Self {
        let (asked, sources) = mpsc::channel::<(Source, bool)>();
        thread::spawn(move || {
            let mut last: Option<Map> = None;
            while let Ok((mut source, mut afresh)) = sources.recv() {
                // Only the newest of those that came meanwhile matters.
                while let Ok((newer, again)) = sources.try_recv() {
                    source = newer;
                    afresh |= again;
                }
                if afresh {
                    last = None;
                }
                match project::map(&source, last.as_ref()) {
                    Ok(map) => {
                        send(&Message::Map(&map));
                        last = Some(map);
                    }
                    Err(e) => send(&Message::Failed {
                        to: "map",
                        reason: e.to_string(),
                    }),
                }
            }
        });
        Self { asked }
    }

    /// Asks for the map of the project at `source`: laid out `afresh`, or
    /// with what was on the last one in its place.
    pub fn ask(&self, source: Source, afresh: bool) {
        let _ = self.asked.send((source, afresh));
    }
}
