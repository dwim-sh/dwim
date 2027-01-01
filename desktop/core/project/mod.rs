//! What a project is made of, read from its files and from git: its parts,
//! the files in them, which part uses which, and what changed since a
//! commit. All of it is fact; nothing is guessed.

mod code;
mod git;
mod languages;
mod layout;
mod parts;

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
    path::PathBuf,
};

use serde::Serialize;

pub use crate::project::code::{Code, Kind, Line, Mark, code, paint};
use crate::project::{git::Git, languages::Links};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The map of a project.
#[derive(Serialize)]
pub struct Map {
    /// What the project's directory is called.
    pub name: String,
    pub parts: Vec<Part>,
    pub links: Vec<Link>,
    /// Which file uses which, by their paths.
    pub uses: Links,
    /// Whether it is in git, so that what changed since a commit is known.
    pub tracked: bool,
    /// How many files git has that are gone from the disk.
    pub missing: usize,
}

/// Where a project is read from, and since when its changes are told.
#[derive(Clone)]
pub struct Source {
    pub dir: PathBuf,
    /// A commit, or a tree.
    pub since: String,
    /// The git directory that knows the project, if that is not the one it
    /// has: `dir` is the project's top then.
    pub ledger: Option<PathBuf>,
}

impl Source {
    /// The top of the project.
    pub fn root(&self) -> Result<PathBuf> {
        Ok(self.git()?.root().to_path_buf())
    }

    fn git(&self) -> Result<Git> {
        match &self.ledger {
            Some(ledger) => Ok(Git::with_ledger(&self.dir, ledger)),
            None => Git::open(&self.dir),
        }
    }
}

/// A part of a project: a folder, where it is on the map, and its files.
#[derive(Serialize)]
pub struct Part {
    /// The folder, which tells the part from the others; empty for the
    /// files at the top.
    pub id: String,
    pub name: String,
    pub lines: usize,
    /// Its left, top, width and height on the map.
    pub frame: [f64; 4],
    pub files: Vec<File>,
}

/// A file of a part.
#[derive(Serialize)]
pub struct File {
    /// Its path in the project.
    pub id: String,
    /// Its path in the part.
    pub name: String,
    pub lines: usize,
    /// What the file says it is for, if it does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub about: Option<String>,
    /// What changed in it, if anything did. A file that is not code is on
    /// the map only then.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub change: Option<Change>,
    /// Whether the change is that it is there no more.
    pub gone: bool,
    /// Its left, top, width and height in the part, which is 1 by 1.
    pub frame: [f64; 4],
}

/// How many lines of a file were added and removed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Change {
    pub added: usize,
    pub removed: usize,
}

/// One part using another.
#[derive(Serialize)]
pub struct Link {
    pub from: String,
    pub to: String,
    /// Whether it was not there before the changes.
    pub new: bool,
}

/// What changed in the project at `source`, by the paths of its files.
pub fn changes(source: &Source) -> Result<BTreeMap<String, Change>> {
    source.git()?.changes(&source.since, &BTreeMap::new())
}

/// The map of the project at `source` as its files are now. What was on
/// the map `last` stays in its place.
pub fn map(source: &Source, last: Option<&Map>) -> Result<Map> {
    let git = source.git()?;
    let since = source.since.as_str();
    let mut files = BTreeMap::new();
    // Files that git has and the disk has not, though no one told git.
    let mut gone = BTreeSet::new();
    for path in git.files()? {
        let full = git.root().join(&path);
        let there = if languages::is_code(&path) {
            fs::read(full).map(|bytes| {
                files.insert(path.clone(), String::from_utf8_lossy(&bytes).into_owned());
            })
        } else {
            fs::metadata(full).map(drop)
        };
        match there {
            Ok(()) => {}
            // In a copy it is the agent that removed them: a change.
            Err(_) if source.ledger.is_some() => {}
            Err(_) => drop(gone.insert(path)),
        }
    }
    let changes = git.changes(since, &files)?;
    let before = if git.has_history() {
        git.read(since, languages::has_links)?
    } else {
        BTreeMap::new()
    };

    let lines = |text: &str| text.lines().count();
    let sizes: BTreeMap<&str, usize> = files
        .iter()
        .map(|(path, text)| (path.as_str(), lines(text)))
        .collect();
    let folders = match last {
        Some(last) => {
            let had = last.parts.iter().map(|part| part.id.clone()).collect();
            parts::more_folders(had, &sizes)
        }
        None => parts::folders(&sizes, &git.manifests()?),
    };
    // What changed is all on the map, code or not, to be looked at.
    let others: BTreeMap<&str, usize> = changes
        .iter()
        .filter(|(path, _)| !files.contains_key(*path) && !gone.contains(*path))
        .map(|(path, change)| (path.as_str(), change.added.max(change.removed)))
        .collect();
    let folders = parts::more_folders(folders, &others);
    let old = languages::links(&languages::uses(&before), &folders);
    let uses = languages::uses(&files);
    let links: Vec<Link> = languages::links(&uses, &folders)
        .into_iter()
        .map(|(from, to)| Link {
            new: git.has_history() && !old.contains(&(from.clone(), to.clone())),
            from,
            to,
        })
        .collect();

    let mut parts: Vec<Part> = folders
        .iter()
        .map(|folder| Part {
            id: folder.clone(),
            name: parts::name(folder, &folders),
            lines: 0,
            frame: [0.0; 4],
            files: Vec::new(),
        })
        .collect();
    for (&path, &lines) in sizes.iter().chain(&others) {
        let folder = parts::folder(path, &folders);
        let Some(part) = parts.iter_mut().find(|part| part.id == folder) else {
            continue;
        };
        part.lines += lines;
        part.files.push(File {
            id: path.to_string(),
            name: path[folder.len()..].trim_start_matches('/').to_string(),
            lines,
            about: files
                .get(path)
                .and_then(|text| languages::about(path, text)),
            change: changes.get(path).copied(),
            gone: fs::symlink_metadata(git.root().join(path)).is_err(),
            frame: [0.0; 4],
        });
    }
    parts.retain(|part| !part.files.is_empty());
    let there: BTreeSet<&str> = parts.iter().map(|part| part.id.as_str()).collect();
    let links: Vec<Link> = links
        .into_iter()
        .filter(|link| there.contains(link.from.as_str()) && there.contains(link.to.as_str()))
        .collect();
    layout::lay_out(&mut parts, &links, last.map_or(&[], |last| &last.parts));
    Ok(Map {
        name: git
            .root()
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned()),
        parts,
        links,
        uses,
        tracked: git.has_history(),
        missing: gone.len(),
    })
}
