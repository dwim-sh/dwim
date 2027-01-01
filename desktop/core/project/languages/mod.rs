//! The programming languages the map can read. A language is a file here
//! and a line in [`LANGUAGES`]; files of any other are on the map without
//! links.

mod python;
mod rust;
mod script;

use std::collections::{BTreeMap, BTreeSet};

use crate::project::parts;

/// Which uses which, of files or of parts.
pub type Links = BTreeSet<(String, String)>;

/// A programming language.
trait Language: Sync {
    /// Whether the file at `path` is written in it.
    fn has(&self, path: &str) -> bool;

    /// What the file says it is for, in its first sentence.
    fn about(&self, text: &str) -> Option<String>;

    /// The files and folders of the project that each of `files`, all of
    /// this language, uses: pairs of the path that uses and the path used.
    fn uses(&self, files: &BTreeMap<&str, &str>) -> Vec<(String, String)>;
}

static LANGUAGES: [&dyn Language; 3] = [&rust::Rust, &script::Script, &python::Python];

/// Whether the file at `path` is code, as its name has it, and not code
/// that comes from elsewhere.
pub fn is_code(path: &str) -> bool {
    const OTHER: &[&str] = &[
        "go", "swift", "c", "cc", "cpp", "h", "hpp", "m", "mm", "java", "kt", "rb", "cs", "css",
        "scss", "metal", "wgsl", "cu", "lean", "sh", "sql",
    ];
    const ELSEWHERE: [&str; 5] = [
        "third_party",
        "third-party",
        "vendor",
        "node_modules",
        "dist",
    ];
    (has_links(path)
        || path
            .rsplit_once('.')
            .is_some_and(|(_, ending)| OTHER.contains(&ending)))
        && !path.split('/').any(|folder| ELSEWHERE.contains(&folder))
}

/// Whether links are read from the file at `path`.
pub fn has_links(path: &str) -> bool {
    LANGUAGES.iter().any(|language| language.has(path))
}

/// What the file at `path` says it is for, if it says so.
pub fn about(path: &str, text: &str) -> Option<String> {
    LANGUAGES
        .iter()
        .find(|language| language.has(path))?
        .about(text)
}

/// Which of `files` uses which, from what they import.
pub fn uses(files: &BTreeMap<String, String>) -> Links {
    LANGUAGES
        .iter()
        .flat_map(|language| {
            let own = files
                .iter()
                .filter(|(path, _)| language.has(path))
                .map(|(path, text)| (path.as_str(), text.as_str()))
                .collect();
            language.uses(&own)
        })
        .filter(|(from, to)| from != to)
        .collect()
}

/// Which of the parts `folders` uses which, where files have the links
/// `uses`.
pub fn links(uses: &Links, folders: &[String]) -> Links {
    uses.iter()
        .map(|(from, to)| {
            (
                parts::folder(from, folders).to_string(),
                parts::folder(to, folders).to_string(),
            )
        })
        .filter(|(from, to)| from != to)
        .collect()
}

/// The path that `name` is from `folder`; `None` if it leaves the project.
fn join(folder: &str, name: &str) -> Option<String> {
    let mut path: Vec<&str> = folder.split('/').filter(|step| !step.is_empty()).collect();
    for step in name.split('/') {
        match step {
            "" | "." => {}
            ".." => {
                path.pop()?;
            }
            _ => path.push(step),
        }
    }
    Some(path.join("/"))
}

/// `folder`, and each folder around it up to the top of the project.
fn around(folder: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(folder), |folder| {
        (!folder.is_empty()).then(|| folder.rsplit_once('/').map_or("", |(around, _)| around))
    })
}
