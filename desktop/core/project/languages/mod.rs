//! The programming languages the map can read. A language is a file here
//! and a line in [`LANGUAGES`]; files of any other are on the map without
//! links.

mod rust;

use std::collections::{BTreeMap, BTreeSet};

use crate::project::parts;

/// Which part uses which.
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

static LANGUAGES: [&dyn Language; 1] = [&rust::Rust];

/// Whether the file at `path` is code, as its name has it, and not code
/// that comes from elsewhere.
pub fn is_code(path: &str) -> bool {
    const ENDINGS: [&str; 30] = [
        "rs", "ts", "tsx", "js", "jsx", "mjs", "py", "go", "swift", "c", "cc", "cpp", "h", "hpp",
        "m", "mm", "java", "kt", "rb", "cs", "vue", "svelte", "css", "scss", "metal", "wgsl", "cu",
        "lean", "sh", "sql",
    ];
    const ELSEWHERE: [&str; 5] = [
        "third_party",
        "third-party",
        "vendor",
        "node_modules",
        "dist",
    ];
    path.rsplit_once('.')
        .is_some_and(|(_, ending)| ENDINGS.contains(&ending))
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

/// Which of the parts `folders` uses which, from what `files` import.
pub fn links(files: &BTreeMap<String, String>, folders: &[String]) -> Links {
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
        .map(|(from, to)| {
            (
                parts::folder(&from, folders).to_string(),
                parts::folder(&to, folders).to_string(),
            )
        })
        .filter(|(from, to)| from != to)
        .collect()
}
