//! Rust: a file uses the modules that its paths from `crate`, `self` and
//! `super` name, and those from the name of another crate in the project,
//! which is taken to be that of its folder.

use std::collections::{BTreeMap, BTreeSet};

use crate::project::languages::Language;

pub struct Rust;

impl Language for Rust {
    fn has(&self, path: &str) -> bool {
        path.ends_with(".rs")
    }

    fn about(&self, text: &str) -> Option<String> {
        let said: Vec<&str> = text
            .lines()
            .take_while(|line| line.starts_with("//!"))
            .map(|line| line.trim_start_matches("//!").trim())
            .take_while(|line| !line.is_empty())
            .collect();
        let said = said.join(" ").replace('`', "");
        let end = [". ", ": ", "; "]
            .iter()
            .filter_map(|end| said.find(end))
            .min()
            .unwrap_or(said.len());
        let sentence = said[..end].trim_end_matches('.');
        (!sentence.is_empty()).then(|| sentence.to_string())
    }

    fn uses(&self, files: &BTreeMap<&str, &str>) -> Vec<(String, String)> {
        // A crate is what is around its `lib.rs` or `main.rs`.
        let around = |name: &'static str| {
            files
                .keys()
                .filter_map(move |path| path.strip_suffix(name))
                .filter(|root| root.is_empty() || root.ends_with('/'))
        };
        let libraries: Vec<&str> = around("lib.rs").collect();
        let roots: Vec<&str> = libraries.iter().copied().chain(around("main.rs")).collect();
        let library = libraries
            .iter()
            .copied()
            .find(|root| root.is_empty() || *root == "src/");
        let mut used = Vec::new();
        for (path, text) in files {
            let root = roots
                .iter()
                .copied()
                .filter(|root| path.starts_with(root))
                .max_by_key(|root| root.len());
            // The library calls its own modules by `crate`; what is beside
            // it, such as a command or an example, by the library's name.
            let beside = root != library
                || ["examples/", "tests/", "benches/"]
                    .iter()
                    .any(|folder| path.starts_with(folder));
            let mut targets = BTreeSet::new();
            for names in paths(text) {
                let rest = &names[1..];
                let found = match names[0].as_str() {
                    "std" | "core" | "alloc" => None,
                    "crate" => root.and_then(|root| module(files, root, rest)),
                    "self" | "super" => root.and_then(|root| relative(files, root, path, &names)),
                    name => match named(&libraries, name, path) {
                        // What is in no module of it is said in its top one.
                        Some(root) => {
                            module(files, root, rest).or_else(|| Some(format!("{root}lib.rs")))
                        }
                        None => library
                            .filter(|_| beside)
                            .and_then(|root| module(files, root, rest)),
                    },
                };
                if let Some(to) = found
                    && targets.insert(to.clone())
                {
                    used.push((path.to_string(), to));
                }
            }
        }
        used
    }
}

/// The root of the library called `name`. Of several, as where a project
/// has a copy of itself, it is the one closest to the file at `path`.
fn named<'a>(libraries: &[&'a str], name: &str, path: &str) -> Option<&'a str> {
    let shared = |root: &str| {
        root.split('/')
            .zip(path.split('/'))
            .take_while(|(a, b)| a == b)
            .count()
    };
    libraries
        .iter()
        .copied()
        .filter(|root| {
            let folder = root.trim_end_matches('/');
            let folder = folder.strip_suffix("/src").unwrap_or(folder);
            let own = folder.rsplit('/').next().unwrap_or_default();
            own.replace('-', "_") == name
        })
        .max_by_key(|root| shared(root))
}

/// The file of the module that the first of `names` go down to from the
/// folder `from`. The last ones are what is in it.
fn module(files: &BTreeMap<&str, &str>, from: &str, names: &[String]) -> Option<String> {
    (1..=names.len()).rev().find_map(|count| {
        let base = format!("{from}{}", names[..count].join("/"));
        [format!("{base}.rs"), format!("{base}/mod.rs")]
            .into_iter()
            .find(|file| files.contains_key(file.as_str()))
    })
}

/// The file that `names`, which start with `self` or `super`, lead to from
/// the one at `path` in the crate at `root`.
fn relative(
    files: &BTreeMap<&str, &str>,
    root: &str,
    path: &str,
    names: &[String],
) -> Option<String> {
    let own = path.strip_prefix(root)?.strip_suffix(".rs")?;
    let mut at: Vec<String> = own.split('/').map(str::to_string).collect();
    if matches!(at.last()?.as_str(), "mod" | "lib" | "main") {
        at.pop();
    }
    let ups = names.iter().take_while(|name| *name == "super").count();
    at.truncate(at.len().checked_sub(ups)?);
    let steps = names
        .iter()
        .take_while(|name| *name == "super" || *name == "self")
        .count();
    let whole: Vec<String> = at.iter().chain(&names[steps..]).cloned().collect();
    module(files, root, &whole)
}

/// The paths in `text`, each as its names. What tests and comments say is
/// left out.
fn paths(text: &str) -> BTreeSet<Vec<String>> {
    let mut code = String::new();
    let mut lines = text.lines().peekable();
    while let Some(line) = lines.next() {
        let tests = line.trim().starts_with("#[cfg(test)]")
            && lines.peek().is_some_and(|next| next.contains("mod "));
        if tests {
            break;
        }
        code.push_str(line.split("//").next().unwrap_or_default());
        code.push('\n');
    }
    let mut found = BTreeSet::new();
    let mut rest = code.as_str();
    while let Some(start) = rest.find(is_name) {
        // A path that starts with `::` or a type is not one from a module.
        let inner = rest[..start].ends_with("::");
        let (name, after) = take_name(&rest[start..]);
        rest = match after.strip_prefix("::") {
            Some(after) if !inner => branch(after, &[name.to_string()], &mut found),
            _ => after,
        };
    }
    found
}

/// Reads what comes after `names` and a `::`: a name, or a group of paths
/// in braces. Returns what is after it.
fn branch<'a>(text: &'a str, names: &[String], found: &mut BTreeSet<Vec<String>>) -> &'a str {
    let text = text.trim_start();
    let Some(mut rest) = text.strip_prefix('{') else {
        let (name, rest) = take_name(text);
        if name.is_empty() {
            found.insert(names.to_vec());
            return rest;
        }
        let names = [names, &[name.to_string()]].concat();
        return match rest.strip_prefix("::") {
            Some(rest) => branch(rest, &names, found),
            None => {
                found.insert(names);
                rest
            }
        };
    };
    loop {
        rest = rest.trim_start_matches(|c: char| c == ',' || c.is_whitespace());
        if rest.is_empty() {
            return rest;
        }
        if let Some(rest) = rest.strip_prefix('}') {
            return rest;
        }
        rest = branch(rest, names, found);
        // What it is called here instead does not matter.
        rest = &rest[rest.find([',', '}']).unwrap_or(rest.len())..];
    }
}

/// The name `text` starts with, if it does, and what is after it.
fn take_name(text: &str) -> (&str, &str) {
    text.split_at(text.find(|c| !is_name(c)).unwrap_or(text.len()))
}

fn is_name(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uses(files: &[(&str, &str)]) -> Vec<(String, String)> {
        Rust.uses(&files.iter().copied().collect())
    }

    fn pair(from: &str, to: &str) -> (String, String) {
        (from.to_string(), to.to_string())
    }

    #[test]
    fn a_file_uses_the_modules_of_its_crate() {
        let files = [
            ("lib.rs", ""),
            (
                "ui/a.rs",
                "use crate::{\n    tools::{self, plan},\n    model,\n};\nfn f() { crate::sys::go() }",
            ),
            ("tools/mod.rs", ""),
            ("model.rs", ""),
            ("sys/mod.rs", ""),
            ("plan/mod.rs", ""),
        ];
        assert_eq!(
            uses(&files),
            [
                pair("ui/a.rs", "model.rs"),
                pair("ui/a.rs", "sys/mod.rs"),
                pair("ui/a.rs", "tools/mod.rs")
            ]
        );
    }

    #[test]
    fn a_command_uses_the_modules_of_the_library_and_its_own() {
        let files = [
            ("lib.rs", ""),
            ("cli/main.rs", "use app::tools::Tool;\nuse crate::opts;"),
            ("cli/opts.rs", ""),
            ("tools/mod.rs", ""),
        ];
        assert_eq!(
            uses(&files),
            [
                pair("cli/main.rs", "tools/mod.rs"),
                pair("cli/main.rs", "cli/opts.rs")
            ]
        );
    }

    #[test]
    fn a_crate_uses_the_others_of_the_project_by_their_names() {
        let files = [
            (
                "crates/fold-lab/src/main.rs",
                "use fold_core::{form::{Form, Fold as F}, Store};\nuse serde::form;",
            ),
            ("crates/fold-core/src/lib.rs", ""),
            ("crates/fold-core/src/form.rs", ""),
            ("old/crates/fold-core/src/lib.rs", ""),
            ("old/crates/fold-core/src/form.rs", ""),
        ];
        let main = "crates/fold-lab/src/main.rs";
        assert_eq!(
            uses(&files),
            [
                pair(main, "crates/fold-core/src/lib.rs"),
                pair(main, "crates/fold-core/src/form.rs")
            ]
        );
    }

    #[test]
    fn a_path_leads_to_the_innermost_file() {
        let files = [
            ("lib.rs", ""),
            (
                "ui/tui/mod.rs",
                "use crate::tools::{bash::Bash, call};\nuse super::config::Config;\nuse self::keys;",
            ),
            ("ui/config.rs", ""),
            ("ui/tui/keys.rs", ""),
            ("tools/mod.rs", ""),
            ("tools/bash.rs", ""),
        ];
        let from = "ui/tui/mod.rs";
        assert_eq!(
            uses(&files),
            [
                pair(from, "tools/bash.rs"),
                pair(from, "tools/mod.rs"),
                pair(from, "ui/tui/keys.rs"),
                pair(from, "ui/config.rs")
            ]
        );
    }

    #[test]
    fn tests_and_comments_use_nothing() {
        let files = [
            ("lib.rs", ""),
            (
                "ui/a.rs",
                "// crate::tools\n#[cfg(test)]\nmod tests { use crate::tools; }",
            ),
            ("tools/mod.rs", ""),
        ];
        assert_eq!(uses(&files), []);
    }

    #[test]
    fn a_file_says_what_it_is_for_in_its_first_sentence() {
        let text = "//! The `plan` of the work,\n//! step by step. And more.\n\nuse a;";
        assert_eq!(
            Rust.about(text).as_deref(),
            Some("The plan of the work, step by step")
        );
        assert_eq!(Rust.about("use a;"), None);
    }
}
