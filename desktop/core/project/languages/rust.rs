//! Rust: a file uses the modules its `crate::` paths name, and, in a
//! project with a library, those of the library's own name.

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
        let roots: Vec<&str> = files
            .keys()
            .filter_map(|path| {
                path.strip_suffix("lib.rs")
                    .or_else(|| path.strip_suffix("main.rs"))
            })
            .filter(|root| root.is_empty() || root.ends_with('/'))
            .collect();
        let library = files
            .keys()
            .filter_map(|path| path.strip_suffix("lib.rs"))
            .find(|root| root.is_empty() || *root == "src/");
        let mut used = Vec::new();
        for (path, text) in files {
            let root = roots
                .iter()
                .filter(|root| path.starts_with(**root))
                .max_by_key(|root| root.len());
            // The library calls its own modules by `crate`; what is beside
            // it, such as a command or an example, by the library's name.
            let beside = root.copied() != library
                || ["examples/", "tests/", "benches/"]
                    .iter()
                    .any(|folder| path.starts_with(folder));
            for (first, module) in modules(text) {
                let root = match first.as_str() {
                    "crate" => root.copied(),
                    "std" | "core" | "alloc" | "self" | "super" => None,
                    _ if beside => library,
                    _ => None,
                };
                let Some(root) = root else { continue };
                let folder = format!("{root}{module}");
                let inside = format!("{folder}/");
                let file = format!("{folder}.rs");
                if files.contains_key(file.as_str()) {
                    used.push((path.to_string(), file));
                } else if let Some((there, _)) = files
                    .range(inside.as_str()..)
                    .next()
                    .filter(|(there, _)| there.starts_with(&inside))
                {
                    used.push((path.to_string(), there.to_string()));
                }
            }
        }
        used
    }
}

/// The first two names of each path in `text`: a crate, if the path is
/// from one, and a module of it. What tests and comments say is left out.
fn modules(text: &str) -> BTreeSet<(String, String)> {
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
    let is_name = |c: char| c.is_alphanumeric() || c == '_';
    // Where the last group ends: paths in it do not start there.
    let mut grouped = 0;
    for (at, _) in code.match_indices("::") {
        if at < grouped {
            continue;
        }
        let start = code[..at].rfind(|c| !is_name(c)).map_or(0, |i| {
            i + code[i..].chars().next().map_or(1, char::len_utf8)
        });
        let first = &code[start..at];
        if first.is_empty() || code[..start].ends_with("::") {
            continue;
        }
        let rest = code[at + 2..].trim_start();
        let Some(group) = rest.strip_prefix('{') else {
            let end = rest.find(|c| !is_name(c)).unwrap_or(rest.len());
            if end > 0 {
                found.insert((first.to_string(), rest[..end].to_string()));
            }
            continue;
        };
        // The names a group starts its paths with, at its own depth.
        let mut depth = 0;
        let mut name = String::new();
        let mut starts = true;
        grouped = code.len() - group.len();
        for c in group.chars() {
            grouped += c.len_utf8();
            if is_name(c) && depth == 0 && starts {
                name.push(c);
                continue;
            }
            if !name.is_empty() {
                found.insert((first.to_string(), std::mem::take(&mut name)));
                starts = false;
            }
            match c {
                '{' => depth += 1,
                '}' if depth == 0 => break,
                '}' => depth -= 1,
                ',' if depth == 0 => starts = true,
                _ => {}
            }
        }
    }
    found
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
