//! Python: a file uses the modules it imports that are in the project,
//! looked for from where it is and then from each folder around it.

use std::collections::{BTreeMap, BTreeSet};

use crate::project::languages::{Language, around, join};

pub struct Python;

impl Language for Python {
    fn has(&self, path: &str) -> bool {
        path.ends_with(".py")
    }

    fn about(&self, _text: &str) -> Option<String> {
        None
    }

    fn uses(&self, files: &BTreeMap<&str, &str>) -> Vec<(String, String)> {
        let mut used = Vec::new();
        for (path, text) in files {
            let folder = path.rsplit_once('/').map_or("", |(folder, _)| folder);
            for (module, name) in imports(text) {
                let up = module.chars().take_while(|c| *c == '.').count();
                let place = module[up..].replace('.', "/");
                let find = |top: &str| {
                    let base = join(top, &place)?;
                    // What is imported from a package may be a module of it.
                    name.as_ref()
                        .and_then(|name| file(files, &join(&base, name)?))
                        .or_else(|| file(files, &base))
                };
                let found = if up > 0 {
                    around(folder).nth(up - 1).and_then(find)
                } else {
                    around(folder).find_map(|top| find(top).or_else(|| find(&join(top, "src")?)))
                };
                if let Some(found) = found {
                    used.push((path.to_string(), found));
                }
            }
        }
        used
    }
}

/// The file of the module at `base`.
fn file(files: &BTreeMap<&str, &str>, base: &str) -> Option<String> {
    if base.is_empty() {
        return None;
    }
    [format!("{base}.py"), format!("{base}/__init__.py")]
        .into_iter()
        .find(|path| files.contains_key(path.as_str()))
}

/// The modules `text` imports, each with a name that is taken from it, if
/// one is.
fn imports(text: &str) -> BTreeSet<(String, Option<String>)> {
    let mut found = BTreeSet::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let bare = |line: &str| {
            line.split('#')
                .next()
                .unwrap_or_default()
                .trim()
                .to_string()
        };
        let first = |item: &str| item.split_whitespace().next().map(str::to_string);
        let mut line = bare(line);
        if let Some(rest) = line.strip_prefix("import ") {
            found.extend(
                rest.split(',')
                    .filter_map(first)
                    .map(|module| (module, None)),
            );
            continue;
        }
        if !line.starts_with("from ") || !line.contains(" import") {
            continue;
        }
        while line.contains('(') && !line.contains(')') {
            let Some(next) = lines.next() else { break };
            line = format!("{line} {}", bare(next));
        }
        let Some((module, names)) = line["from ".len()..].split_once(" import") else {
            continue;
        };
        for name in names.split([',', '(', ')']).filter_map(first) {
            found.insert((module.trim().to_string(), Some(name)));
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_are_found_from_the_file_and_the_folders_around_it() {
        let files = [
            (
                "app/web/views.py",
                "import json\nimport app.models as m\nfrom . import forms\n\
                 from ..tools import (\n    clean,  # one\n    Broom,\n)\nfrom helper import x",
            ),
            ("app/web/forms.py", ""),
            ("app/web/helper.py", ""),
            ("app/models/__init__.py", ""),
            ("app/tools/__init__.py", ""),
            ("app/tools/clean.py", ""),
        ];
        let uses: BTreeSet<String> = Python
            .uses(&files.into_iter().collect())
            .into_iter()
            .map(|(_, to)| to)
            .collect();
        let expected = [
            "app/models/__init__.py",
            "app/tools/__init__.py",
            "app/tools/clean.py",
            "app/web/forms.py",
            "app/web/helper.py",
        ];
        assert_eq!(uses, expected.map(str::to_string).into_iter().collect());
    }
}
