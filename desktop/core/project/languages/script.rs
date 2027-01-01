//! TypeScript and JavaScript: a file uses the files its imports name by
//! their place, from where it is or, after `@/` or `~/`, from the folder of
//! its package or the `src` in it.

use std::collections::{BTreeMap, BTreeSet};

use crate::project::languages::{Language, around, join};

pub struct Script;

const ENDINGS: &[&str] = &[
    "ts", "tsx", "js", "jsx", "mts", "cts", "mjs", "cjs", "vue", "svelte",
];

impl Language for Script {
    fn has(&self, path: &str) -> bool {
        path.rsplit_once('.')
            .is_some_and(|(_, ending)| ENDINGS.contains(&ending))
    }

    fn about(&self, _text: &str) -> Option<String> {
        None
    }

    fn uses(&self, files: &BTreeMap<&str, &str>) -> Vec<(String, String)> {
        let mut used = Vec::new();
        for (path, text) in files {
            let folder = path.rsplit_once('/').map_or("", |(folder, _)| folder);
            for name in names(text) {
                let found = if name.starts_with('.') {
                    join(folder, &name).and_then(|base| file(files, &base))
                } else if let Some(rest) =
                    name.strip_prefix("@/").or_else(|| name.strip_prefix("~/"))
                {
                    around(folder).find_map(|top| {
                        ["", "src"]
                            .iter()
                            .find_map(|inner| file(files, &join(&join(top, inner)?, rest)?))
                    })
                } else {
                    None
                };
                if let Some(found) = found {
                    used.push((path.to_string(), found));
                }
            }
        }
        used
    }
}

/// The file that an import of `base` is of.
fn file(files: &BTreeMap<&str, &str>, base: &str) -> Option<String> {
    if files.contains_key(base) {
        return Some(base.to_string());
    }
    // TypeScript is imported by the name of the JavaScript it becomes.
    for (js, ts) in [(".mjs", ".mts"), (".cjs", ".cts")] {
        if let Some(stem) = base.strip_suffix(js) {
            let path = format!("{stem}{ts}");
            return files.contains_key(path.as_str()).then_some(path);
        }
    }
    let bare = [".js", ".jsx"]
        .iter()
        .find_map(|ending| base.strip_suffix(ending))
        .unwrap_or(base);
    [bare.to_string(), join(base, "index")?]
        .iter()
        .flat_map(|base| ENDINGS.iter().map(move |ending| format!("{base}.{ending}")))
        .find(|path| files.contains_key(path.as_str()))
}

/// What `text` imports, as it is written there.
fn names(text: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for line in text.lines() {
        let line = line.trim_start();
        if line.starts_with("//") || line.starts_with('*') {
            continue;
        }
        for word in ["from", "import", "require"] {
            for (at, _) in line.match_indices(word) {
                let before = line[..at].chars().next_back();
                if before.is_some_and(|c| c.is_alphanumeric() || "_$.'\"`".contains(c)) {
                    continue;
                }
                let rest = line[at + word.len()..].trim_start();
                let rest = rest.strip_prefix('(').unwrap_or(rest).trim_start();
                let Some(quote) = rest.chars().next().filter(|c| "'\"`".contains(*c)) else {
                    continue;
                };
                if let Some((name, _)) = rest[1..].split_once(quote) {
                    found.insert(name.to_string());
                }
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_are_found_by_place_and_from_the_package() {
        let files = [
            (
                "web/src/app/page.tsx",
                "import {\n  a,\n} from './parts';\nimport x from \"../lib/x.js\";\n\
                 import { b } from '@/lib/b';\nconst c = await import('./c');\n\
                 // import z from './z'\nimport React from 'react';",
            ),
            ("web/src/app/parts/index.ts", "export * from '../c'"),
            ("web/src/app/c.ts", ""),
            ("web/src/app/z.ts", ""),
            ("web/src/lib/x.ts", ""),
            ("web/src/lib/b.ts", ""),
        ];
        let uses: BTreeSet<_> = Script
            .uses(&files.into_iter().collect())
            .into_iter()
            .collect();
        let page = |to: &str| ("web/src/app/page.tsx".to_string(), to.to_string());
        let expected = [
            page("web/src/app/c.ts"),
            page("web/src/app/parts/index.ts"),
            page("web/src/lib/b.ts"),
            page("web/src/lib/x.ts"),
            (
                "web/src/app/parts/index.ts".to_string(),
                "web/src/app/c.ts".to_string(),
            ),
        ];
        assert_eq!(uses, expected.into_iter().collect());
    }
}
