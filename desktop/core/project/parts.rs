//! What the parts of a project are. They are its top folders; but a folder
//! that only holds packages is opened into them, and so is one that has
//! more than half of the code, as `src` often does.

use std::collections::BTreeMap;

/// The folders that are the parts of a project with the files `sizes`
/// has, by path, with their lines, and with packages in the folders
/// `manifests`. The empty path is the files at the top.
pub fn folders(sizes: &BTreeMap<&str, usize>, manifests: &[String]) -> Vec<String> {
    let total: usize = sizes.values().sum();
    let mut folders = inside("", sizes);
    let packages = |folder: &str| {
        manifests
            .iter()
            .filter(|package| parent(package) == folder)
            .count()
    };
    let holders: Vec<String> = folders
        .keys()
        .filter(|folder| !folder.is_empty() && packages(folder) > 1)
        .cloned()
        .collect();
    for holder in holders {
        open(&holder, &mut folders, sizes);
    }
    while let Some(largest) = folders
        .iter()
        .max_by_key(|(_, lines)| **lines)
        .filter(|(folder, lines)| **lines * 2 > total && !folder.is_empty())
        .map(|(folder, _)| folder.clone())
    {
        if !open(&largest, &mut folders, sizes) {
            break;
        }
    }
    folders.into_keys().collect()
}

/// The folders `had`, and the top folders of the files `sizes` has that are
/// in none of those.
pub fn more_folders(mut had: Vec<String>, sizes: &BTreeMap<&str, usize>) -> Vec<String> {
    for path in sizes.keys() {
        let top = path.split_once('/').map_or("", |(top, _)| top);
        let known = had
            .iter()
            .any(|folder| !folder.is_empty() && path.starts_with(&format!("{folder}/")));
        if !known && !had.iter().any(|folder| folder == top) {
            had.push(top.to_string());
        }
    }
    had.sort();
    had
}

/// The part that the file at `path` is in: the closest folder around it.
pub fn folder<'a>(path: &str, folders: &'a [String]) -> &'a str {
    folders
        .iter()
        .filter(|folder| {
            folder.is_empty()
                || path
                    .strip_prefix(folder.as_str())
                    .is_some_and(|rest| rest.starts_with('/'))
        })
        .max_by_key(|folder| folder.len())
        .map_or("", String::as_str)
}

/// What a part is called: its folder's own name, with the folder it is in
/// where another part has the same.
pub fn name(folder: &str, folders: &[String]) -> String {
    let own = |folder: &str| folder.rsplit('/').next().unwrap_or_default().to_string();
    if folder.is_empty() {
        return "top".to_string();
    }
    let name = own(folder);
    if folders.iter().filter(|other| own(other) == name).count() > 1 && folder.contains('/') {
        return format!("{}/{name}", own(parent(folder)));
    }
    name
}

/// Replaces `folder` with the folders in it, and itself for the files
/// that are in none. Returns whether there were any.
fn open(
    folder: &str,
    folders: &mut BTreeMap<String, usize>,
    sizes: &BTreeMap<&str, usize>,
) -> bool {
    let inner = inside(folder, sizes);
    if inner.keys().all(|inner| inner == folder) {
        return false;
    }
    folders.remove(folder);
    folders.extend(inner);
    true
}

/// The folders in `folder`, with the lines of code in each, and `folder`
/// for the files in none of them.
fn inside(folder: &str, sizes: &BTreeMap<&str, usize>) -> BTreeMap<String, usize> {
    let mut found = BTreeMap::new();
    for (path, lines) in sizes {
        let rest = if folder.is_empty() {
            Some(*path)
        } else {
            path.strip_prefix(folder)
                .and_then(|rest| rest.strip_prefix('/'))
        };
        let Some(rest) = rest else { continue };
        let inner = match rest.split_once('/') {
            Some((first, _)) if folder.is_empty() => first.to_string(),
            Some((first, _)) => format!("{folder}/{first}"),
            None => folder.to_string(),
        };
        *found.entry(inner).or_insert(0) += lines;
    }
    found
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(parent, _)| parent)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folders_of(files: &[(&str, usize)], manifests: &[&str]) -> Vec<String> {
        let manifests: Vec<String> = manifests.iter().map(|m| m.to_string()).collect();
        folders(&files.iter().copied().collect(), &manifests)
    }

    #[test]
    fn the_parts_are_the_top_folders() {
        let files = [("ui/a.rs", 40), ("tools/b.rs", 40), ("lib.rs", 5)];
        assert_eq!(folders_of(&files, &[]), ["", "tools", "ui"]);
    }

    #[test]
    fn a_folder_with_most_of_the_code_is_opened() {
        let files = [
            ("src/ui/a.ts", 40),
            ("src/api/b.ts", 40),
            ("src/main.ts", 5),
            ("scripts/c.ts", 5),
        ];
        assert_eq!(
            folders_of(&files, &[]),
            ["scripts", "src", "src/api", "src/ui"]
        );
    }

    #[test]
    fn a_folder_of_packages_is_opened_however_small() {
        let files = [
            ("app/a.ts", 90),
            ("packages/x/a.ts", 5),
            ("packages/y/a.ts", 5),
        ];
        assert_eq!(
            folders_of(&files, &["packages/x", "packages/y"]),
            ["app", "packages/x", "packages/y"]
        );
    }

    #[test]
    fn a_file_is_in_the_closest_folder_around_it() {
        let folders = ["", "src", "src/ui"].map(str::to_string);
        assert_eq!(folder("src/ui/a.ts", &folders), "src/ui");
        assert_eq!(folder("src/uikit.ts", &folders), "src");
        assert_eq!(folder("a.ts", &folders), "");
    }

    #[test]
    fn parts_with_the_same_name_say_where_they_are() {
        let folders = ["apps/web", "packages/web", "tools"].map(str::to_string);
        assert_eq!(name("apps/web", &folders), "apps/web");
        assert_eq!(name("tools", &folders), "tools");
    }
}
