//! Project skills: instructions for a kind of task, one per directory under
//! `.agents/skills/`, each a `SKILL.md` file with YAML-like frontmatter
//! (`description` and optional `name`) between `---` lines.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

/// Where project skills live, relative to the working directory.
pub const DIR: &str = ".agents/skills";

/// The file a skill is.
pub const FILE: &str = "SKILL.md";

/// Most sibling files of a skill's directory listed when it is loaded.
const MAX_FILES: usize = 20;

/// A skill: its name, what it is for, and the directory its `SKILL.md` is in.
#[derive(Clone, Debug, PartialEq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub dir: PathBuf,
}

/// The skills found under `.agents/skills/`, and any `SKILL.md` files
/// skipped with why.
#[derive(Debug, Default)]
pub struct Found {
    pub skills: Vec<Skill>,
    pub skipped: Vec<(PathBuf, String)>,
}

/// Finds the skills under `dir/.agents/skills/`, sorted by directory name.
/// Hidden entries are ignored; unreadable, invalid, or duplicate-named
/// `SKILL.md` files are recorded in `skipped`.
pub fn find(dir: &Path) -> Found {
    let mut found = Found::default();
    let Ok(entries) = fs::read_dir(dir.join(DIR)) else {
        return found;
    };
    let mut entries: Vec<_> = entries
        .filter_map(Result::ok)
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path().join(FILE);
        if !path.is_file() {
            continue;
        }
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                found.skipped.push((path, format!("cannot read: {error}")));
                continue;
            }
        };
        match parse(&text, &entry.path()) {
            Ok(skill) => match found.skills.iter().find(|s| s.name == skill.name) {
                Some(first) => found.skipped.push((
                    path,
                    format!("duplicate of {}", first.dir.join(FILE).display()),
                )),
                None => found.skills.push(skill),
            },
            Err(error) => found.skipped.push((path, error)),
        }
    }
    found
}

/// Parses a `SKILL.md` in `dir`, returning the skill or what is wrong with
/// its frontmatter. The name defaults to the directory's name when absent
/// or empty.
pub fn parse(text: &str, dir: &Path) -> Result<Skill, String> {
    let Some((frontmatter, _)) = split(text) else {
        return Err("no frontmatter".to_string());
    };
    let mut values: HashMap<String, (String, bool)> = HashMap::new();
    let mut last: Option<String> = None;
    for line in frontmatter.lines() {
        if line.starts_with([' ', '\t']) {
            if let Some(key) = &last {
                let continued = collapse(line);
                if !continued.is_empty() {
                    let (value, _) = values.get_mut(key).unwrap();
                    if !value.is_empty() {
                        value.push(' ');
                    }
                    value.push_str(&continued);
                }
            }
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        let raw = collapse(rest);
        let value = if matches!(raw.as_str(), ">" | ">-" | ">+" | "|" | "|-" | "|+") {
            (String::new(), true)
        } else {
            (raw, false)
        };
        last = Some(key.to_string());
        values.insert(key.to_string(), value);
    }
    let get = |key: &str| {
        values
            .get(key)
            .map(|(value, block)| {
                if *block {
                    value.clone()
                } else {
                    unquote(value)
                }
            })
            .filter(|value| !value.is_empty())
    };
    let description = get("description").ok_or_else(|| "no description".to_string())?;
    let name =
        get("name").unwrap_or_else(|| dir.file_name().unwrap_or_default().to_string_lossy().into());
    if name.len() > 64 {
        return Err(format!("name \"{name}\" is longer than 64 characters"));
    }
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(format!(
            "name \"{name}\" is not lowercase letters, digits and dashes"
        ));
    }
    Ok(Skill {
        name,
        description,
        dir: dir.to_path_buf(),
    })
}

/// Loads the skill `name` from `skills`, appending `arguments` after a
/// blank line when non-empty.
pub fn invoke(skills: &[Skill], name: &str, arguments: &str) -> Result<String, String> {
    let skill = skills
        .iter()
        .find(|skill| skill.name == name)
        .ok_or_else(|| format!("no skill called '{name}'"))?;
    let mut message = load(skill)?;
    if !arguments.is_empty() {
        message.push_str(&format!("\n\n{arguments}"));
    }
    Ok(message)
}

/// Loads `skill`'s instructions: its `SKILL.md` body wrapped with the
/// skill's name and directory, plus the sibling files beside `SKILL.md`.
pub fn load(skill: &Skill) -> Result<String, String> {
    let path = skill.dir.join(FILE);
    let text =
        fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let body = split(&text).map_or(text.as_str(), |(_, body)| body).trim();
    let mut files: Vec<String> = fs::read_dir(&skill.dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name != FILE && !name.starts_with('.'))
        .collect();
    files.sort();
    for name in &mut files {
        if skill.dir.join(&*name).is_dir() {
            name.push('/');
        }
    }
    let listing = if files.is_empty() {
        "No other files are there.".to_string()
    } else if files.len() > MAX_FILES {
        format!(
            "Files there besides {FILE}: {} and {} more",
            files[..MAX_FILES].join(", "),
            files.len() - MAX_FILES
        )
    } else {
        format!("Files there besides {FILE}: {}", files.join(", "))
    };
    let dir = skill.dir.display().to_string();
    Ok(format!(
        "<skill name=\"{}\" directory=\"{}\">\n{body}\n</skill>\n\nPaths in these instructions are relative to {dir}. {listing}",
        skill.name,
        escape(&dir)
    ))
}

/// Splits `text` into frontmatter and body at `---` delimiter lines.
fn split(text: &str) -> Option<(&str, &str)> {
    let mut lines = text.split_inclusive('\n');
    let first = lines.next()?;
    if first.trim() != "---" {
        return None;
    }
    let start = first.len();
    let mut end = start;
    for line in lines {
        if line.trim() == "---" {
            return Some((&text[start..end], &text[end + line.len()..]));
        }
        end += line.len();
    }
    None
}

/// Collapses runs of whitespace in `value` to single spaces.
fn collapse(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Strips matching surrounding `"` or `'` quotes and unescapes inside them.
fn unquote(value: &str) -> String {
    let Some(quote) = value.chars().next().filter(|&c| c == '"' || c == '\'') else {
        return value.to_string();
    };
    if value.len() < 2 || !value.ends_with(quote) {
        return value.to_string();
    }
    let inner = &value[1..value.len() - 1];
    if quote == '\'' {
        return inner.replace("''", "'");
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\'
            && let Some(next @ ('"' | '\\')) = chars.clone().next()
        {
            out.push(next);
            chars.next();
        } else {
            out.push(c);
        }
    }
    out
}

/// Escapes `text` for use in an XML attribute value.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use super::{FILE, Skill, find, invoke, load, parse};

    #[test]
    fn parses_frontmatter_and_rejects_invalid() {
        let skill = parse(
            "---\n# comment: ignored\nname: make-pull\ndescription: >-\n  Open a pull\n  request.\n---\nRun ./tools/make-pull.\n",
            Path::new("x/make-pull"),
        )
        .unwrap();
        assert_eq!(skill.name, "make-pull");
        assert_eq!(skill.description, "Open a pull request.");

        // Missing or empty name falls back to the directory name.
        for header in [
            "---\ndescription: \"Use \\\"quotes\\\"\"\n---\n",
            "---\nname: \"\"\ndescription: 'It''s fine.'\n---\n",
        ] {
            let skill = parse(header, Path::new("x/fallback-1")).unwrap();
            assert_eq!(skill.name, "fallback-1");
        }

        // Literal block keeps quotes intact.
        let literal = parse(
            "---\nname: lit\ndescription: |\n  \"Quoted.\"\n---\n",
            Path::new("x/lit"),
        )
        .unwrap();
        assert_eq!(literal.description, "\"Quoted.\"");

        assert_eq!(
            parse("no fences\n", Path::new("x/a")).unwrap_err(),
            "no frontmatter"
        );
        assert_eq!(
            parse("---\nname: a\n---\n", Path::new("x/a")).unwrap_err(),
            "no description"
        );
        assert!(
            parse(
                "---\nname: Bad Name\ndescription: x\n---\n",
                Path::new("x/a")
            )
            .is_err()
        );
        assert!(
            parse(
                &format!("---\nname: {}\ndescription: x\n---\n", "a".repeat(65)),
                Path::new("x/a")
            )
            .is_err()
        );
    }

    #[test]
    fn finds_skills_under_agents_dir() {
        let dir = std::env::temp_dir().join(format!("dwim-skills-find-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        for sub in [
            ".agents/skills/make-pull",
            ".agents/skills/dup",
            ".agents/skills/bad",
            ".agents/skills/.hidden",
            ".claude/skills/ignored",
        ] {
            fs::create_dir_all(dir.join(sub)).unwrap();
        }
        fs::write(
            dir.join(".agents/skills/make-pull/SKILL.md"),
            "---\nname: make-pull\ndescription: Make a PR.\n---\nBody.\n",
        )
        .unwrap();
        fs::write(
            dir.join(".agents/skills/dup/SKILL.md"),
            "---\nname: make-pull\ndescription: Duplicate.\n---\nBody.\n",
        )
        .unwrap();
        fs::write(
            dir.join(".agents/skills/bad/SKILL.md"),
            "---\nname: bad\n---\n",
        )
        .unwrap();
        fs::write(
            dir.join(".agents/skills/.hidden/SKILL.md"),
            "---\nname: hidden\ndescription: Hidden.\n---\n",
        )
        .unwrap();
        fs::write(
            dir.join(".claude/skills/ignored/SKILL.md"),
            "---\nname: ignored\ndescription: Ignored.\n---\n",
        )
        .unwrap();

        let found = find(&dir);
        assert_eq!(
            found.skills,
            vec![Skill {
                name: "make-pull".into(),
                description: "Duplicate.".into(), // "dup" sorts before "make-pull"
                dir: dir.join(".agents/skills/dup"),
            }]
        );
        assert_eq!(found.skipped.len(), 2);
        assert_eq!(found.skipped[0].0, dir.join(".agents/skills/bad/SKILL.md"));
        assert_eq!(
            found.skipped[1].0,
            dir.join(".agents/skills/make-pull/SKILL.md")
        );
        assert!(found.skipped[1].1.starts_with("duplicate of "));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn loads_and_invokes_skill() {
        let dir = std::env::temp_dir().join(format!("dwim-skills-load-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        let skill_dir = dir.join("a & \"b\"");
        fs::create_dir_all(skill_dir.join("scripts")).unwrap();
        fs::write(
            skill_dir.join(FILE),
            "---\nname: demo\ndescription: Demo.\n---\nDo the thing.\n",
        )
        .unwrap();
        fs::write(skill_dir.join("notes.txt"), "").unwrap();

        let skill = Skill {
            name: "demo".into(),
            description: "Demo.".into(),
            dir: skill_dir.clone(),
        };
        let loaded = load(&skill).unwrap();
        assert!(loaded.contains("a &amp; &quot;b&quot;\">\nDo the thing.\n</skill>"));
        assert!(loaded.ends_with(&format!(
            "Paths in these instructions are relative to {}. Files there besides {FILE}: notes.txt, scripts/",
            skill_dir.display()
        )));

        let with_args = invoke(std::slice::from_ref(&skill), "demo", "now").unwrap();
        assert!(with_args.ends_with("\n\nnow"));
        assert_eq!(
            invoke(&[skill], "missing", "").unwrap_err(),
            "no skill called 'missing'"
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
