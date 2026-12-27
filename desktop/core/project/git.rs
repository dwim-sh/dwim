//! What is asked of git, which is only ever read from: a project looked at
//! is left as it was.

use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
};

use crate::{
    folder::Folder,
    project::{Change, Result, languages},
};

/// A project, as git sees it.
pub struct Git {
    root: PathBuf,
    /// The git directory that knows the project, where that is not its own.
    ledger: Option<PathBuf>,
    /// Whether the project is in git. One that is not has files, and
    /// nothing they were before.
    has_history: bool,
}

impl Git {
    /// The project `dir` is in, or `dir` itself if that is not in git.
    pub fn open(dir: &Path) -> Result<Self> {
        if let Some(folder) = Folder::open(dir)? {
            return Ok(Self {
                root: folder.dir().to_path_buf(),
                ledger: Some(folder.git().to_path_buf()),
                has_history: false,
            });
        }
        let mut git = Self {
            root: dir.to_path_buf(),
            ledger: None,
            has_history: true,
        };
        let root = git.run(&["rev-parse", "--show-toplevel"])?;
        git.root = PathBuf::from(root.trim_end_matches('\n'));
        Ok(git)
    }

    /// The project with its top at `root`, as the git directory `ledger`
    /// knows it. The git directory in the project is not looked at.
    pub fn with_ledger(root: &Path, ledger: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            ledger: Some(ledger.to_path_buf()),
            has_history: true,
        }
    }

    /// Whether there is anything to compare the files with.
    pub fn has_history(&self) -> bool {
        self.has_history
    }

    /// The project's directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The paths of the project's files: the ones git has, and the new
    /// ones it is not told to ignore.
    pub fn files(&self) -> Result<Vec<String>> {
        let listed = self.run(&[
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--deduplicate",
        ])?;
        Ok(paths(&listed))
    }

    /// The folders with a file that declares a package.
    pub fn manifests(&self) -> Result<Vec<String>> {
        const MANIFESTS: [&str; 4] = ["package.json", "Cargo.toml", "pyproject.toml", "go.mod"];
        Ok(self
            .files()?
            .iter()
            .filter_map(|path| path.rsplit_once('/'))
            .filter(|(_, name)| MANIFESTS.contains(name))
            .map(|(folder, _)| folder.to_string())
            .collect())
    }

    /// What changed in each of `files` since the commit `since`. A file
    /// that moved is the one it was, and a new one is all added.
    pub fn changes(
        &self,
        since: &str,
        files: &BTreeMap<String, String>,
    ) -> Result<BTreeMap<String, Change>> {
        if !self.has_history {
            return Ok(BTreeMap::new());
        }
        let listed = self.run(&["diff", "--numstat", "-z", "-M", since, "--"])?;
        let mut changes = BTreeMap::new();
        let mut fields = listed.split('\0');
        while let Some(field) = fields.next() {
            let mut columns = field.splitn(3, '\t');
            let (Some(added), Some(removed), Some(path)) =
                (columns.next(), columns.next(), columns.next())
            else {
                continue;
            };
            // A file that moved has its two paths in fields of their own.
            let path = if path.is_empty() {
                fields.next();
                fields.next().unwrap_or_default()
            } else {
                path
            };
            let count = |text: &str| text.parse().unwrap_or(0);
            changes.insert(
                path.to_string(),
                Change {
                    added: count(added),
                    removed: count(removed),
                },
            );
        }
        for path in paths(&self.run(&["ls-files", "-z", "--others", "--exclude-standard"])?) {
            let added = match files.get(&path) {
                Some(text) => text.lines().count(),
                None => self.lines(&path),
            };
            changes.insert(path, Change { added, removed: 0 });
        }
        Ok(changes)
    }

    /// The file at `path` with what changed in it since the commit `since`:
    /// each line after a `+`, a `-` or a space. Nothing if git sees no
    /// change in it.
    pub fn diff(&self, since: &str, path: &str) -> Result<Option<String>> {
        if !self.has_history {
            return Ok(None);
        }
        let whole = format!("-U{}", u32::MAX / 4);
        let args = ["diff", "--no-color", "--no-ext-diff", "--no-textconv"];
        let mut args = args.to_vec();
        args.extend([whole.as_str(), since, "--", path]);
        let text = self.run(&args)?;
        // The lines come after a line on where they are in the file.
        Ok(text
            .split_once("\n@@")
            .and_then(|(_, rest)| rest.split_once('\n'))
            .map(|(_, lines)| lines.to_string()))
    }

    /// Whether the file at `path` is not a new one.
    pub fn has(&self, path: &str) -> Result<bool> {
        Ok(!self.has_history || !self.run(&["ls-files", "-z", "--", path])?.is_empty())
    }

    /// The files of the commit `at` whose paths are `wanted`.
    pub fn read(&self, at: &str, wanted: fn(&str) -> bool) -> Result<BTreeMap<String, String>> {
        let listed = self.run(&["ls-tree", "-r", "-z", "--name-only", at])?;
        let wanted: Vec<String> = paths(&listed)
            .into_iter()
            .filter(|path| wanted(path) && languages::is_code(path))
            .collect();
        let mut child = self
            .command(&["cat-file", "--batch"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut asked = child.stdin.take().ok_or("git takes no input")?;
        let mut answers = BufReader::new(child.stdout.take().ok_or("git gives no output")?);
        // Asked for on a thread of its own: git stops reading while what it
        // has written waits to be read.
        let lines: String = wanted.iter().map(|path| format!("{at}:{path}\n")).collect();
        let asking = thread::spawn(move || asked.write_all(lines.as_bytes()));
        let mut files = BTreeMap::new();
        for path in wanted {
            let mut header = String::new();
            answers.read_line(&mut header)?;
            let Some(size) = header
                .rsplit(' ')
                .next()
                .and_then(|n| n.trim().parse().ok())
            else {
                continue;
            };
            let mut bytes = vec![0; size];
            answers.read_exact(&mut bytes)?;
            answers.read_exact(&mut [0])?;
            files.insert(path, String::from_utf8_lossy(&bytes).into_owned());
        }
        asking.join().map_err(|_| "asking git failed")??;
        child.wait()?;
        Ok(files)
    }

    /// The lines of the file at `path`, or none if it is no text, or more
    /// than anyone wrote.
    fn lines(&self, path: &str) -> usize {
        const MOST: u64 = 1 << 20;
        let path = self.root.join(path);
        if !fs::symlink_metadata(&path).is_ok_and(|found| found.is_file() && found.len() < MOST) {
            return 0;
        }
        fs::read(path)
            .ok()
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .map_or(0, |text| text.lines().count())
    }

    fn run(&self, args: &[&str]) -> Result<String> {
        let output = self.command(args).output()?;
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).trim().into());
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }

    /// Git, kept from writing what it learned of the files to its index.
    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new("git");
        if let Some(ledger) = &self.ledger {
            command
                .env("GIT_DIR", ledger)
                .env("GIT_WORK_TREE", &self.root);
            if !self.has_history {
                // There is no such file: what was recorded for copies is
                // not what the folder has now.
                command.env("GIT_INDEX_FILE", ledger.join("no-index"));
            }
        }
        command
            .args(["--no-optional-locks", "--literal-pathspecs"])
            .arg("-C")
            .arg(&self.root)
            .args(args);
        command
    }
}

/// The paths git lists with a zero byte after each.
fn paths(listed: &str) -> Vec<String> {
    listed
        .split('\0')
        .filter(|path| !path.is_empty())
        .map(str::to_string)
        .collect()
}
