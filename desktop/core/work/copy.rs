//! The copy of a project that a work is done in, and taking what was done
//! there back to the project.
//!
//! The copy shares its blocks with the project until one of the two is
//! written, so it is made at once and has all the project has: what is not
//! committed, and what was built. What changed in it is told by a git
//! directory of our own beside it, the ledger, which the agent cannot
//! write. The git directory in the copy is the agent's, and git is never
//! run on it from here: its configuration can name programs for git to
//! run, which would run outside the agent's confines.

use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs,
    io::Write,
    os::unix::{
        ffi::OsStrExt,
        fs::{PermissionsExt, symlink},
    },
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
};

use dwim::sys::process;

use crate::{folder::Folder, sys, work::Result};

/// A copy of a project, in a directory with what is kept about it.
pub struct Copy {
    /// The project.
    project: PathBuf,
    /// The directory that has the copy, and all that belongs to it.
    home: PathBuf,
    /// The project as the copy last had it, before anything was done in
    /// the copy: a tree in the ledger.
    base: String,
}

/// What came of taking the changes back.
#[derive(Debug, PartialEq)]
pub enum Landed {
    /// The project has them, in this many files.
    Files(usize),
    /// Nothing was written: these files were changed in the project too
    /// since the copy had them, in the same places.
    Refused(Vec<String>),
}

/// A file as git has it: its mode, and the name of what it holds.
type Entry = (String, String);

/// What a file of the project is to be.
enum Becomes {
    Nothing,
    Link(PathBuf),
    /// Its bytes, and whether it can be run.
    File(Vec<u8>, bool),
}

/// What the names of copies that are being deleted start with.
pub const GONE: &str = ".gone-";

/// The mode git gives a file that is not there.
const NONE: &str = "000000";
const LINK: &str = "120000";
const RUNS: &str = "100755";
const FOLDER: &str = "160000";

impl Copy {
    /// Copies `project`, the top of a git project or a folder in none, into
    /// `home`, which is made for it.
    pub fn make(project: &Path, home: &Path) -> Result<Self> {
        let project = project.canonicalize()?;
        fs::create_dir_all(home.join("copy"))?;
        fs::create_dir_all(home.join("tmp"))?;
        fs::set_permissions(home, fs::Permissions::from_mode(0o700))?;
        let mut copy = Self {
            project,
            home: home.canonicalize()?,
            base: String::new(),
        };
        match Folder::open(&copy.project)? {
            Some(folder) => copy.copy_folder(&folder)?,
            None => {
                sys::clone_dir(&copy.project, &copy.dir())?;
                copy.own_git()?;
                copy.open_ledger()?;
            }
        }
        copy.base = copy.record(&copy.dir(), "index")?;
        Ok(copy)
    }

    /// The copy of `project` that was made in `home` when the project was
    /// `base`.
    pub fn again(project: &Path, home: &Path, base: &str) -> Self {
        Self {
            project: project.to_path_buf(),
            home: home.to_path_buf(),
            base: base.to_string(),
        }
    }

    /// Where the copy is. It is called what the project is.
    pub fn dir(&self) -> PathBuf {
        let name = self.project.file_name().unwrap_or("project".as_ref());
        self.home.join("copy").join(name)
    }

    /// Where the agent can keep what is not part of the project.
    pub fn tmp(&self) -> PathBuf {
        self.home.join("tmp")
    }

    pub fn project(&self) -> &Path {
        &self.project
    }

    pub fn home(&self) -> &Path {
        &self.home
    }

    /// The git directory that knows what the project was.
    pub fn ledger(&self) -> PathBuf {
        self.home.join("ledger")
    }

    /// The project as the copy last had it, as the ledger names it.
    pub fn base(&self) -> &str {
        &self.base
    }

    /// Takes what changed in the copy back to the project: all of it, or
    /// nothing. A file that also changed in the project since is merged,
    /// unless both changed the same lines. What the project has staged
    /// stays as it is.
    pub fn land(&self) -> Result<Landed> {
        fs::copy(self.ledger().join("index"), self.ledger().join("after"))?;
        let after = self.record(&self.dir(), "after")?;
        let changed = self.changed(&self.base, &after)?;
        let now = self.entries(changed.iter().map(|(path, ..)| path.as_str()))?;

        let mut refused = Vec::new();
        let mut plan: Vec<(&str, Becomes)> = Vec::new();
        for (path, before, after) in &changed {
            let now = &now[path];
            if now == after || [before, after].iter().any(|entry| entry.0 == FOLDER) {
                continue;
            }
            if now == before {
                plan.push((path, read(&self.dir().join(path), &after.0)?));
            } else if let Some(merged) = self.merged(path, [before, now, after])? {
                plan.push((path, merged));
            } else {
                refused.push(path.clone());
            }
        }
        if !refused.is_empty() {
            return Ok(Landed::Refused(refused));
        }
        // What goes, goes first: a folder may come where a file was.
        plan.sort_by_key(|(_, becomes)| !matches!(becomes, Becomes::Nothing));
        write(&self.project, &plan)?;
        Ok(Landed::Files(plan.len()))
    }

    /// Makes the copy what the project is now, once the project has all
    /// that was done in the copy, and returns the files that differed. If
    /// one cannot be written, the copy goes on as it was.
    pub fn catch_up(&mut self) -> Result<Vec<String>> {
        for index in ["now", "after"] {
            fs::copy(self.ledger().join("index"), self.ledger().join(index))?;
        }
        let now = self.record(&self.project, "now")?;
        let after = self.record(&self.dir(), "after")?;
        let mut plan: Vec<(&str, Becomes)> = Vec::new();
        let changed = self.changed(&after, &now)?;
        for (path, had, has) in &changed {
            if had.0 == FOLDER || has.0 == FOLDER {
                continue;
            }
            plan.push((path, read(&self.project.join(path), &has.0)?));
        }
        plan.sort_by_key(|(_, becomes)| !matches!(becomes, Becomes::Nothing));
        let files = match write(&self.dir(), &plan) {
            Ok(()) => plan.iter().map(|(path, _)| path.to_string()).collect(),
            Err(_) => Vec::new(),
        };
        self.base = self.record(&self.dir(), "index")?;
        Ok(files)
    }

    /// Whether the project still is as it was when it was copied.
    pub fn is_current(&self) -> Result<bool> {
        fs::copy(self.ledger().join("index"), self.ledger().join("now"))?;
        Ok(self.record(&self.project, "now")? == self.base)
    }

    /// Does away with the copy and all that is kept about it. It is out of
    /// the way at once. Deleting it can take half a minute, and is left to
    /// a process that goes on when this one ends.
    pub fn remove(&self) -> Result<()> {
        let name = self.home.file_name().unwrap_or_default();
        let mut gone = OsString::from(GONE);
        gone.push(name);
        let gone = self.home.with_file_name(gone);
        fs::rename(&self.home, &gone)?;
        delete(&gone)
    }

    /// Copies a folder that is not in git, and makes the ledger from what
    /// is recorded of it. The folders at its top that are hidden and passed
    /// over can have a million files, so the copy has links to them: the
    /// agent can read what is there, and cannot write it.
    fn copy_folder(&self, folder: &Folder) -> Result<()> {
        let recorded = folder.record()?;
        let mut passed_over = fs::read(folder.git().join("info/exclude"))?;
        fs::create_dir(self.dir())?;
        for entry in fs::read_dir(&self.project)? {
            let entry = entry?;
            let (name, kind) = (entry.file_name(), entry.file_type()?);
            let to = self.dir().join(&name);
            let hidden = name.as_bytes().starts_with(b".");
            if kind.is_symlink() {
                symlink(fs::read_link(entry.path())?, to)?;
            } else if kind.is_dir() && hidden && folder.passes_over(&name)? {
                symlink(entry.path(), to)?;
                // A rule for a folder is not one for a link.
                passed_over.push(b'/');
                for &byte in name.as_bytes() {
                    if b"*?[\\ ".contains(&byte) {
                        passed_over.push(b'\\');
                    }
                    passed_over.push(byte);
                }
                passed_over.push(b'\n');
            } else if kind.is_dir() || kind.is_file() {
                sys::clone_dir(&entry.path(), &to)?;
            }
        }

        let ledger = self.ledger();
        run(Command::new("git")
            .args(["init", "-q", "--bare", "--template="])
            .arg(&ledger))?;
        // A file of the copy is another one on the disk, but has the time
        // and size of the one that was recorded, and is not read again.
        for (key, value) in [("core.checkStat", "minimal"), ("core.trustctime", "false")] {
            run(self.git(&self.dir(), "index").args(["config", key, value]))?;
        }
        fs::create_dir_all(ledger.join("info"))?;
        fs::write(ledger.join("info/exclude"), passed_over)?;
        let mut objects = folder
            .git()
            .join("objects")
            .into_os_string()
            .into_encoded_bytes();
        objects.push(b'\n');
        fs::write(ledger.join("objects/info/alternates"), objects)?;
        fs::copy(recorded, ledger.join("index"))?;
        Ok(())
    }

    /// Gives the copy a git directory that is only its own. A worktree's
    /// git is in another project's, which the agent could not write; and
    /// what is pushed from a copy would be out before anyone kept it.
    fn own_git(&self) -> Result<()> {
        let git = self.dir().join(".git");
        if git.is_file() {
            let shared = self.project_git("--git-common-dir")?;
            let own = self.project_git("--absolute-git-dir")?;
            fs::remove_file(&git)?;
            sys::clone_dir(&shared, &git)?;
            let _ = fs::remove_dir_all(git.join("worktrees"));
            for name in ["HEAD", "index"] {
                if own.join(name).exists() {
                    fs::copy(own.join(name), git.join(name))?;
                }
            }
        }
        // Still ours: the agent has not started.
        let git = |args: &[&str]| run(Command::new("git").arg("-C").arg(self.dir()).args(args));
        for key in ["core.worktree", "core.bare"] {
            let _ = git(&["config", "--unset-all", key]);
        }
        for remote in git(&["remote"])?.lines() {
            let key = format!("remote.{remote}.pushurl");
            git(&["config", "--replace-all", &key, "nowhere:this-is-a-copy"])?;
        }
        Ok(())
    }

    /// Makes the ledger, with the objects of the project's own git to look
    /// things up in, and the files that one has.
    fn open_ledger(&self) -> Result<()> {
        run(Command::new("git")
            .args(["init", "-q", "--bare", "--template="])
            .arg(self.ledger()))?;
        let shared = self.project_git("--git-common-dir")?;
        fs::create_dir_all(self.ledger().join("info"))?;
        let mut objects = shared.join("objects").into_os_string().into_encoded_bytes();
        objects.push(b'\n');
        fs::write(self.ledger().join("objects/info/alternates"), objects)?;
        if shared.join("info/exclude").exists() {
            fs::copy(
                shared.join("info/exclude"),
                self.ledger().join("info/exclude"),
            )?;
        }
        // A file git has though it is told to ignore it is found by being
        // in the index already.
        let had = Command::new("git")
            .arg("-C")
            .arg(&self.project)
            .args(["ls-files", "-z", "--stage"])
            .output()?;
        self.fed(
            self.git(&self.dir(), "index")
                .args(["update-index", "-z", "--index-info"]),
            &had.stdout,
        )?;
        Ok(())
    }

    /// Records `files`, the copy or the project, as they are now in the
    /// ledger, by the index `index`, and returns the tree that has them.
    fn record(&self, files: &Path, index: &str) -> Result<String> {
        run(self.git(files, index).args(["add", "-A"]))?;
        let tree = run(self.git(files, index).arg("write-tree"))?;
        Ok(tree.trim().to_string())
    }

    /// The files that differ between two trees, each with what it was in
    /// `before` and is in `after`.
    fn changed(&self, before: &str, after: &str) -> Result<Vec<(String, Entry, Entry)>> {
        let listed = run(self.git(&self.dir(), "after").args([
            "diff-tree",
            "-r",
            "-z",
            "--no-renames",
            "--full-index",
            before,
            after,
        ]))?;
        let mut fields = listed.split('\0');
        let mut changed = Vec::new();
        while let (Some(entry), Some(path)) = (fields.next(), fields.next()) {
            let entry: Vec<&str> = entry.trim_start_matches(':').split(' ').collect();
            let [old, new, was, is, _] = entry[..] else {
                continue;
            };
            changed.push((
                path.to_string(),
                (old.to_string(), was.to_string()),
                (new.to_string(), is.to_string()),
            ));
        }
        Ok(changed)
    }

    /// What the project has at each of `paths` now.
    fn entries<'a>(&self, paths: impl Iterator<Item = &'a str>) -> Result<BTreeMap<String, Entry>> {
        let nothing = (NONE.to_string(), "0".repeat(40));
        let mut entries = BTreeMap::new();
        for path in paths {
            let full = self.project.join(path);
            let entry = match fs::symlink_metadata(&full) {
                // A folder that is not a file's place any more is found
                // when the file is written.
                Err(_) => nothing.clone(),
                Ok(found) if found.is_dir() => nothing.clone(),
                Ok(found) if found.is_symlink() => {
                    let to = fs::read_link(&full)?;
                    let name = self.fed(
                        self.git(&self.project, "index")
                            .args(["hash-object", "--stdin"]),
                        to.as_os_str().as_bytes(),
                    )?;
                    (LINK.to_string(), name.trim().to_string())
                }
                Ok(found) => {
                    let name = run(self
                        .git(&self.project, "index")
                        .args(["hash-object", "--"])
                        .arg(path))?;
                    let runs = found.permissions().mode() & 0o100 != 0;
                    let mode = if runs { RUNS } else { "100644" };
                    (mode.to_string(), name.trim().to_string())
                }
            };
            entries.insert(path.to_string(), entry);
        }
        Ok(entries)
    }

    /// The file at `path` with what changed in the project and in the
    /// copy, given what it was, is in the project, and is in the copy.
    /// Nothing, if both changed the same lines, or it is no text.
    fn merged(&self, path: &str, entries: [&Entry; 3]) -> Result<Option<Becomes>> {
        if entries
            .iter()
            .any(|(mode, _)| mode == NONE || mode == LINK || mode == FOLDER)
        {
            return Ok(None);
        }
        let was = self
            .git(&self.dir(), "index")
            .args(["cat-file", "--filters"])
            .arg(format!("{}:{path}", self.base))
            .output()?;
        if !was.status.success() {
            return Ok(None);
        }
        let before = self.home.join("before");
        fs::write(&before, was.stdout)?;
        let merged = Command::new("git")
            .args(["merge-file", "-p", "-q"])
            .arg(self.project.join(path))
            .arg(&before)
            .arg(self.dir().join(path))
            .output()?;
        // It ends with how many places conflict, or more for an error.
        Ok(merged
            .status
            .success()
            .then(|| Becomes::File(merged.stdout, entries[2].0 == RUNS)))
    }

    /// A directory of the project's own git.
    fn project_git(&self, which: &str) -> Result<PathBuf> {
        let dir = run(Command::new("git")
            .arg("-C")
            .arg(&self.project)
            .args(["rev-parse", which]))?;
        Ok(self
            .project
            .join(dir.trim_end_matches('\n'))
            .canonicalize()?)
    }

    /// Git on the ledger, with its index `index`, looking at `files`.
    fn git(&self, files: &Path, index: &str) -> Command {
        let mut command = Command::new("git");
        command
            .current_dir(files)
            .env("GIT_DIR", self.ledger())
            .env("GIT_WORK_TREE", files)
            .env("GIT_INDEX_FILE", self.ledger().join(index))
            .args([
                "-c",
                "core.safecrlf=false",
                "-c",
                "advice.addEmbeddedRepo=false",
            ]);
        command
    }

    /// What `command` prints given `input`.
    fn fed(&self, command: &mut Command, input: &[u8]) -> Result<String> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        child
            .stdin
            .take()
            .ok_or("git takes no input")?
            .write_all(input)?;
        said(child.wait_with_output()?)
    }
}

/// Makes each file under `top` what `plan` says, or, if one cannot
/// be written, leaves them all as they were.
fn write(top: &Path, plan: &[(&str, Becomes)]) -> Result<()> {
    let mut were: Vec<(&str, Becomes)> = Vec::new();
    for (path, becomes) in plan {
        let written = look(top, path)
            .and_then(|was| {
                were.push((path, was));
                put(top, path, becomes)
            })
            .map_err(|e| format!("{path}: {e}"));
        if let Err(e) = written {
            for (path, was) in were.iter().rev() {
                let _ = put(top, path, was);
            }
            return Err(e.into());
        }
    }
    Ok(())
}

/// What is at `path` under `top`.
fn look(top: &Path, path: &str) -> Result<Becomes> {
    let full = top.join(path);
    match fs::symlink_metadata(&full) {
        Err(_) => Ok(Becomes::Nothing),
        Ok(found) if found.is_dir() => Err("a folder is there".into()),
        Ok(found) if found.is_symlink() => read(&full, LINK),
        Ok(found) if found.permissions().mode() & 0o100 != 0 => read(&full, RUNS),
        Ok(_) => read(&full, "100644"),
    }
}

/// Makes the file at `path` under `top` what `becomes` says.
fn put(top: &Path, path: &str, becomes: &Becomes) -> Result<()> {
    let full = top.join(path);
    let folders: Vec<&Path> = full
        .ancestors()
        .skip(1)
        .take_while(|folder| *folder != top)
        .collect();
    // What is written through a link could land anywhere.
    if folders.iter().any(|folder| folder.is_symlink()) {
        return Err("its folder is a link to another place".into());
    }
    let parent = folders.first().copied().unwrap_or(top);
    let partial = parent.join(format!(".dwim-{}", std::process::id()));
    // The agent can write in the copy: one it left there is not followed.
    let _ = fs::remove_file(&partial);
    match becomes {
        Becomes::Nothing => {
            if fs::symlink_metadata(&full).is_ok() {
                fs::remove_file(&full)?;
            }
            for folder in folders {
                if fs::remove_dir(folder).is_err() {
                    break;
                }
            }
            return Ok(());
        }
        Becomes::Link(to) => {
            fs::create_dir_all(parent)?;
            symlink(to, &partial)?;
        }
        Becomes::File(bytes, runs) => {
            fs::create_dir_all(parent)?;
            fs::File::create_new(&partial)?.write_all(bytes)?;
            let mode = fs::symlink_metadata(&full)
                .ok()
                .filter(|found| found.is_file())
                .map_or(0o644, |found| found.permissions().mode() & 0o777);
            let mode = if *runs { mode | 0o111 } else { mode & !0o111 };
            fs::set_permissions(&partial, fs::Permissions::from_mode(mode))?;
        }
    }
    fs::rename(&partial, &full).map_err(|e| {
        let _ = fs::remove_file(&partial);
        e.into()
    })
}

/// Deletes the directory `dir` in a process of its own, which gives way to
/// others. Build tools leave folders that cannot be written, which are made
/// so first where it takes that.
pub fn delete(dir: &Path) -> Result<()> {
    let script = r#"rm -rf "$0" 2>/dev/null || { chmod -R u+rwX "$0"; rm -rf "$0"; }"#;
    let mut command = Command::new("nice");
    command
        .args(["-n", "19", "sh", "-c", script])
        .arg(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    process::own_group(&mut command);
    let mut child = command.spawn()?;
    thread::spawn(move || child.wait());
    Ok(())
}

/// What the file at `path`, of the mode `mode`, is.
fn read(path: &Path, mode: &str) -> Result<Becomes> {
    Ok(match mode {
        NONE => Becomes::Nothing,
        LINK => Becomes::Link(fs::read_link(path)?),
        _ => Becomes::File(fs::read(path)?, mode == RUNS),
    })
}

/// What `command` prints.
fn run(command: &mut Command) -> Result<String> {
    said(command.stdin(Stdio::null()).output()?)
}

fn said(output: std::process::Output) -> Result<String> {
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().into());
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A project with a file of ten lines that git has, and one it has
    /// not.
    struct Project(PathBuf);

    impl Project {
        fn new(name: &str) -> Self {
            let top = std::env::temp_dir().join(format!("dwim-copy-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&top);
            fs::create_dir_all(top.join("p/src")).unwrap();
            let project = Self(top.canonicalize().unwrap());
            project.write("src/a", &lines(&[]));
            project.write("src/gone", "gone\n");
            project.git(&["init", "-q"]);
            project.git(&["add", "-A"]);
            project.git(&[
                "-c",
                "user.name=a",
                "-c",
                "user.email=a@a",
                "commit",
                "-qm",
                "a",
            ]);
            project.write("draft", "not committed\n");
            project
        }

        fn dir(&self) -> PathBuf {
            self.0.join("p")
        }

        fn git(&self, args: &[&str]) -> String {
            run(Command::new("git").arg("-C").arg(self.dir()).args(args)).unwrap()
        }

        fn write(&self, path: &str, text: &str) {
            fs::write(self.dir().join(path), text).unwrap();
        }

        fn read(&self, path: &str) -> Option<String> {
            fs::read_to_string(self.dir().join(path)).ok()
        }

        fn copy(&self) -> Copy {
            Copy::make(&self.dir(), &self.0.join("home")).unwrap()
        }
    }

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Ten lines, some of them changed.
    fn lines(changed: &[usize]) -> String {
        (0..10)
            .map(|i| {
                if changed.contains(&i) {
                    format!("line {i}, changed\n")
                } else {
                    format!("line {i}\n")
                }
            })
            .collect()
    }

    #[test]
    fn what_is_done_in_the_copy_is_in_the_project_once_it_lands() {
        let project = Project::new("kept");
        let copy = project.copy();
        let dir = copy.dir();
        assert!(copy.is_current().unwrap());
        assert_eq!(
            fs::read_to_string(dir.join("draft")).unwrap(),
            "not committed\n"
        );
        fs::write(dir.join("src/a"), lines(&[2])).unwrap();
        fs::remove_file(dir.join("src/gone")).unwrap();
        fs::create_dir_all(dir.join("new/deep")).unwrap();
        fs::write(dir.join("new/deep/run"), "#!/bin/sh\n").unwrap();
        fs::set_permissions(dir.join("new/deep/run"), fs::Permissions::from_mode(0o755)).unwrap();
        symlink("deep/run", dir.join("new/link")).unwrap();
        // What the agent does with its own git makes no difference.
        run(Command::new("git").arg("-C").arg(&dir).args(["add", "-A"])).unwrap();
        assert_eq!(project.read("src/a").unwrap(), lines(&[]));

        assert_eq!(copy.land().unwrap(), Landed::Files(4));
        assert!(!copy.is_current().unwrap());
        assert_eq!(project.read("src/a").unwrap(), lines(&[2]));
        assert_eq!(project.read("src/gone"), None);
        assert_eq!(project.read("new/link").unwrap(), "#!/bin/sh\n");
        assert!(project.dir().join("new/link").is_symlink());
        let run = fs::metadata(project.dir().join("new/deep/run")).unwrap();
        assert_eq!(run.permissions().mode() & 0o777, 0o755);
        assert_eq!(project.git(&["diff", "--cached", "--name-only"]), "");
        copy.remove().unwrap();
        assert!(!project.0.join("home").exists());
    }

    #[test]
    fn changes_in_other_lines_are_merged_and_in_the_same_ones_refused() {
        let project = Project::new("merged");
        let copy = project.copy();
        fs::write(copy.dir().join("src/a"), lines(&[1])).unwrap();
        fs::write(copy.dir().join("draft"), "from the copy\n").unwrap();
        project.write("src/a", &lines(&[8]));
        project.write("draft", "from the project\n");
        assert_eq!(copy.land().unwrap(), Landed::Refused(vec!["draft".into()]));
        assert_eq!(project.read("src/a").unwrap(), lines(&[8]));
        assert_eq!(project.read("draft").unwrap(), "from the project\n");

        project.write("draft", "not committed\n");
        assert_eq!(copy.land().unwrap(), Landed::Files(2));
        assert_eq!(project.read("src/a").unwrap(), lines(&[1, 8]));
        assert_eq!(project.read("draft").unwrap(), "from the copy\n");
    }

    #[test]
    fn a_file_that_cannot_be_written_leaves_the_others_as_they_were() {
        let project = Project::new("whole");
        let copy = project.copy();
        fs::write(copy.dir().join("draft"), "from the copy\n").unwrap();
        fs::create_dir(copy.dir().join("z")).unwrap();
        fs::write(copy.dir().join("z/file"), "new\n").unwrap();
        // The folder it belongs in leads out of the project.
        fs::create_dir(project.0.join("elsewhere")).unwrap();
        symlink(project.0.join("elsewhere"), project.dir().join("z")).unwrap();
        assert!(copy.land().is_err());
        assert_eq!(project.read("draft").unwrap(), "not committed\n");
        assert!(!project.0.join("elsewhere/file").exists());
    }

    #[test]
    fn a_worktree_is_copied_with_a_git_of_its_own() {
        let project = Project::new("worktree");
        let tree = project.0.join("tree");
        project.git(&["worktree", "add", "-q", "-b", "b", tree.to_str().unwrap()]);
        let copy = Copy::make(&tree, &project.0.join("home")).unwrap();
        let git = |args: &[&str]| run(Command::new("git").arg("-C").arg(copy.dir()).args(args));
        assert_eq!(git(&["status", "--porcelain"]).unwrap(), "");
        assert_eq!(git(&["branch", "--show-current"]).unwrap(), "b\n");
        let own = git(&["rev-parse", "--absolute-git-dir"]).unwrap();
        assert!(Path::new(own.trim()).starts_with(copy.dir()), "{own}");
    }

    #[test]
    fn what_comes_next_starts_from_the_project_as_it_is() {
        let project = Project::new("next");
        let mut copy = project.copy();
        fs::write(copy.dir().join("src/a"), lines(&[2])).unwrap();
        assert_eq!(copy.land().unwrap(), Landed::Files(1));

        // The user goes on with the line that the agent wrote.
        let edited = lines(&[2]).replace("line 2, changed", "line 2, mine");
        project.write("src/a", &edited);
        project.write("new", "new\n");
        fs::remove_file(project.dir().join("src/gone")).unwrap();
        assert_eq!(copy.catch_up().unwrap(), ["src/gone", "new", "src/a"]);
        assert!(copy.is_current().unwrap());
        assert!(!copy.dir().join("src/gone").exists());

        let more = edited.replace("line 2, mine", "line 2, ours");
        fs::write(copy.dir().join("src/a"), &more).unwrap();
        assert_eq!(copy.land().unwrap(), Landed::Files(1));
        assert_eq!(project.read("src/a").unwrap(), more);
        assert_eq!(project.read("new").unwrap(), "new\n");
    }

    #[test]
    fn catching_up_does_not_write_through_links_in_the_copy() {
        let project = Project::new("links");
        let mut copy = project.copy();
        let outside = project.0.join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("file"), "safe\n").unwrap();
        let partial = format!(".dwim-{}", std::process::id());
        symlink(outside.join("file"), copy.dir().join(partial)).unwrap();
        project.write("draft", "more\n");
        copy.catch_up().unwrap();
        assert_eq!(fs::read_to_string(outside.join("file")).unwrap(), "safe\n");

        fs::remove_dir_all(copy.dir().join("src")).unwrap();
        symlink(&outside, copy.dir().join("src")).unwrap();
        project.write("src/file", "more\n");
        copy.catch_up().unwrap();
        assert_eq!(fs::read_to_string(outside.join("file")).unwrap(), "safe\n");
    }
}
