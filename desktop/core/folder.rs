//! A folder that is not in git, which can be worked in like one that is.
//!
//! Git is still what lists its files and tells what changed in a copy of
//! it, with a git directory of our own that is kept outside the folder.
//! Nothing is written in the folder itself.
//!
//! No one has said there what is not to be looked at, and such a folder
//! can have a million files that a program left. So what is hidden, and
//! what is known to be made by tools, is passed over, unless a
//! `.gitignore` in the folder says otherwise.

use std::{
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Mutex,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// What is passed over, as git is told it.
const PASSED_OVER: &str = "\
.*/
!.github/
!.cargo/
target/
node_modules/
__pycache__/
venv/
.DS_Store
";

/// The git directory of ours for a folder that is not in git.
pub struct Folder {
    dir: PathBuf,
    git: PathBuf,
}

impl Folder {
    /// The folder `dir`; nothing if it is in git.
    pub fn open(dir: &Path) -> Result<Option<Self>> {
        let dir = dir
            .canonicalize()
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        if !dir.is_dir() {
            return Err(format!("{} is not a folder", dir.display()).into());
        }
        if dir.ancestors().any(|above| above.join(".git").exists()) {
            return Ok(None);
        }
        let home = env::home_dir().ok_or("there is no home directory")?;
        if home.canonicalize()?.starts_with(&dir) {
            return Err("it has all of your files. Choose a folder in it".into());
        }
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        let git = home
            .join(".dwim/folders")
            .join(format!("{name}-{:016x}", hash(&dir)));
        if !git.join("HEAD").exists() {
            run(Command::new("git")
                .args(["init", "-q", "--bare", "--template="])
                .arg(&git))?;
        }
        fs::create_dir_all(git.join("info"))?;
        fs::write(git.join("info/exclude"), PASSED_OVER)?;
        Ok(Some(Self { dir, git }))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn git(&self) -> &Path {
        &self.git
    }

    /// Records the files as they are now, for copies to start from, and
    /// returns the index that has them. The first time, all of them are
    /// read, which takes a while when they are many; after that, only
    /// those that changed.
    pub fn record(&self) -> Result<PathBuf> {
        // One that waits for another has little left to do.
        static ONE: Mutex<()> = Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let index = self.git.join("index");
        let next = self.git.join(format!("next-{}", std::process::id()));
        if index.exists() {
            fs::copy(&index, &next)?;
        }
        run(self
            .command()
            .env("GIT_INDEX_FILE", &next)
            .args(["-c", "core.safecrlf=false"])
            .args(["-c", "advice.addEmbeddedRepo=false"])
            .args(["add", "-A"]))?;
        // Git can leave the index unwritten when there was nothing to add.
        if !next.try_exists()? {
            run(self
                .command()
                .env("GIT_INDEX_FILE", &next)
                .args(["read-tree", "--empty"]))?;
        }
        fs::rename(&next, &index)?;
        Ok(index)
    }

    /// Whether the file or folder called `name`, at the top, is passed
    /// over.
    pub fn passes_over(&self, name: &std::ffi::OsStr) -> Result<bool> {
        let status = self
            .command()
            .args(["check-ignore", "-q", "--no-index", "--"])
            .arg(Path::new(".").join(name))
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        Ok(status.success())
    }

    fn command(&self) -> Command {
        let mut command = Command::new("git");
        command
            .current_dir(&self.dir)
            .env("GIT_DIR", &self.git)
            .env("GIT_WORK_TREE", &self.dir);
        command
    }
}

/// Tells one path from another in the name of a directory, the same way
/// each time (FNV-1a).
fn hash(path: &Path) -> u64 {
    let bytes = path.as_os_str().as_encoded_bytes();
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn run(command: &mut Command) -> Result<()> {
    let output = command.stdin(Stdio::null()).output()?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().into());
    }
    Ok(())
}
