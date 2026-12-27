//! macOS: copies made by APFS, and Seatbelt, the system's sandbox, by its
//! `sandbox-exec`. Apple has marked that command as outdated without
//! another that does this for a program that is not an app, so all that
//! knows of it is here.

use std::{
    ffi::CString,
    io,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    process::Command,
};

use crate::sys::Writable;

/// What tools that build and test write outside a project: what they
/// downloaded, to use again.
const DOWNLOADS: &[&str] = &[
    ".cargo/registry",
    ".cargo/git",
    ".cargo/.package-cache",
    ".cargo/.package-cache-mutate",
    ".cargo/.global-cache",
    ".npm",
    ".cache/uv",
    "go/pkg/mod",
    "Library/Caches/go-build",
    "Library/Caches/pip",
    "Library/Caches/Yarn",
    "Library/Caches/pnpm",
    "Library/Caches/org.swift.swiftpm",
    "Library/pnpm/store",
];

/// What to look at when another computer does not answer: the system asks
/// the user once whether an app may reach them, and fails without saying
/// that this is why.
pub const NETWORK_HINT: &str = ". If it is running, see that Dwim is allowed in \
    System Settings › Privacy & Security › Local Network";

/// Copies the directory or file `from` to `to`, which is on the same disk, at once
/// and taking no room: the two share their blocks until one is written.
/// On another disk it is copied in full.
pub fn clone_dir(from: &Path, to: &Path) -> io::Result<()> {
    let path = |path: &Path| CString::new(path.as_os_str().as_bytes()).map_err(io::Error::other);
    let (source, target) = (path(from)?, path(to)?);
    // SAFETY: both are strings that end with a zero and outlive the call.
    let cloned = unsafe { libc::clonefile(source.as_ptr(), target.as_ptr(), 0) };
    if cloned == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    if ![Some(libc::EXDEV), Some(libc::ENOTSUP)].contains(&error.raw_os_error()) {
        return Err(error);
    }
    let status = Command::new("/bin/cp")
        .args(["-Rp"])
        .args([from, to])
        .status()?;
    if status.success() { Ok(()) } else { Err(error) }
}

/// A command that runs `program`, and what it starts, able to write only
/// what `writable` has. Nor can it have the system, or another app, start
/// something for it, which would not be confined, or signal what it did
/// not start.
pub fn confined(program: &Path, writable: &Writable) -> io::Result<Command> {
    let mut allowed: Vec<PathBuf> = ["/dev", "/private/tmp", "/private/var/folders"]
        .map(PathBuf::from)
        .to_vec();
    if let Some(home) = std::env::home_dir() {
        allowed.extend(DOWNLOADS.iter().map(|path| home.join(path)));
    }
    // Of the rules that match, the last one decides, so the inner
    // directories come after the ones they are in.
    let mut rules: Vec<(PathBuf, bool)> = allowed.into_iter().map(|path| (path, true)).collect();
    for (paths, allow) in [(&writable.denied, false), (&writable.allowed, true)] {
        for path in paths {
            rules.push((path.canonicalize()?, allow));
        }
    }
    rules.sort_by_key(|(path, _)| path.components().count());

    let mut profile = String::from(
        "(version 1)(allow default)(deny appleevent-send)(deny lsopen)(deny job-creation)\
         (deny signal)(allow signal (target same-sandbox))(deny file-write*)",
    );
    let mut command = Command::new("/usr/bin/sandbox-exec");
    for (at, (path, allow)) in rules.iter().enumerate() {
        let verb = if *allow { "allow" } else { "deny" };
        profile.push_str(&format!("({verb} file-write* (subpath (param \"P{at}\")))"));
        let mut value = std::ffi::OsString::from(format!("P{at}="));
        value.push(path);
        command.arg("-D").arg(value);
    }
    command.arg("-p").arg(profile).arg(program);
    Ok(command)
}
