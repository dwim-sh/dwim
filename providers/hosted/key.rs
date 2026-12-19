//! The key to a host: the environment's, or else the one kept from
//! signing in.
//!
//! A key is kept where the system keeps secrets: the login keychain on
//! macOS, the keyring on Linux. Where that cannot be used, as on a
//! machine reached over SSH or one with no keyring, the key is kept in a
//! file of the host's in the user's configuration directory, readable by
//! the user alone. A key found in such a file is moved to where the
//! system keeps secrets once that can be used.
//!
//! Reading a key may have the user asked: for the keyring's password, or
//! on macOS whether this program may have what another kept. Whether
//! there is a key is answered without reading it, so that asking as
//! often as the shell draws never has the user asked, and a key is read
//! once, when it is first needed.

use std::{
    collections::HashMap,
    env, fs, io,
    io::Write,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex, MutexGuard},
};

use crate::{
    model::Result,
    providers::hosted::Host,
    sys::{self, secrets},
};

/// Where a key is kept.
#[derive(Debug, PartialEq)]
pub enum Place {
    /// Where the system keeps secrets.
    System,
    /// A file readable by the user alone.
    File(PathBuf),
}

/// The key to `host`, if there is one: the environment's, or else the one
/// kept from signing in.
pub fn find(host: &Host) -> Option<String> {
    environment(host).or_else(|| kept(host))
}

/// Whether there is a key to `host`, the environment's or one kept, which
/// the user is never asked about.
pub fn has(host: &Host) -> bool {
    environment(host).is_some() || is_kept(host)
}

/// The key to `host` the environment has, if it has one, which is used
/// ahead of the one kept.
pub fn environment(host: &Host) -> Option<String> {
    env::var(host.key).ok().filter(|key| !key.trim().is_empty())
}

/// The key to `host` kept from signing in, if there is one. It is read
/// the first time, which the user may be asked about, and remembered.
pub fn kept(host: &Host) -> Option<String> {
    let account = account(host);
    if let Some(Kept::Read(key)) = held().get(&account) {
        return key.clone();
    }
    // Read with nothing held: the user may be being asked, and whether
    // there is a key is asked meanwhile, as the shell draws.
    let key = load(SERVICE, &account, path(host).as_deref());
    held().insert(account, Kept::Read(key.clone()));
    key
}

/// Whether a key to `host` is kept from signing in, which the user is
/// never asked about.
pub fn is_kept(host: &Host) -> bool {
    let account = account(host);
    match held().get(&account) {
        Some(Kept::There) => return true,
        Some(Kept::Read(key)) => return key.is_some(),
        None => {}
    }
    let there = secrets::exists(SERVICE, &account) || path(host).is_some_and(|path| filed(&path));
    // A key read meanwhile is what is known of it now.
    held()
        .entry(account)
        .or_insert(if there { Kept::There } else { Kept::Read(None) });
    there
}

/// Keeps `key` to `host` for the runs to come, and returns where.
pub fn keep(host: &Host, key: &str) -> Result<Place> {
    let account = account(host);
    let place = save(SERVICE, &account, path(host).as_deref(), key)?;
    held().insert(account, Kept::Read(Some(key.to_string())));
    Ok(place)
}

/// Forgets the key to `host` kept from signing in, if there is one.
pub fn forget(host: &Host) -> Result<()> {
    let account = account(host);
    remove(SERVICE, &account, path(host).as_deref())?;
    held().insert(account, Kept::Read(None));
    Ok(())
}

/// What the keys are kept under where the system keeps secrets.
const SERVICE: &str = "dwim";

/// What the key to `host` is kept as: the host, as `--provider` names it.
fn account(host: &Host) -> String {
    host.kind.to_string()
}

/// Where the key to `host` is kept when it is kept in a file: in the
/// user's configuration directory (`~/.config`, or on macOS
/// `~/Library/Application Support`), in a file named for the host.
fn path(host: &Host) -> Option<PathBuf> {
    Some(
        sys::dirs::config()?
            .join("dwim")
            .join(format!("{}.key", account(host))),
    )
}

/// What this process knows of the keys kept, by what each is kept as.
fn held() -> MutexGuard<'static, HashMap<String, Kept>> {
    static HELD: LazyLock<Mutex<HashMap<String, Kept>>> = LazyLock::new(Mutex::default);
    HELD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// What is known of a key kept.
enum Kept {
    /// There is one, not read yet.
    There,
    /// It was read, or looked for and not there.
    Read(Option<String>),
}

/// The key kept as `account` of `service`, or else in `file`, if there is
/// one. A key in the file is moved to where the system keeps secrets, if
/// that can be used.
fn load(service: &str, account: &str, file: Option<&Path>) -> Option<String> {
    if let Ok(Some(key)) = secrets::load(service, account) {
        return Some(key);
    }
    let file = file?;
    let key = read(file)?;
    if secrets::store(service, account, &key).is_ok() {
        let _ = fs::remove_file(file);
    }
    Some(key)
}

/// Keeps `key` as `account` of `service`, or else in `file`, and returns
/// where. Only one of them has a key afterwards, so that an old key does
/// not outlive the new one.
fn save(service: &str, account: &str, file: Option<&Path>, key: &str) -> Result<Place> {
    match secrets::store(service, account, key) {
        Ok(()) => {
            if let Some(file) = file {
                unfile(file)?;
            }
            Ok(Place::System)
        }
        Err(e) => {
            let file = file.ok_or(e)?;
            write(file, key)?;
            Ok(Place::File(file.to_path_buf()))
        }
    }
}

/// Forgets the key kept as `account` of `service`, and the one in `file`.
fn remove(service: &str, account: &str, file: Option<&Path>) -> Result<()> {
    if let Some(file) = file {
        unfile(file)?;
    }
    // Where secrets cannot be asked for, none is left to be read either.
    match secrets::delete(service, account) {
        Err(e) if secrets::exists(service, account) => Err(e.into()),
        _ => Ok(()),
    }
}

/// Whether `file` has a key in it.
fn filed(file: &Path) -> bool {
    read(file).is_some()
}

/// The key in `file`, if the file is there and has one.
fn read(file: &Path) -> Option<String> {
    let key = fs::read_to_string(file).ok()?;
    Some(key.trim().to_string()).filter(|key| !key.is_empty())
}

/// Writes `key` to `file`, readable by the user alone. Its directory is
/// the user's alone too, so that no one else can see the key's name or
/// replace the file.
fn write(file: &Path, key: &str) -> io::Result<()> {
    if let Some(dir) = file.parent() {
        sys::fs::create_private_dir(dir)?;
    }
    writeln!(sys::fs::create_private(file)?, "{key}")
}

/// Removes `file`, if it is there.
fn unfile(file: &Path) -> io::Result<()> {
    match fs::remove_file(file) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::process;

    use super::*;

    /// A service and a file of a test's own, named after `name`.
    fn scratch(name: &str) -> (String, PathBuf) {
        let service = format!("dwim-test-{name}-{}", process::id());
        let file = env::temp_dir().join(&service).join("host.key");
        (service, file)
    }

    #[test]
    fn a_key_kept_is_found_until_it_is_forgotten() {
        let (service, file) = scratch("kept");
        assert_eq!(load(&service, "host", Some(&file)), None);
        save(&service, "host", Some(&file), "first").unwrap();
        let place = save(&service, "host", Some(&file), "second").unwrap();
        assert_eq!(
            load(&service, "host", Some(&file)).as_deref(),
            Some("second")
        );
        // It is in one place, whichever this machine has.
        assert_eq!(place == Place::System, secrets::exists(&service, "host"));
        assert_eq!(place == Place::File(file.clone()), filed(&file));
        remove(&service, "host", Some(&file)).unwrap();
        assert_eq!(load(&service, "host", Some(&file)), None);
        assert!(!secrets::exists(&service, "host") && !filed(&file));
        let _ = fs::remove_dir_all(file.parent().unwrap());
    }

    #[test]
    fn a_key_in_a_file_is_found_and_moved_to_where_secrets_are_kept() {
        let (service, file) = scratch("moved");
        write(&file, "filed").unwrap();
        assert_eq!(
            load(&service, "host", Some(&file)).as_deref(),
            Some("filed")
        );
        // It is still in one place: moved, on a machine that keeps
        // secrets, and found again either way.
        assert_ne!(secrets::exists(&service, "host"), filed(&file));
        assert_eq!(
            load(&service, "host", Some(&file)).as_deref(),
            Some("filed")
        );
        remove(&service, "host", Some(&file)).unwrap();
        assert_eq!(load(&service, "host", Some(&file)), None);
        let _ = fs::remove_dir_all(file.parent().unwrap());
    }
}
