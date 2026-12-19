//! Secrets kept from one run to the next, in the user's keyring.
//!
//! The keyring is whatever answers as the Secret Service on the user's
//! session bus: GNOME Keyring, KWallet, KeePassXC. It keeps a secret
//! encrypted under the user's password and unlocks with the login, so a
//! secret there is not in a file to be read, copied or backed up. It does
//! not tell one of the user's programs from another: anything on the
//! session bus is given what an unlocked keyring has.
//!
//! The service is asked through libsecret, which is loaded when a secret
//! is first asked for, so that building needs nothing of it and a machine
//! without it has no keyring, as one with no session bus has none. An
//! item is kept in the default collection, with the service and the
//! account as its attributes.
//!
//! A machine reached over SSH may have a session bus and a keyring that
//! is locked, with no screen to ask for its password on, and a call then
//! waits on a question nobody sees. So a call is given [`WAIT`] and no
//! longer, as `gh` gives its own.

use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    io, mem, ptr,
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

/// What the keyring is called, for the user to be told where a secret is.
pub const NAME: &str = "the keyring";

/// Keeps `secret` as `account` of `service`, in place of the one there,
/// if any. The user is asked for the keyring's password if it is locked.
pub fn store(service: &str, account: &str, secret: &str) -> io::Result<()> {
    let (item, secret) = (Item::new(service, account)?, text(secret)?);
    let label = text(&format!("{service}: {account}"))?;
    within(move |library| {
        let mut error = ptr::null_mut();
        // SAFETY: the schema and the strings live for the call, and the
        // attributes are two strings, as the schema has them, ended by a
        // null.
        let stored = unsafe {
            (library.store)(
                &schema(),
                ptr::null(),
                label.as_ptr(),
                secret.as_ptr(),
                ptr::null_mut(),
                &mut error,
                SERVICE.as_ptr(),
                item.service.as_ptr(),
                ACCOUNT.as_ptr(),
                item.account.as_ptr(),
                ptr::null::<c_char>(),
            )
        };
        library.check(error)?;
        match stored {
            0 => Err(io::Error::other("the keyring did not keep it")),
            _ => Ok(()),
        }
    })
}

/// The secret kept as `account` of `service`, if there is one. The user
/// is asked for the keyring's password if it is locked.
pub fn load(service: &str, account: &str) -> io::Result<Option<String>> {
    let item = Item::new(service, account)?;
    within(move |library| {
        let mut error = ptr::null_mut();
        // SAFETY: as in `store`. What is returned is a string this owns,
        // or null.
        let found = unsafe {
            (library.lookup)(
                &schema(),
                ptr::null_mut(),
                &mut error,
                SERVICE.as_ptr(),
                item.service.as_ptr(),
                ACCOUNT.as_ptr(),
                item.account.as_ptr(),
                ptr::null::<c_char>(),
            )
        };
        library.check(error)?;
        if found.is_null() {
            return Ok(None);
        }
        // SAFETY: the string is libsecret's, ended by a zero, and is
        // freed once, by the function that wipes it first.
        let secret = unsafe {
            let secret = CStr::from_ptr(found).to_string_lossy().into_owned();
            (library.free)(found);
            secret
        };
        Ok(Some(secret).filter(|secret| !secret.is_empty()))
    })
}

/// Whether a secret is kept as `account` of `service`, which the user is
/// never asked about: a locked keyring says what it has without
/// unlocking.
pub fn exists(service: &str, account: &str) -> bool {
    let Ok(item) = Item::new(service, account) else {
        return false;
    };
    within(move |library| {
        let mut error = ptr::null_mut();
        // SAFETY: as in `store`. What is returned is a list of objects
        // this owns, or null.
        let found = unsafe {
            (library.search)(
                &schema(),
                SEARCH_NONE,
                ptr::null_mut(),
                &mut error,
                SERVICE.as_ptr(),
                item.service.as_ptr(),
                ACCOUNT.as_ptr(),
                item.account.as_ptr(),
                ptr::null::<c_char>(),
            )
        };
        library.check(error)?;
        // SAFETY: the list is freed once, and each object in it released.
        unsafe { (library.list_free_full)(found, library.object_unref) };
        Ok(!found.is_null())
    })
    .unwrap_or(false)
}

/// Forgets the secret kept as `account` of `service`, if there is one.
pub fn delete(service: &str, account: &str) -> io::Result<()> {
    let item = Item::new(service, account)?;
    within(move |library| {
        let mut error = ptr::null_mut();
        // SAFETY: as in `store`.
        unsafe {
            (library.clear)(
                &schema(),
                ptr::null_mut(),
                &mut error,
                SERVICE.as_ptr(),
                item.service.as_ptr(),
                ACCOUNT.as_ptr(),
                item.account.as_ptr(),
                ptr::null::<c_char>(),
            )
        };
        library.check(error)
    })
}

/// Longest a call to the keyring is waited for.
const WAIT: Duration = Duration::from_secs(3);

/// Asks the keyring with `ask`, and returns its answer if it comes within
/// [`WAIT`]. A call that takes longer is left to end by itself, and the
/// keyring is not asked again: each call would be waited for as long.
fn within<T: Send + 'static>(
    ask: impl FnOnce(&'static Library) -> io::Result<T> + Send + 'static,
) -> io::Result<T> {
    static SILENT: AtomicBool = AtomicBool::new(false);
    let silent = || io::Error::other("the keyring did not answer");
    if SILENT.load(Ordering::Relaxed) {
        return Err(silent());
    }
    let library = library().ok_or_else(|| io::Error::other("there is no libsecret to ask"))?;
    let (answer, answered) = mpsc::channel();
    thread::spawn(move || {
        let _ = answer.send(ask(library));
    });
    answered.recv_timeout(WAIT).unwrap_or_else(|_| {
        SILENT.store(true, Ordering::Relaxed);
        Err(silent())
    })
}

/// The names of an item, as libsecret takes them.
struct Item {
    service: CString,
    account: CString,
}

impl Item {
    fn new(service: &str, account: &str) -> io::Result<Self> {
        Ok(Self {
            service: text(service)?,
            account: text(account)?,
        })
    }
}

/// `text` as C takes it, which text with a zero byte in it cannot be.
fn text(text: &str) -> io::Result<CString> {
    CString::new(text).map_err(|_| io::Error::other("there is a zero byte in it"))
}

/// What an item of dwim's is: its attributes, and the name they are kept
/// under, which sets it apart from another program's item with the same.
fn schema() -> Schema {
    let mut attributes = [Attribute {
        name: ptr::null(),
        kind: STRING,
    }; 32];
    attributes[0].name = SERVICE.as_ptr();
    attributes[1].name = ACCOUNT.as_ptr();
    Schema {
        name: c"sh.dwim.Secret".as_ptr(),
        flags: 0,
        attributes,
        reserved: 0,
        reserved_pointers: [ptr::null(); 7],
    }
}

/// The attributes an item is found by.
const SERVICE: &CStr = c"service";
const ACCOUNT: &CStr = c"account";

/// libsecret, once loaded; or none, where it is not installed.
fn library() -> Option<&'static Library> {
    static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
    LIBRARY.get_or_init(Library::load).as_ref()
}

/// The functions of libsecret, and of the GLib it is built on, that are
/// called here.
struct Library {
    store: Store,
    lookup: Lookup,
    search: Search,
    clear: Clear,
    /// Frees a secret that `lookup` returned, wiping it first.
    free: unsafe extern "C" fn(*mut c_char),
    error_free: unsafe extern "C" fn(*mut Error),
    list_free_full: unsafe extern "C" fn(*mut c_void, unsafe extern "C" fn(*mut c_void)),
    object_unref: unsafe extern "C" fn(*mut c_void),
}

impl Library {
    /// Loads libsecret, which stays loaded for as long as the program
    /// runs.
    fn load() -> Option<Self> {
        // SAFETY: the name is a C string, and loading the library runs
        // only its own initializers.
        let handle = unsafe { libc::dlopen(c"libsecret-1.so.0".as_ptr(), libc::RTLD_NOW) };
        if handle.is_null() {
            return None;
        }
        // SAFETY: each symbol is a function of libsecret's or GLib's with
        // the type it is given here, as their headers declare it.
        unsafe {
            Some(Self {
                store: mem::transmute::<*mut c_void, Store>(symbol(
                    handle,
                    c"secret_password_store_sync",
                )?),
                lookup: mem::transmute::<*mut c_void, Lookup>(symbol(
                    handle,
                    c"secret_password_lookup_sync",
                )?),
                search: mem::transmute::<*mut c_void, Search>(symbol(
                    handle,
                    c"secret_password_search_sync",
                )?),
                clear: mem::transmute::<*mut c_void, Clear>(symbol(
                    handle,
                    c"secret_password_clear_sync",
                )?),
                free: mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_char)>(symbol(
                    handle,
                    c"secret_password_free",
                )?),
                error_free: mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut Error)>(
                    symbol(handle, c"g_error_free")?,
                ),
                list_free_full: mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut c_void, unsafe extern "C" fn(*mut c_void)),
                >(symbol(handle, c"g_list_free_full")?),
                object_unref: mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(
                    symbol(handle, c"g_object_unref")?,
                ),
            })
        }
    }

    /// Whether a call went well, which it did if it left `error` null;
    /// or else what it says went wrong.
    fn check(&self, error: *mut Error) -> io::Result<()> {
        if error.is_null() {
            return Ok(());
        }
        // SAFETY: an error a call left is this one's to read and free,
        // once, and its message is a C string.
        let message = unsafe {
            let message = CStr::from_ptr((*error).message)
                .to_string_lossy()
                .into_owned();
            (self.error_free)(error);
            message
        };
        Err(io::Error::other(message))
    }
}

/// The function called `name` in the library at `handle`, or in one the
/// library is built on.
///
/// # Safety
///
/// `handle` is a library that `dlopen` returned.
unsafe fn symbol(handle: *mut c_void, name: &CStr) -> Option<*mut c_void> {
    // SAFETY: the handle is a loaded library's, as the caller has it.
    let symbol = unsafe { libc::dlsym(handle, name.as_ptr()) };
    (!symbol.is_null()).then_some(symbol)
}

/// `secret_password_store_sync`: the schema, the collection, the label,
/// the secret, a cancellable, where an error is left, and the attributes.
type Store = unsafe extern "C" fn(
    *const Schema,
    *const c_char,
    *const c_char,
    *const c_char,
    *mut c_void,
    *mut *mut Error,
    ...
) -> c_int;

/// `secret_password_lookup_sync`: the schema, a cancellable, where an
/// error is left, and the attributes.
type Lookup = unsafe extern "C" fn(*const Schema, *mut c_void, *mut *mut Error, ...) -> *mut c_char;

/// `secret_password_search_sync`: the schema, the flags, a cancellable,
/// where an error is left, and the attributes.
type Search =
    unsafe extern "C" fn(*const Schema, c_int, *mut c_void, *mut *mut Error, ...) -> *mut c_void;

/// `secret_password_clear_sync`: the schema, a cancellable, where an
/// error is left, and the attributes.
type Clear = unsafe extern "C" fn(*const Schema, *mut c_void, *mut *mut Error, ...) -> c_int;

/// A `SecretSchema`.
#[repr(C)]
struct Schema {
    name: *const c_char,
    flags: c_int,
    attributes: [Attribute; 32],
    reserved: c_int,
    reserved_pointers: [*const c_void; 7],
}

/// A `SecretSchemaAttribute`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Attribute {
    name: *const c_char,
    kind: c_int,
}

/// `SECRET_SCHEMA_ATTRIBUTE_STRING`.
const STRING: c_int = 0;

/// `SECRET_SEARCH_NONE`: the items are neither unlocked nor read.
const SEARCH_NONE: c_int = 0;

/// A `GError`.
#[repr(C)]
struct Error {
    domain: u32,
    code: c_int,
    message: *const c_char,
}

#[cfg(test)]
mod tests {
    use std::process;

    use super::*;

    #[test]
    fn a_secret_put_in_the_keyring_is_read_back_until_it_is_deleted() {
        let (service, account) = ("dwim-test", process::id().to_string());
        // A machine with no keyring to use, as one with no session bus.
        if store(service, &account, "first").is_err() {
            return;
        }
        store(service, &account, "second").unwrap();
        assert_eq!(load(service, &account).unwrap().as_deref(), Some("second"));
        assert!(exists(service, &account));
        delete(service, &account).unwrap();
        assert_eq!(load(service, &account).unwrap(), None);
        assert!(!exists(service, &account));
        // Nothing is there to delete, which is not an error.
        delete(service, &account).unwrap();
    }
}
