//! Child processes and Windows job objects.

use std::{
    collections::HashMap,
    ffi::c_void,
    io::{self, Write},
    mem::size_of,
    os::windows::{
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
        process::CommandExt,
    },
    path::Path,
    process::{Command, ExitStatus, Stdio},
    ptr,
    sync::{Mutex, OnceLock},
};

/// Jobs remain open while any process in them is running. Closing the
/// process closes the handles and terminates the remaining jobs.
fn jobs() -> &'static Mutex<HashMap<u32, OwnedHandle>> {
    static JOBS: OnceLock<Mutex<HashMap<u32, OwnedHandle>>> = OnceLock::new();
    JOBS.get_or_init(Mutex::default)
}

/// Keeps the process group registered for its lifetime.
pub struct Held(u32);

impl Drop for Held {
    fn drop(&mut self) {
        let mut jobs = jobs().lock().unwrap_or_else(|e| e.into_inner());
        if jobs.get(&self.0).is_some_and(|job| !active(job)) {
            jobs.remove(&self.0);
        }
    }
}

/// Registers the child and its descendants in a Windows job.
pub fn hold(pid: u32) -> Held {
    let mut jobs = jobs().lock().unwrap_or_else(|e| e.into_inner());
    jobs.retain(|_, job| active(job));
    if let Some(job) = make_job(pid) {
        jobs.insert(pid, job);
    }
    Held(pid)
}

/// Runs a command with text on its input and discards its output.
pub fn feed(mut command: Command, text: &str) -> io::Result<()> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let written = child
        .stdin
        .take()
        .expect("a piped stdin")
        .write_all(text.as_bytes());
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    written
}

/// Starts a detached server. Dropping the child handle leaves it running.
pub fn start_detached(exe: &Path, args: &[String], log: Stdio) -> io::Result<()> {
    let mut command = Command::new(exe);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log);
    own_group(&mut command);
    command.spawn()?;
    Ok(())
}

/// Returns the Windows PowerShell executable.
pub fn shell() -> std::path::PathBuf {
    "powershell.exe".into()
}

/// Builds a command for the selected shell.
pub fn shell_command(shell: &Path, command: &str) -> Command {
    let mut process = Command::new(shell);
    let name = shell
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    if name.eq_ignore_ascii_case("powershell") || name.eq_ignore_ascii_case("pwsh") {
        let script = format!(
            "$ErrorActionPreference = 'Stop'; [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new(); \
             $global:LASTEXITCODE = 0; & {{ {command} }}; $dwimSuccess = $?; \
             if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}; \
             if (-not $dwimSuccess) {{ exit 1 }}"
        );
        process.args(["-NoProfile", "-NonInteractive", "-Command", &script]);
    } else if name.eq_ignore_ascii_case("cmd") {
        process.args(["/D", "/S", "/C", command]);
    } else {
        let script = format!("(set -o pipefail) 2>/dev/null && set -o pipefail\n{command}");
        process.args(["-c", &script]);
    }
    process
}

/// Starts a child without a console window or a shared console group.
pub fn own_session(command: &mut Command) {
    command.creation_flags(0x00000200 | 0x08000000);
}

/// Starts a child in a new console process group.
pub fn own_group(command: &mut Command) {
    command.creation_flags(0x00000200 | 0x00000008);
}

/// Terminates the job and its descendants.
pub fn kill_group(pid: u32) {
    let jobs = jobs().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(job) = jobs.get(&pid) {
        unsafe { TerminateJobObject(job.as_raw_handle(), 1) };
    } else {
        // A child can be outside a job when the host prevents assignment.
        let process = unsafe { OpenProcess(1, 0, pid) };
        if !process.is_null() {
            unsafe {
                TerminateProcess(process, 1);
                CloseHandle(process);
            }
        }
    }
}

/// Returns whether a registered job still has running processes.
pub fn group_alive(pid: u32) -> bool {
    let mut jobs = jobs().lock().unwrap_or_else(|e| e.into_inner());
    match jobs.get(&pid) {
        Some(job) if active(job) => true,
        Some(_) => {
            jobs.remove(&pid);
            false
        }
        None => alive(pid),
    }
}

/// Returns whether a process is still running.
pub fn alive(pid: u32) -> bool {
    let process = unsafe { OpenProcess(0x00100000, 0, pid) };
    if process.is_null() {
        return io::Error::last_os_error().raw_os_error() == Some(5);
    }
    let running = unsafe { WaitForSingleObject(process, 0) } == 258;
    unsafe { CloseHandle(process) };
    running
}

/// Windows exit statuses do not carry Unix signals.
pub fn signal(_status: ExitStatus) -> Option<i32> {
    None
}

/// Windows has no Unix signal names.
pub fn signal_name(_signal: i32) -> Option<&'static str> {
    None
}

/// Creates a job that kills its members when the last handle closes.
fn make_job(pid: u32) -> Option<OwnedHandle> {
    let job = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
    if job.is_null() {
        return None;
    }
    // SAFETY: CreateJobObjectW returned a new owned handle.
    let job = unsafe { OwnedHandle::from_raw_handle(job) };
    let mut limits: ExtendedLimits = unsafe { std::mem::zeroed() };
    limits.basic.flags = 0x2000;
    let configured = unsafe {
        SetInformationJobObject(
            job.as_raw_handle(),
            9,
            (&limits as *const ExtendedLimits).cast(),
            size_of::<ExtendedLimits>() as u32,
        )
    };
    if configured == 0 {
        return None;
    }
    let process = unsafe { OpenProcess(0x0100 | 1, 0, pid) };
    if process.is_null() {
        return None;
    }
    let assigned = unsafe { AssignProcessToJobObject(job.as_raw_handle(), process) };
    unsafe { CloseHandle(process) };
    (assigned != 0).then_some(job)
}

/// Returns whether a job contains an active process.
fn active(job: &OwnedHandle) -> bool {
    let mut info: Accounting = unsafe { std::mem::zeroed() };
    let ok = unsafe {
        QueryInformationJobObject(
            job.as_raw_handle(),
            1,
            (&mut info as *mut Accounting).cast(),
            size_of::<Accounting>() as u32,
            ptr::null_mut(),
        )
    };
    ok != 0 && info.active != 0
}

#[repr(C)]
struct BasicLimits {
    process_time: i64,
    job_time: i64,
    flags: u32,
    minimum_working_set: usize,
    maximum_working_set: usize,
    active_limit: u32,
    affinity: usize,
    priority: u32,
    scheduling: u32,
}

#[repr(C)]
struct ExtendedLimits {
    basic: BasicLimits,
    io_counters: [u64; 6],
    process_memory: usize,
    job_memory: usize,
    peak_process_memory: usize,
    peak_job_memory: usize,
}

#[repr(C)]
struct Accounting {
    times: [i64; 4],
    faults: u32,
    total: u32,
    active: u32,
    terminated: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
    fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const c_void, size: u32)
    -> i32;
    fn QueryInformationJobObject(
        job: *mut c_void,
        class: i32,
        info: *mut c_void,
        size: u32,
        returned: *mut u32,
    ) -> i32;
    fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    fn TerminateJobObject(job: *mut c_void, code: u32) -> i32;
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
    fn TerminateProcess(process: *mut c_void, code: u32) -> i32;
    fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}
