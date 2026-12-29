//! The terminal the program runs in.

use std::{
    ffi::c_void,
    fs::File,
    io::{self, Stdout},
    os::windows::io::AsHandle,
};

/// Restores console settings when dropped.
pub struct Console {
    modes: Vec<(*mut c_void, u32)>,
    code_page: Option<u32>,
}

/// Enables virtual terminal output and UTF-8 on console streams.
pub fn enable() -> Console {
    let mut console = Console {
        modes: Vec::new(),
        code_page: None,
    };
    let mut attached = false;
    for stream in [-11i32, -12] {
        let handle = unsafe { GetStdHandle(stream) };
        let mut mode = 0;
        if unsafe { GetConsoleMode(handle, &mut mode) } == 0 {
            continue;
        }
        attached = true;
        if mode & 4 == 0 && unsafe { SetConsoleMode(handle, mode | 1 | 4) } != 0 {
            console.modes.push((handle, mode));
        }
    }
    if attached {
        let page = unsafe { GetConsoleOutputCP() };
        if page != 0 && page != 65001 && unsafe { SetConsoleOutputCP(65001) } != 0 {
            console.code_page = Some(page);
        }
    }
    console
}

impl Drop for Console {
    fn drop(&mut self) {
        if let Some(page) = self.code_page {
            unsafe { SetConsoleOutputCP(page) };
        }
        for &(handle, mode) in self.modes.iter().rev() {
            unsafe { SetConsoleMode(handle, mode) };
        }
    }
}

/// Returns a duplicate of standard output for unbuffered writes.
pub fn unbuffered(stdout: &Stdout) -> io::Result<File> {
    Ok(File::from(stdout.as_handle().try_clone_to_owned()?))
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetStdHandle(stream: i32) -> *mut c_void;
    fn GetConsoleMode(handle: *mut c_void, mode: *mut u32) -> i32;
    fn SetConsoleMode(handle: *mut c_void, mode: u32) -> i32;
    fn GetConsoleOutputCP() -> u32;
    fn SetConsoleOutputCP(page: u32) -> i32;
}
