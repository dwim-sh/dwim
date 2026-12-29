//! Physical memory on Windows.

use std::{error::Error, mem::size_of};

/// The GPU checks its own memory when it opens.
pub fn check() -> Result<(), Box<dyn Error>> {
    Ok(())
}

/// Returns total physical memory in bytes.
pub fn total() -> Option<u64> {
    status().map(|status| status.total_phys)
}

/// Returns available physical memory in bytes.
pub fn available() -> Option<u64> {
    status().map(|status| status.avail_phys)
}

/// Reads the system's current memory status.
fn status() -> Option<MemoryStatus> {
    let mut status: MemoryStatus = unsafe { std::mem::zeroed() };
    status.length = size_of::<MemoryStatus>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

#[repr(C)]
struct MemoryStatus {
    length: u32,
    load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended_virtual: u64,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
}
