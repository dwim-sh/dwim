//! Read-only memory-mapped files on Windows.

use std::{ffi::c_void, fs::File, io, ops::Deref, os::windows::io::AsRawHandle, ptr, slice};

/// A read-only mapping of the first `len` bytes of a file.
pub struct Map {
    ptr: *const u8,
    len: usize,
}

// SAFETY: the view is read-only and remains mapped until the owner is dropped.
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

impl Map {
    /// Maps the first `len` bytes of `file` for reading.
    pub fn new(file: &File, len: usize, _opts: MmapOpts) -> io::Result<Self> {
        if len == 0 || len as u64 > file.metadata()?.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid mapping length",
            ));
        }
        // PAGE_READONLY and FILE_MAP_READ give the same read-only view for
        // both sharing modes.
        let mapping =
            unsafe { CreateFileMappingW(file.as_raw_handle(), ptr::null(), 2, 0, 0, ptr::null()) };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = unsafe { MapViewOfFile(mapping, 4, 0, 0, len) };
        let error = view.is_null().then(io::Error::last_os_error);
        unsafe { CloseHandle(mapping) };
        match error {
            Some(error) => Err(error),
            None => Ok(Self {
                ptr: view.cast(),
                len,
            }),
        }
    }
}

impl AsRef<[u8]> for Map {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl Deref for Map {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: the view is readable for `len` bytes until drop.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        unsafe { UnmapViewOfFile(self.ptr.cast()) };
    }
}

/// How a file is mapped.
#[derive(Clone, Copy, Debug, Default)]
pub struct MmapOpts {
    /// Whether changes are shared. Views are always read-only.
    pub shared: bool,
}

/// Returns the system page size.
pub fn page() -> usize {
    let mut info: SystemInfo = unsafe { std::mem::zeroed() };
    unsafe { GetSystemInfo(&mut info) };
    info.page_size as usize
}

#[repr(C)]
struct SystemInfo {
    architecture: u32,
    page_size: u32,
    minimum_address: *mut c_void,
    maximum_address: *mut c_void,
    active_mask: usize,
    processors: u32,
    processor_type: u32,
    allocation_granularity: u32,
    processor_level: u16,
    processor_revision: u16,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        file: *mut c_void,
        attributes: *const c_void,
        protection: u32,
        maximum_high: u32,
        maximum_low: u32,
        name: *const u16,
    ) -> *mut c_void;
    fn MapViewOfFile(
        mapping: *mut c_void,
        access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes: usize,
    ) -> *mut c_void;
    fn UnmapViewOfFile(view: *const c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
    fn GetSystemInfo(info: *mut SystemInfo);
}
