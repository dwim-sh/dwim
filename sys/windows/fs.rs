//! File operations with Windows security descriptors.

use std::{
    ffi::c_void,
    fs::{self, File},
    io,
    os::windows::{ffi::OsStrExt, io::FromRawHandle},
    path::Path,
    ptr,
};

/// Opens a file for writing with access limited to its owner and SYSTEM.
pub fn create_private(path: &Path) -> io::Result<File> {
    let security = Security::new()?;
    let path = wide(path);
    // GENERIC_WRITE, shared read/write/delete, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL.
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            0x40000000,
            7,
            &security.attributes(),
            2,
            0x80,
            ptr::null_mut(),
        )
    };
    if handle as isize == -1 {
        Err(io::Error::last_os_error())
    } else {
        // SAFETY: CreateFileW returned a new owned handle.
        Ok(unsafe { File::from_raw_handle(handle) })
    }
}

/// Creates missing directories with access limited to their owner and SYSTEM.
pub fn create_private_dir(path: &Path) -> io::Result<()> {
    if path.is_dir() {
        return Ok(());
    }
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        create_private_dir(parent)?;
    }
    let security = Security::new()?;
    let wide = wide(path);
    if unsafe { CreateDirectoryW(wide.as_ptr(), &security.attributes()) } != 0 {
        Ok(())
    } else {
        let error = io::Error::last_os_error();
        if path.is_dir() { Ok(()) } else { Err(error) }
    }
}

/// Creates a symbolic link to a file or directory.
pub fn symlink(target: &Path, path: &Path) -> io::Result<()> {
    let resolved = path.parent().unwrap_or_else(|| Path::new(".")).join(target);
    if resolved.is_dir() {
        std::os::windows::fs::symlink_dir(target, path)
    } else {
        std::os::windows::fs::symlink_file(target, path)
    }
}

/// Links a cached file into a snapshot. Hard links work without the
/// symlink privilege required by some Windows installations.
pub fn link_file(target: &Path, path: &Path) -> io::Result<()> {
    match std::os::windows::fs::symlink_file(target, path) {
        Ok(()) => Ok(()),
        Err(_) => fs::hard_link(
            path.parent().unwrap_or_else(|| Path::new(".")).join(target),
            path,
        ),
    }
}

/// Windows determines executability from the file type.
pub fn make_executable(_path: &Path) -> io::Result<()> {
    Ok(())
}

/// Windows does not have Unix read permission bits.
pub fn set_readable(_path: &Path, readable: bool) -> io::Result<()> {
    if readable {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Unix read permissions are unavailable",
        ))
    }
}

/// A security descriptor granting full access to the owner and SYSTEM.
struct Security(*mut c_void);

impl Security {
    fn new() -> io::Result<Self> {
        let sddl: Vec<u16> = "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)"
            .encode_utf16()
            .chain(Some(0))
            .collect();
        let mut descriptor = ptr::null_mut();
        if unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl.as_ptr(),
                1,
                &mut descriptor,
                ptr::null_mut(),
            )
        } == 0
        {
            Err(io::Error::last_os_error())
        } else {
            Ok(Self(descriptor))
        }
    }

    fn attributes(&self) -> SecurityAttributes {
        SecurityAttributes {
            length: size_of::<SecurityAttributes>() as u32,
            descriptor: self.0,
            inherit: 0,
        }
    }
}

impl Drop for Security {
    fn drop(&mut self) {
        unsafe { LocalFree(self.0) };
    }
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

#[repr(C)]
struct SecurityAttributes {
    length: u32,
    descriptor: *mut c_void,
    inherit: i32,
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
        text: *const u16,
        revision: u32,
        descriptor: *mut *mut c_void,
        size: *mut u32,
    ) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileW(
        path: *const u16,
        access: u32,
        share: u32,
        attributes: *const SecurityAttributes,
        disposition: u32,
        flags: u32,
        template: *mut c_void,
    ) -> *mut c_void;
    fn CreateDirectoryW(path: *const u16, attributes: *const SecurityAttributes) -> i32;
    fn LocalFree(handle: *mut c_void) -> *mut c_void;
}
