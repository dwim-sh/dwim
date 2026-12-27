//! What is asked of the operating system: a directory copied without
//! copying what is in it, and a program kept from writing outside the
//! directories it is given; and what may keep it from the network. A module for each system, with the same
//! functions.

#[cfg(target_vendor = "apple")]
mod darwin;
#[cfg(not(target_vendor = "apple"))]
mod linux;

#[cfg(target_vendor = "apple")]
pub use darwin::{NETWORK_HINT, clone_dir, confined};
#[cfg(not(target_vendor = "apple"))]
pub use linux::{NETWORK_HINT, clone_dir, confined};

use std::path::PathBuf;

/// Where a confined program can write. Of two that hold a path, the more
/// inner one decides.
pub struct Writable {
    /// What it can write, beside the system's temporary directories.
    pub allowed: Vec<PathBuf>,
    /// What it cannot, even where it is in one it can.
    pub denied: Vec<PathBuf>,
}
