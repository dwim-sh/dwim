//! Operating system interfaces.
//!
//! Platform implementations are re-exported here. Code common to Unix
//! targets lives in `unix`.

#[cfg(target_vendor = "apple")]
mod darwin;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(unix)]
mod unix;
#[cfg(windows)]
mod windows;

#[cfg(target_vendor = "apple")]
pub use darwin::{browser, clipboard, memory};
#[cfg(target_os = "linux")]
pub use linux::{browser, clipboard, memory};

#[cfg(unix)]
pub use unix::{dirs, fs, mmap, net, process, terminal, user};
#[cfg(windows)]
pub use windows::{browser, clipboard, dirs, fs, memory, mmap, net, process, terminal, user};
