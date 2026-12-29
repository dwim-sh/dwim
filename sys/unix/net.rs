//! Unix domain sockets.

pub use std::os::unix::net::{UnixListener as Listener, UnixStream as Stream};

use std::os::unix::io::AsRawFd;

/// Returns whether the peer has closed the stream.
pub fn connected(stream: &Stream) -> bool {
    let mut byte = 0u8;
    let count = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            (&raw mut byte).cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    count > 0
        || count < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::WouldBlock
}
