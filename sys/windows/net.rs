//! Windows local stream sockets, using the Winsock AF_UNIX address family.

use std::{
    ffi::c_void,
    io::{self, Read, Write},
    net::Shutdown,
    os::windows::io::{AsRawSocket, FromRawSocket, OwnedSocket},
    path::Path,
    sync::{Arc, OnceLock},
};

/// A connected local stream. Clones share the same socket.
pub struct Stream(Arc<OwnedSocket>);

/// Returns whether the peer has closed the stream.
pub fn connected(stream: &Stream) -> bool {
    let socket = stream.0.as_raw_socket() as usize;
    let mut readable = SocketSet {
        count: 1,
        sockets: [0; 64],
    };
    readable.sockets[0] = socket;
    let timeout = Timeval {
        seconds: 0,
        micros: 0,
    };
    let ready = unsafe {
        select(
            0,
            &mut readable,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &timeout,
        )
    };
    if ready == 0 {
        return true;
    }
    if ready < 0 {
        return false;
    }
    let mut byte = 0u8;
    unsafe { recv(socket, (&raw mut byte).cast(), 1, 2) > 0 }
}

#[repr(C)]
struct SocketSet {
    count: u32,
    sockets: [usize; 64],
}

#[repr(C)]
struct Timeval {
    seconds: i32,
    micros: i32,
}

impl Stream {
    /// Connects to the socket at `path`.
    pub fn connect(path: &Path) -> io::Result<Self> {
        let address = address(path)?;
        let socket = socket_handle()?;
        let result = unsafe {
            connect_socket(
                socket.as_raw_socket() as usize,
                (&address as *const Address).cast(),
                size_of::<Address>() as i32,
            )
        };
        if result != 0 {
            return Err(socket_error());
        }
        Ok(Self(Arc::new(socket)))
    }

    /// Returns another reference to this stream.
    pub fn try_clone(&self) -> io::Result<Self> {
        Ok(Self(self.0.clone()))
    }

    /// Shuts down the requested halves of the stream.
    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        let how = match how {
            Shutdown::Read => 0,
            Shutdown::Write => 1,
            Shutdown::Both => 2,
        };
        let result = unsafe { shutdown_socket(self.0.as_raw_socket() as usize, how) };
        if result == 0 {
            Ok(())
        } else {
            Err(socket_error())
        }
    }
}

impl Read for Stream {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = unsafe {
            recv(
                self.0.as_raw_socket() as usize,
                bytes.as_mut_ptr().cast(),
                bytes.len().min(i32::MAX as usize) as i32,
                0,
            )
        };
        if count < 0 {
            Err(socket_error())
        } else {
            Ok(count as usize)
        }
    }
}

impl Write for Stream {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = unsafe {
            send(
                self.0.as_raw_socket() as usize,
                bytes.as_ptr().cast(),
                bytes.len().min(i32::MAX as usize) as i32,
                0,
            )
        };
        if count < 0 {
            Err(socket_error())
        } else {
            Ok(count as usize)
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A socket listening at a local path.
pub struct Listener(OwnedSocket);

impl Listener {
    /// Binds a local socket at `path`.
    pub fn bind(path: &Path) -> io::Result<Self> {
        let address = address(path)?;
        let socket = socket_handle()?;
        let result = unsafe {
            bind_socket(
                socket.as_raw_socket() as usize,
                (&address as *const Address).cast(),
                size_of::<Address>() as i32,
            )
        };
        if result != 0 {
            return Err(socket_error());
        }
        if unsafe { listen(socket.as_raw_socket() as usize, 128) } != 0 {
            return Err(socket_error());
        }
        Ok(Self(socket))
    }

    /// Yields connections as they arrive.
    pub fn incoming(&self) -> impl Iterator<Item = io::Result<Stream>> + '_ {
        std::iter::from_fn(|| {
            let socket = unsafe {
                accept(
                    self.0.as_raw_socket() as usize,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if socket == usize::MAX {
                Some(Err(socket_error()))
            } else {
                // SAFETY: accept returned a new socket owned by this process.
                let socket = unsafe { OwnedSocket::from_raw_socket(socket as _) };
                Some(Ok(Stream(Arc::new(socket))))
            }
        })
    }
}

/// The Windows sockaddr_un layout.
#[repr(C)]
struct Address {
    family: u16,
    path: [u8; 108],
}

/// Converts a path to the UTF-8 form used by Windows AF_UNIX.
fn address(path: &Path) -> io::Result<Address> {
    let path = path
        .to_str()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid socket path"))?;
    let bytes = path.as_bytes();
    if bytes.len() >= 108 || bytes.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "socket path is too long or contains NUL",
        ));
    }
    let mut address = Address {
        family: 1,
        path: [0; 108],
    };
    address.path[..bytes.len()].copy_from_slice(bytes);
    Ok(address)
}

/// Creates an owned stream socket after initializing Winsock.
fn socket_handle() -> io::Result<OwnedSocket> {
    static STARTED: OnceLock<Result<(), i32>> = OnceLock::new();
    let started = STARTED.get_or_init(|| {
        // WSADATA is smaller than this suitably aligned buffer on both
        // 32-bit and 64-bit Windows. Winsock stays initialized until exit.
        let mut data = [0usize; 128];
        let result = unsafe { WSAStartup(0x0202, data.as_mut_ptr().cast()) };
        if result == 0 { Ok(()) } else { Err(result) }
    });
    if let Err(code) = started {
        return Err(io::Error::from_raw_os_error(*code));
    }
    let socket = unsafe { socket(1, 1, 0) };
    if socket == usize::MAX {
        return Err(socket_error());
    }
    // SAFETY: socket returned a new socket owned by this process.
    Ok(unsafe { OwnedSocket::from_raw_socket(socket as _) })
}

/// Returns the last Winsock error on this thread.
fn socket_error() -> io::Error {
    io::Error::from_raw_os_error(unsafe { WSAGetLastError() })
}

#[link(name = "ws2_32")]
unsafe extern "system" {
    fn select(
        ignored: i32,
        read: *mut SocketSet,
        write: *mut SocketSet,
        except: *mut SocketSet,
        timeout: *const Timeval,
    ) -> i32;
    fn WSAStartup(version: u16, data: *mut c_void) -> i32;
    fn WSAGetLastError() -> i32;
    fn socket(family: i32, kind: i32, protocol: i32) -> usize;
    #[link_name = "bind"]
    fn bind_socket(socket: usize, address: *const c_void, len: i32) -> i32;
    #[link_name = "connect"]
    fn connect_socket(socket: usize, address: *const c_void, len: i32) -> i32;
    fn listen(socket: usize, backlog: i32) -> i32;
    fn accept(socket: usize, address: *mut c_void, len: *mut i32) -> usize;
    fn recv(socket: usize, buffer: *mut c_void, len: i32, flags: i32) -> i32;
    fn send(socket: usize, buffer: *const c_void, len: i32, flags: i32) -> i32;
    #[link_name = "shutdown"]
    fn shutdown_socket(socket: usize, how: i32) -> i32;
}
