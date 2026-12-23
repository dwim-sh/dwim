//! A dwim server, which has the model on this machine: reaching it, and
//! sessions on it, held over its socket.

mod launch;
mod remote;

pub use launch::{Left, Options, connect, log_path, running, same_build, stop, stop_unused};
pub use remote::{Connection, Remote};
