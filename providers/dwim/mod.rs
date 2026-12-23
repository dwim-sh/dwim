//! A dwim server, which has the model on this machine: reaching it, and
//! sessions on it, held over its socket.

mod client;
mod launch;

pub use client::{Client, Connection};
pub use launch::{Left, Options, connect, log_path, open, running, same_build, stop, stop_unused};
