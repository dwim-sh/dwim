//! A dwim server, which has the model on this machine: reaching it, and
//! sessions on it, asked over HTTP.

mod client;
mod launch;

pub use client::{Address, Client};
pub use launch::{Left, Options, connect, log_path, open, running, same_build, stop, stop_unused};
