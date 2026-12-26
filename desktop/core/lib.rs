//! What the desktop apps share: everything but drawing. An app starts the
//! `dwim-desktop` program and exchanges messages with it.
//!
//! `project` says what a project is made of and what changed in it, and
//! `bridge` puts that in the messages the apps read. `project` knows
//! nothing of the messages, nor of who asks. `themes` has the colours.

pub mod bridge;
pub mod project;
pub mod themes;
