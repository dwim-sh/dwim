//! What the desktop apps share: everything but drawing. An app starts the
//! `dwim-desktop` program and exchanges messages with it.
//!
//! `project` says what a project is made of and what changed in it. `work`
//! has the agent do something in a copy of a project. Neither knows of the
//! other, nor of the messages: `bridge` puts what both say in the messages
//! the apps read. `folder` lets both take one that is not in git. `prose`
//! reads what the agent writes, `themes` has the colours, and `sys` what
//! differs by operating system.

pub mod bridge;
pub mod folder;
pub mod project;
pub mod prose;
pub mod sys;
pub mod themes;
pub mod work;
