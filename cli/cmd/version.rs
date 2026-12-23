//! Printing the version: `dwim --version`.

use std::error::Error;

/// Prints dwim's version.
pub fn run() -> Result<(), Box<dyn Error>> {
    println!("dwim {}", env!("CARGO_PKG_VERSION"));
    Ok(())
}
