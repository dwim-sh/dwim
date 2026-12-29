//! The current user.

use std::env;

/// Returns a stable identifier for naming this user's local server socket.
pub fn id() -> u32 {
    let name = format!(
        "{}\\{}",
        env::var("USERDOMAIN").unwrap_or_default(),
        env::var("USERNAME").unwrap_or_default()
    );
    name.to_lowercase()
        .bytes()
        .fold(2_166_136_261, |hash, byte| {
            (hash ^ u32::from(byte)).wrapping_mul(16_777_619)
        })
}
