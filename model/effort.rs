//! How much the model reasons before it replies.

use std::str::FromStr;

/// How much the model reasons before it replies, as its chat template
/// asks for it. The system prompt opens with a line for the effort, and
/// with none for `medium`: Qwen4's template has lines of its own, and
/// Inkling's format takes the line here out of the prompt and writes the
/// effort its own way. Low unless set (medium for Inkling 2 Mini), for
/// the briefest thoughts the template asks for, which a thought ended at
/// the thinking budget cuts short the least.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Xhigh,
    High,
    Medium,
    Low,
}

impl Effort {
    /// The effort as the template, and a host, name it.
    pub fn name(self) -> &'static str {
        match self {
            Effort::Xhigh => "xhigh",
            Effort::High => "high",
            Effort::Medium => "medium",
            Effort::Low => "low",
        }
    }

    /// The line the system prompt opens with for the effort, if any, where
    /// the model's template has none of its own.
    pub const fn instruction(self) -> Option<&'static str> {
        match self {
            Effort::Xhigh => Some(
                "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            ),
            Effort::High => Some(
                "Reasoning effort is set to high. Please think through the task and check key assumptions before the final answer.",
            ),
            Effort::Medium => None,
            Effort::Low => Some(
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            ),
        }
    }
}

impl FromStr for Effort {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "xhigh" => Ok(Effort::Xhigh),
            "high" => Ok(Effort::High),
            "medium" => Ok(Effort::Medium),
            "low" => Ok(Effort::Low),
            _ => Err(format!(
                "unknown reasoning effort '{s}' (expected xhigh, high, medium or low)"
            )),
        }
    }
}
