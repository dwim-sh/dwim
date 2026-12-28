//! The `skill` tool: loads a skill's instructions by name from the skills
//! listed in the system prompt.

use serde_json::Value;

use crate::{
    skills::{self, Skill},
    tools::{Parameter, Signature, Tool, required, string},
};

pub const NAME: &str = "skill";

pub const TOOL: Tool = Tool {
    name: NAME,
    signature,
    changes: false,
    describe,
    run: |tools, arguments| run(&tools.skills, arguments),
};

fn signature() -> Signature {
    Signature {
        description: "Load a skill's instructions by name, from the skills listed in the system prompt, when the task matches the skill's description or the user names it. Follow the instructions it returns; a path in them is relative to the skill's directory, which the result names.".to_string(),
        parameters: vec![Parameter::string("name", "The skill's name, as listed.")],
    }
}

/// How a call reads on screen: the skill's name, as given.
fn describe(arguments: &Value) -> Option<String> {
    string(arguments, "name").map(str::to_string)
}

/// Loads the skill named in `arguments` from `skills`.
fn run(skills: &[Skill], arguments: &Value) -> Result<String, String> {
    let name = required(arguments, NAME, "name")?;
    let skill = skills
        .iter()
        .find(|skill| skill.name == name)
        .ok_or_else(|| {
            format!("no skill called '{name}'; the skills are listed in the system prompt")
        })?;
    skills::load(skill)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use crate::{
        skills,
        tools::{ToolCall, Tools, Toolset, describe},
    };

    #[test]
    fn loads_a_skill() {
        let dir = std::env::temp_dir().join(format!("dwim-skill-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        let skill_dir = dir.join(".agents/skills/demo");
        fs::create_dir_all(skill_dir.join("scripts")).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: demo\ndescription: A demo.\n---\nDo the demo.\n",
        )
        .unwrap();
        fs::write(skill_dir.join("scripts/run.sh"), "").unwrap();

        let mut tools = Tools::new(&dir);
        let call = ToolCall::parse(r#"{"name": "skill", "arguments": {"name": "demo"}}"#).unwrap();
        assert!(tools.run(&call).starts_with("error: unknown tool 'skill'"));

        tools.set_skills(skills::find(&dir).skills);
        for set in [Toolset::Separate, Toolset::Python] {
            tools.set_toolset(set);
            let output = tools.run(&call);
            assert!(output.starts_with("<skill name=\"demo\" directory="));
            assert!(output.contains("Do the demo.\n</skill>"));
            assert!(output.ends_with("Files there besides SKILL.md: scripts/"));
            assert!(!tools.changes(&call));
        }

        let nope = ToolCall::parse(r#"{"name": "skill", "arguments": {"name": "nope"}}"#).unwrap();
        assert!(
            tools
                .run(&nope)
                .starts_with("error: no skill called 'nope'")
        );
        assert_eq!(describe(&call), "demo");
        fs::remove_dir_all(&dir).unwrap();
    }
}
