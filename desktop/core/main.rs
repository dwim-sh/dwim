//! `dwim-desktop map DIR [SINCE]` prints the map of the project in `DIR`,
//! with what changed in it since the commit `SINCE`, as one message, and
//! `dwim-desktop themes` the colour themes.

use std::{env, error::Error, path::Path, process::ExitCode};

use dwim_desktop::{bridge::Message, project, themes};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let printed = match args[..] {
        ["map", dir] => map(dir, "HEAD"),
        ["map", dir, since] => map(dir, since),
        ["themes"] => themes(),
        _ => Err("usage: dwim-desktop map DIR [SINCE] | themes".into()),
    };
    match printed {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn map(dir: &str, since: &str) -> Result<(), Box<dyn Error>> {
    print(&Message::Map(project::map(Path::new(dir), since)?))
}

fn themes() -> Result<(), Box<dyn Error>> {
    print(&Message::Themes {
        themes: themes::all()?,
    })
}

fn print(message: &Message) -> Result<(), Box<dyn Error>> {
    println!("{}", message.line()?);
    Ok(())
}
