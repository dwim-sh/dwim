mod cmd;
mod markdown;
mod opts;
mod stderr;
mod tui;
mod units;

use std::error::Error;

use dwim::ui::{config, session};

use crate::{
    cmd::{bench, download, once, serve, shell},
    config::Config,
    opts::{Command, Opts},
};

fn main() {
    let opts = Opts::parse();
    if let Err(e) = run(opts) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(opts: Opts) -> Result<(), Box<dyn Error>> {
    let command = opts.command();
    let session = matches!(command, Command::Shell | Command::Once(_));
    let config = if session {
        Config::load()?
    } else {
        Config::default()
    };
    let mut settings = opts.settings(&config);
    if session
        && let Some(note) = session::follow_server(
            &mut settings,
            opts.model.is_some(),
            opts.reasoning_effort.is_some(),
        )
    {
        eprintln!("{note}");
    }
    match command {
        Command::Version => {
            println!("dwim {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Download => download::run(&settings),
        Command::Bench => bench::run(&settings),
        Command::Serve => serve::run(&settings),
        Command::Shell => shell::run(settings, opts.thinking, opts.transcript.as_deref()),
        Command::Once(prompt) => {
            once::run(&settings, &prompt, opts.stats, opts.transcript.as_deref())
        }
    }
}
