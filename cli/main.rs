mod cmd;
mod opts;
mod stderr;

use std::error::Error;

use dwim::ui::{config, session, tui};

use crate::{
    cmd::{bench, download, once, serve, version},
    config::Config,
    opts::{Command, Opts},
};

fn main() {
    let _console = dwim::sys::terminal::enable();
    let opts = Opts::parse();
    if let Err(e) = run(opts) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(opts: Opts) -> Result<(), Box<dyn Error>> {
    let command = opts.command();
    let config = Config::load()?;
    let settings = opts.settings(&command, &config);
    match command {
        Command::Version => version::run(),
        Command::Download => download::run(&settings),
        Command::Bench => bench::run(&settings),
        Command::Serve => serve::run(&settings),
        Command::Shell => tui::run(settings, opts.thinking, opts.transcript.as_deref()),
        Command::Once(prompt) => {
            once::run(&settings, &prompt, opts.stats, opts.transcript.as_deref())
        }
    }
}
