<h1 align="center"><img src=".github/assets/hero.png" width="40" align="center" alt="dwim logo: a small robot sitting cross-legged, eyes closed, at peace"> dwim</h1>

<p align="center"><b>A coding agent you control.</b></p>

<p align="center">
  <img src="https://dwim.sh/demo.gif" width="720" alt="A dwim session: the user types The tests fail. Fix slugify., the model reads the project, runs the tests and plans the fix in two steps, and replies that both tests pass now and what the bug in slugify.py was">
</p>

<div align="center">

The harness and local inference engine, in one Rust program. Local by
default — no API key and nothing leaves your machine. Cloud on demand to
run inference via provider when you need it.

[![Model: Inkling-2-Mini](https://img.shields.io/badge/Model-Inkling--2--Mini-3ec98a)](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
[![Model: Inkling-2-Small](https://img.shields.io/badge/Model-Inkling--2--Small-3ec98a)](https://openrouter.ai/thinkingmachines/inkling-2-small)
[![Model: Qwen4-35B-A3B](https://img.shields.io/badge/Model-Qwen4--35B--A3B-3ec98a)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
[![Model: Qwen4 Max](https://img.shields.io/badge/Model-Qwen4--Max-3ec98a)](https://openrouter.ai/qwen/qwen4-max)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.md)

</div>

> [!NOTE]
> dwim runs shell commands on your machine as part of its work, so please
> run it in a secure environment such as a sandbox, and keep the code you
> ask it to work on committed or backed up.

## Getting started

To install the latest release:

```console
curl -fsSL https://dwim.sh/install.sh | sh
```

To install the latest development version:

```console
cargo install --git https://github.com/dwim-sh/dwim
```

Or, from a checkout, with the manual page:

```console
make install                     # in ~/.local
make install PREFIX=/usr/local   # system-wide, which may need sudo
```

Either way, the model (17.6 GB) is downloaded on first use into your
Hugging Face cache, where `hf download` and other tools would put it, and
used from there if one of them already did. `dwim --download` fetches it
ahead of time.

Run `dwim` in a project directory to start an interactive shell: type what you
want, and the model reads files, runs commands, and answers. The first time, it
asks where the model should run: on this machine, at a cloud provider, or
on your own server.

```console
dwim
```

Or give the prompt on the command line — dwim answers it and exits, the reply
on stdout and everything else on stderr, so it can be redirected to a file:

```console
dwim "Explain this codebase to me in one sentence." > summary.txt
```

## Features

- **Runs on your machine by default.** Inkling-2-Mini, 26B parameters
  with 3.4B active, on Metal, CUDA or Vulkan. It takes 17.6 GB, so it
  needs 32 GiB of memory.
- **Or in the cloud.** Any model can run at a host instead, such as
  OpenRouter or Vercel's AI Gateway, and a session moves between your
  machine and the cloud without losing the conversation.
- **Or on your own server.** Give `/login` the address of a llama.cpp or
  vLLM server running Inkling 2 or Qwen4, and the session runs there.
- **Your pick of models.** `/model` moves a session between two
  families, each with a model for your machine and a larger one for the
  cloud: Inkling 2 Mini and Small, and Qwen4-35B-A3B and Qwen4 Max.
- **Doesn't ask before running commands.** Run it in a sandbox, such as a
  container or a virtual machine.

## Cheat sheet

**Keys**

| Key | What it does |
| --- | --- |
| Ctrl+O | Expand or fold the work, its steps and calls |
| Ctrl+T | Open the current command |
| Esc | Close details, then interrupt work |
| Ctrl+C | Interrupt work, stop a `!` command, or clear a line |
| Ctrl+D | Exit, on an empty line |
| Enter | Send the message |
| Up/Down | Recall an earlier message, or select a row with details open |

**Commands**

| Command | What it does |
| --- | --- |
| `/model` | Pick the model and where it runs |
| `/provider` | Enable or disable the providers |
| `/login` | Sign in to a provider, or sign out |
| `/verbose` | Show or hide thinking |
| `/compact` | Compact the conversation now |
| `/details` | Expand the work (`/steps` is an alias) |
| `/auto on` | Go on by itself until it is done |
| `/help` | List the commands and keys |

**Flags**

| Flag | What it does |
| --- | --- |
| `--model` | Which of the four models runs |
| `--provider` | Where it runs: local, OpenRouter, Vercel's AI Gateway, Cerebras, or your own server |
| `--device` | `gpu` (default), `cpu`, or the GPU through `cuda`, `vulkan` or `metal` |
| `--context` | Tokens of conversation each session has room for |
| `--download` | Download the model and print its path, then exit |
| `--bench` | Time the model and print tokens a second |
| `--serve` | Run the server in the foreground |
| `--time-limit` | Seconds the work has |
| `--tools` | `separate` (default), or `python` |
| `--stats` | Print where the time went, for a one-shot prompt |

A line starting with `!` runs the rest of it as a shell command: `! ls -la`.
At an empty prompt, `!` switches to shell mode, where every line is a shell
command. Ctrl+C stops the command started last. The
[manual](https://dwim.sh/docs/manual.html) has everything else: every key,
every command, every file the shell keeps.

### Linux desktop interface

Build with GTK 4 development libraries installed (`libgtk-4-dev` on
Debian/Ubuntu, `gtk4-devel` on Fedora):

```console
make install
dwim --gtk
```

`make install` detects GTK through `pkg-config` and includes the desktop
interface when it is available. Use `make install GTK=0` for a terminal-only
build. To run directly from the checkout, use `cargo build --features gtk`
and `./target/debug/dwim --gtk`.

Run it in the working directory. Each window keeps one session in that
directory, shown in its title bar. The conversation has streamed replies,
expandable thinking, grouped tool output, and the model's plan. Enter
sends a message, Shift+Enter adds a line, and Escape stops the current
turn. You can draft the next message while the model works. If the context
fills, a Compact session button makes room to continue the same session.

The GUI uses the same configuration, provider credentials, and model
server as the terminal interface. The usual options work, including
`--model`, `--provider`, `--thinking`, and `--transcript`. A prompt after
`--gtk` starts the conversation once the model is ready. Use `/login` in
the terminal interface to configure a provider, or set its API key in the
environment before launching the GUI.

`cargo build` keeps GTK optional, and `dwim` still opens the TUI.

To install the GTK build with Cargo, use
`cargo install --features gtk --path .`.

## Using dwim as a library

The agent is a Rust library too, with the model and the engine in it, so
a program of your own can have a coding agent without `dwim` installed
beside it:

```toml
[dependencies]
dwim = { git = "https://github.com/dwim-sh/dwim", default-features = false }

# The forward pass is unusably slow unoptimized on the CPU.
[profile.dev.package.dwim]
opt-level = 3
```

```rust
use std::{ops::ControlFlow, path::Path};

use dwim::{
    agent::{Agent, Settings},
    harness::{Event, Transcript},
    model::Model,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let settings = Settings::new(Path::new("."), Model::InklingMini);
    let mut agent = Agent::open(settings, Transcript::none(), |_status| {})?;
    agent.send("What does this project do?", |event| {
        if let Event::Text(text) = event {
            print!("{text}");
        }
        ControlFlow::Continue(())
    })?;
    Ok(())
}
```

The model runs where `dwim` would run it. On your machine, it is loaded in
your program, the first time an agent is opened, and stays loaded while the
program holds the settings or an agent opened with them. The settings also
take tools of your program's own, which the agent calls beside `bash`,
`read` and the rest, and instructions for it.
[`examples/embed.rs`](examples/embed.rs) is a program to start from:

```console
cargo run --release --example embed -- "what does this project do?"
```

## Benchmarks

<img src=".github/assets/swebench.svg" width="46%" align="right" alt="SWE-bench Verified Mini, issues resolved of 50: OpenCode 33, dwim 32. Both with Inkling 2 Mini at OpenRouter, 600 seconds an issue.">

Given the same model and the same 50 issues from SWE-bench Verified, dwim
resolved 32 and OpenCode 33. That is a tie: each benchmark is one run, and
the count moves by a few from one run to the next. Each agent has 600
seconds an issue, and one that runs out is scored on what it had changed by
then: dwim ran out of time on 2 issues and OpenCode on 8, and took half as
long over the 50.

The table has these, and how fast the local model reads a prompt and
writes its reply.

<br clear="right">

| SWE-bench Verified Mini, 50 issues, Inkling 2 Mini | [OpenCode 2.6.4](evals/results/opencode-swebench-mini.md) | [dwim 0.6.0](evals/results/dwim-swebench-mini.md) |
|----------------------------------------------------|---:|---:|
| Issues resolved                                    | 33 | 32 |
| Issues left without a patch                        |  3 |  2 |
| Issues the agent ran out of time on                |  8 |  2 |

| Inkling-2-Mini at four bits, on your machine | Reading a prompt | Writing a reply |
|----------------------------------------------|-----------------:|----------------:|
| NVIDIA DGX Spark                             |    2090 tokens/s |     38 tokens/s |
| MacBook Pro, Apple M5                        |     240 tokens/s |     20 tokens/s |

Measured on the prompt "Summarize this repository in one paragraph".
`dwim --bench` measures both on your machine, at several depths of
context.

## License

This project is licensed under the [MIT license](LICENSE.md).

### Contribution

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in dwim by you, shall be licensed as MIT, without
any additional terms or conditions.
