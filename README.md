<div align="center">
  <img src=".github/assets/hero.png" width="200" alt="dwim logo: a small robot sitting cross-legged, eyes closed, at peace">

# dwim

*Do what I mean.*

**A coding agent you control.**

The harness and local inference engine, in one Rust program. Local by
default — no API key and nothing leaves your machine. Cloud on demand to
run inference via provider when you need it.

[![Model: Inkling-2-Mini](https://img.shields.io/badge/Model-Inkling--2--Mini-3ec98a)](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
[![Model: Inkling-2-Small](https://img.shields.io/badge/Model-Inkling--2--Small-3ec98a)](https://openrouter.ai/thinkingmachines/inkling-2-small)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.md)

</div>

> [!NOTE]
> dwim runs shell commands on your machine as part of its work, so please
> run it in a secure environment such as a sandbox, and keep the code you
> ask it to work on committed or backed up.

## Installation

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

## Features

- **Runs on your machine by default.** Inkling-2-Mini, 26B parameters
  with 3.4B active, on Metal, CUDA or Vulkan. It takes 17.6 GB, so it
  needs 32 GiB of memory.
- **Or in the cloud.** Any model can run at a host instead, such as
  OpenRouter or Vercel's AI Gateway, and a session moves between your
  machine and the cloud without losing the conversation.
- **Or on your own server.** Give `/login` the address of a llama.cpp or
  vLLM server running Inkling 2, Qwen4 or Qwen3.8, and the session runs
  there.
- **Your pick of models.** `/model` moves a session between three
  families, each with a model for your machine and a larger one for the
  cloud: Inkling 2 Mini and Small, Qwen4-35B-A3B and Qwen4 Max, and
  Qwen3.8-27B and Qwen3.8-2.4T-A95B.
- **Doesn't ask before running commands.** Run it in a sandbox, such as a
  container or a virtual machine.

## Using dwim

Run `dwim` in a project directory. It opens a shell: type what you want, and
the model reads files, runs commands, and answers.
Page Up/Down or the mouse wheel scroll through the conversation while the
input stays at the bottom. Ctrl+End returns to the latest output.
Drag with the mouse to select text and copy it to the clipboard.
Work appears in one area above the input. Before there are steps, it shows
the current command. Once there are steps, the current step leads and its
command appears underneath. Running shell commands stay yellow and show
their last five output lines. Finished calls fold, including failed
attempts; their exit status and output remain available in details.
During exploration, the latest call's preview stays visible while the
model reads its result. Replies always appear, with verbose mode off too.
The current state—thinking, running a tool, or writing a reply—stays on
one line above the input, outside the scrollable work details.

Press Ctrl+O, click “Ctrl+O details”, or type `/details` to expand the work.
Open a step to see its calls, and a call to read its retained output.
Ctrl+T opens the current command directly; Up/Down selects rows and Enter
expands or folds them. Esc closes details before interrupting work. Your
draft stays intact. `/verbose` shows or hides thinking.

Finished work folds into one record in the conversation. Its steps and
output remain available when you start another task. If you are inspecting
output when it finishes, the view stays open until you close it.

<div align="center">
  <img src="https://dwim.sh/demo.gif" width="720" alt="A dwim session: the user types Hello!, the model thinks, and replies that it is in the dwim project and asks what to work on">
</div>

To ask one thing and exit, give the prompt on the command line:

```console
dwim "Explain this codebase to me in one sentence."
```

The [docs](https://dwim.sh/docs/) have the rest.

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

## Benchmarks

<img src=".github/assets/swebench.svg" width="46%" align="right" alt="SWE-bench Verified Mini, issues resolved of 50: dwim 32, OpenCode 26. Both with Qwen3.8-27B at Vercel's AI Gateway, 600 seconds an issue.">

The agent matters as much as the model. Given the same model and the same
50 issues from SWE-bench Verified, dwim resolved 32 and OpenCode 26. Most
of the difference is in the runs that end with nothing: OpenCode left 14
issues without a patch and ran out of time on 8, and dwim 1 and 1.

The table has these, and how fast the local model reads a prompt and
writes its reply. Each benchmark is one run, and the count moves by a few
from one run to the next.

<br clear="right">

| SWE-bench Verified Mini, 50 issues, Qwen3.8-27B | [OpenCode 1.19.6](evals/results/opencode-swebench-mini.md) | [dwim 0.3.0](evals/results/dwim-swebench-mini.md) |
|-------------------------------------------------|---:|---:|
| Issues resolved                                 | 26 | 32 |
| Issues left without a patch                     | 14 |  1 |
| Issues the agent ran out of time on             |  8 |  1 |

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
