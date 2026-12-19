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
want, and the model reads files, runs commands, and answers.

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
