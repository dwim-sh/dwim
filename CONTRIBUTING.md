# Contributing

This guide gives a high-level overview of how `dwim` is structured and how
changes are verified, evaluated, and shipped. For exact commands, flags,
directory layout, coding style, test rules, and commit/PR formats, see
[`AGENTS.md`](AGENTS.md).

## Getting started

Building `dwim` needs nothing beyond Rust: `cargo build` builds a debug
binary (with the model and GPU backends optimized), and `make install`
installs a release build and the manual page.

Running the local model on a GPU uses Metal on macOS, and CUDA or Vulkan
elsewhere, with CPU as a slow fallback. The weights download on first use
into your Hugging Face cache (and reuse files fetched by `hf download`);
`dwim --download` fetches them ahead of time.

With no arguments, `dwim` opens the interactive shell. With a prompt, it
answers and exits — the reply goes to standard output and everything else
(progress, thinking, commands) to standard error, so the reply can be
piped cleanly. Behind the scenes, sessions talk to a shared background
server (`dwim --serve`) that holds the weights, gives each session its own
caches, exits after ten minutes idle, and replaces itself after a rebuild
when no session is attached.

See [`AGENTS.md`](AGENTS.md#building-and-running) for GPU requirements,
install options, environment variables, and log locations.

## Architecture

![The modules of dwim and what each imports](.github/assets/architecture.svg)

`dwim` has two sides that meet in `model`. The agent side is `harness`,
the `tools` it calls, and the `providers` it asks for a reply. The engine
side is `server`, `inference`, and `gpu`. Neither side imports the other:
a provider reaches the `dwim` server over a Unix socket, so the agent
builds and runs without the transformer or a GPU. `model` is what both
sides know of the model (the chat format, the tokenizer, its size), `sys`
is what is asked of the operating system, and `cli` puts it all together.

Every arrow points down, and a new import should too. A module does not
import one above it or beside it, and `model` imports nothing but `sys`.
Tests are the exception: the harness tests run the agent loop against a
scripted model from `inference`.

See [`AGENTS.md`](AGENTS.md#layout-and-layering) for the directory layout.

## Verifying a change

Run `make check` before opening a pull request. It runs formatting,
Clippy, the test suite (using [cargo-nextest](https://nexte.st/docs/installation/),
though plain `cargo test` also works), the Lean specifications in `specs/`
(needs `lake`), and differential tests that check compaction and `read`
against their Lean specs. CI uses the Rust toolchain pinned in
`rust-toolchain.toml`.

When changing inference, GPU kernels, or providers, also run the
real-model tests, GPU-vs-CPU differential test, or live-endpoint tests
as appropriate.

Always run `dwim` itself before calling a change done. The model is easy
to break in ways automated tests do not catch — such as replies that end
with nothing to show — so ask it something in the shell and try a one-off
prompt too.

See [`AGENTS.md`](AGENTS.md#verifying) for every verification command,
coverage, random difftest search, and live-endpoint test flags, and
[`AGENTS.md`](AGENTS.md#tests) for what tests should and should not check.

## Commits and pull requests

The person who commits a change has read it and stands behind it, and the
commit message is theirs. Commit messages say what changed and why in the
imperative, and commits whose change `dwim` made end with
`Generated-by: dwim`.

Every pull request needs a standalone description written for a reader who
has not seen the diff: **Background**, **Problem**, **Solution**, and
**Results** with numbers where possible.

See [`AGENTS.md`](AGENTS.md#coding-style) and
[`AGENTS.md`](AGENTS.md#commits-and-pull-requests) for the full style,
commit, and PR rules.

## Benchmarks

`dwim` is evaluated on two benchmarks, with full-dataset reports committed
under `evals/results/` alongside the changes they measure:

- **[SWE-bench](https://www.swebench.com)** (`evals/swebench/run.py`):
  gives `dwim` real GitHub issues, runs its shell commands in each
  instance's Docker image, and scores the resulting patch with the
  official harness.
- **[Terminal-Bench](https://www.tbench.ai)** (`evals/terminalbench/run.py`):
  runs `dwim` inside task containers with
  [Harbor](https://harborframework.com) and checks the resulting container
  state.

> [!WARNING]
> Run both benchmarks in a virtual machine, not on a machine you care
> about. In SWE-bench, the agent's shell commands run in a container, but
> the model runs on the host and its `read` and `edit` tools work on the
> checkout as you on an untrusted issue. In Terminal-Bench, task
> containers have network access and some build from Dockerfiles that
> fetch packages.

See [`AGENTS.md`](AGENTS.md#evaluations) for datasets, prerequisites,
resuming runs, comparing against `opencode`, and all runner flags.

## Releasing and maintenance

Releases are cut from the version in `Cargo.toml` with `scripts/release`
and published by GitHub Actions when the tag is pushed; see
[`AGENTS.md`](AGENTS.md#releasing) for the exact steps.

Two agent skills help keep the codebase easy for both people and agents
to work in:

- [`untangle-codebase`](https://skill-sets.md/skills/caldoai/skills/untangle-codebase/)
  (installed in `.agents/skills/`, invoked with `/untangle-codebase`)
  refactors across the codebase in one pass to reduce coupling.
- [BeautifulRust](https://github.com/morganlinton/BeautifulRust) provides
  `rust-best-practices` and `rust-review` for idiomatic Rust; where it and
  `AGENTS.md` disagree, `AGENTS.md` wins.
