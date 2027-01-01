This is `dwim`, a coding agent harness in Rust: the agent, the model
(`inkling2-mini`), and the engine that runs it, in one program.

## Building and Running dwim

### Build Commands

- **Build**: `cargo build` creates the debug build at
  `./target/debug/dwim`. It needs only Rust.
- **Run the shell**: `./target/debug/dwim`
- **Answer one prompt and exit**: `./target/debug/dwim "…"`. The reply
  goes to stdout, everything else to stderr.
- **Run without a GPU**: add `--device cpu --context 4096`. It is slow.

Installing, GPU drivers, the weights, and the server are in
`CONTRIBUTING.md`. The benchmarks are in `EVALS.md`.

## Testing

### Running Tests

- **Everything**: `make check` runs the format check, Clippy, the
  tests, the Lean specs (needs `lake`), and the difftests against the
  specs. Run it before a pull request.
- **Tests**: `make test` (nextest, then doc tests), or `cargo test`
  without nextest.
- **One test**: `cargo test <name>`
- **Lint**: `cargo clippy --all-targets -- -D warnings`
- **Format**: `cargo fmt --check`
- **`desktop/`**: `cargo clippy -p dwim-desktop --all-targets -- -D warnings`
  and `cargo test -p dwim-desktop`; on a Mac, `make mac` builds
  `target/Dwim.app`, `make mac-test` tests it and `make mac-fmt` checks
  its format. `make mac-dist` makes the disk image to publish, without
  what is in `App/Driving`. `Dwim --measure DIR`, the program in the
  app, moves over a project's map and prints how long its frames took:
  they have 8 ms. `Dwim --rehearse DIR TEXT PICTURES` asks the agent for
  `TEXT` in the project, which it changes, and leaves a picture of the
  window a second.
- **Code against its Lean spec**: `make difftest-compaction`,
  `make difftest-read`

### Tests for a Part

- **`gpu/`, `inference/`**: `cargo test gpu::` skips absent backends,
  so on a CPU-only machine it passes without checking them. With the
  weights in the cache, run `cargo run --bin difftest model` (GPU
  against CPU) and `cargo test real_model -- --ignored --nocapture`.
- **`providers/`**: run the live endpoint tests in `CONTRIBUTING.md`.
- **`harness/` compaction, `tools/read`**: these have Lean specs in
  `specs/`, and a difftest that checks the code against the spec.

### Writing Tests

A test checks behavior a user or the model would find broken. **Never**
add a test that only pins how the source is written:

- The wording, order, or width of help text, a status line, or any text
  for a person to read. Run `dwim` and read it.
- A table checked against itself or another table: sorted, no duplicates,
  names every entry.
- A value copied from the source, or a one-line function restated as its
  expected value.

If a test can only fail when someone edits text or a table on purpose,
do not write it.

## Code Architecture

### Layering

Two sides meet in `model`: the agent (`harness`, `tools`, `providers`)
and the engine (`server`, `inference`, `gpu`). Neither imports the
other: providers reach the server over a Unix socket. Imports only point
down: a module does not import one above or beside it, and `model`
imports nothing but `sys`. Exception: harness tests run the agent loop
against a scripted model from `inference`.

### Source Organization

One package: `lib.rs` is the library, `cli/` and `testing/difftest/`
are the binaries.

- `cli/` - the `dwim` command: options, and a module in `cmd/` for each
  thing it does
- `agent/` - an agent put together, for every interface and for a program
  that has the library in it: `Settings`, where the model runs, `Agent`,
  and `engine`, the model loaded in the program
- `ui/` - what the interfaces share (config, session settings, the
  worker thread), and `tui/`, the terminal shell, and `gtk/`, the desktop
  interface built with `--features gtk`
- `harness/` - the agent: system prompt (includes this file), tool loop,
  plan, compaction, thinking budget, transcript
- `providers/` - where a session's model runs: `dwim/` is the local
  server's client, `openai/` the chat completions client, with a
  `Dialect` for each host (`openrouter/`, `vercel`, `cerebras`,
  `endpoint/`)
- `server/` - the process that has the model, and its `protocol`
- `inference/` - running the model on this machine: GGUF loading, the
  transformers (`qwen4`, `inkling2`), sampling, downloads
- `model/` - what is known of the model wherever it runs: chat format,
  tokenizer, GGUF header, Hugging Face cache, and a directory for each
  model family
- `tools/` - the tools, one file each; `call` parses a call
- `gpu/` - the `Device` trait: `cpu` is the reference, beside `cuda`,
  `vulkan` (WGSL kernels, compiled by `build.rs`) and `metal`
- `sys/` - what is asked of the operating system: `darwin/`, `linux/`,
  and `unix/` for what both do the same way
- `desktop/` - the desktop apps. `core/` is a package of its own, all but
  the drawing: `project` (parts, files, links and changes, from the files
  and git; a file in `languages/` for each language links are read from),
  `work` (the agent, in a copy of the project that it cannot write outside
  of, and what it did put in the project once it is done), `themes`, `sys`, and `bridge`,
  the messages to the apps: `project` and `work` do not know of each
  other, and git is never run on the copy's own `.git`. `mac/` is the Mac's
  app in Swift: `Map` draws, with a file in `Layers/` for each thing drawn
  on it, `Client` talks to the core, `App` is the windows
- `specs/` - Lean specs, a file for each Rust file they specify
- `evals/` - the benchmark runners
- `third_party/` - references to read, not built

## Commits and Pull Requests

### Commits

- A subject is `area: What changes`, as in `tools: Read only regular
  files`: the area is the directory or module (`sys`, `gpu/vulkan`, `ci`),
  the rest imperative, all within 72 characters.
- It names the things that change, not the intent: `sys: Move libc, mmap
  and dirs callers behind sys/unix`, not `Move what dwim asks of the
  operating system into sys/`.
- The body says why, and what was and was not verified.
- A commit whose change `dwim` made ends with `Generated-by: dwim`.

### Pull Requests

The title is a subject too. The description is mandatory. It is written
for a reader who has not seen the code or the commits and does not know
how the part being changed works, in four parts:

1. **Background**: how the part works today, as far as the problem
   needs it.
2. **Problem**: what is wrong or missing, and why it matters, with the
   case that showed it.
3. **Solution**: what the change does about it, as a whole. When most
   of the files changed are plumbing, say which have the logic.
4. **Results**: numbers for the claims, before and after where there is
   a before, then what was verified and what was not. Say so when a
   claim cannot be measured.

Write it as it would be explained aloud: short sentences, plain words,
a table for before and after. It does not list the commits or retell
their messages. When a pull request changes, rewrite its description to
match.

## Important Development Notes

1. **Run `dwim` before calling a change done.** Ask the model something
   in the shell, and check a one-off prompt too. Tests do not catch a
   reply that ends with nothing to show.
2. **Never `pub(crate)`.** A definition is `pub` or not.
3. **One `use` per crate** with nested paths, grouped `std`, external
   crates, `crate`, separated by blank lines.
4. **A file reads top to bottom**: a function comes before the ones it
   calls, helpers and foreign declarations last.
5. **Code that differs by system goes in `sys/`**, not behind a `cfg`
   where it is used.
6. **Doc comments say what a thing is or does**, in plain sentences.
7. **This file wins** where `BeautifulRust` (`rust-best-practices`,
   `rust-review`) disagrees with it.
