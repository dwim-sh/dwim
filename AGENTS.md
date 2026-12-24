This is `dwim`, a coding agent harness in Rust: the agent, the model
(`inkling2-mini`, a 17.6 GB Q4_K_XL GGUF), and the engine that runs it,
in one program. One package: `lib.rs` is the library, `cli/` and
`testing/difftest/` are the binaries.

## Building and Running

- **Build**: `cargo build` needs only Rust (debug build, with the model
  and devices optimized). Vulkan WGSL kernels compile to SPIR-V via
  `naga` in `build.rs`; CUDA (NVRTC) and Metal compile from source when
  the device opens. Use `cargo build --release` for long model runs.
- **Install**: `make install` installs a release build and `man/dwim.1`
  into `~/.local`; `make install PREFIX=/usr/local` installs system-wide
  (may need `sudo`); `make uninstall` removes what `make install` put
  there.
- **GPUs**: Metal on macOS; elsewhere an NVIDIA driver with the CUDA
  toolkit's NVRTC library (tried first), or Vulkan 1.1 with
  `VK_KHR_push_descriptor`. `--device cuda` or `--device vulkan` insists
  on one; `--device cpu` runs anywhere, slowly.
- **Weights**: downloaded on first use into `~/.cache/huggingface/hub`
  in the `huggingface_hub` layout (reuses files fetched by `hf download`,
  resumes interrupted downloads). `dwim --download` fetches the model
  ahead of time and prints its path. Honors `HF_HOME`, `HF_HUB_CACHE`,
  `HF_HUB_OFFLINE`, and `HF_ENDPOINT`.
- **Running**: `dwim` opens the interactive shell; `dwim "…"` answers
  one prompt and exits (reply on stdout, everything else on stderr, so
  `dwim "…" 2>/dev/null` gives the reply alone); e.g.
  `dwim --device cpu --context 4096 "what files are here?"`.
- **Server**: `dwim --serve` loads the model. A session starts one when
  none is listening; it exits after 10 minutes without a session, shares
  weights across sessions with per-session KV caches and recurrent states
  for `--sessions` (default 2), and is replaced after a rebuild if idle.
  Logs go to `~/.local/state/dwim/server.log`
  (`~/Library/Application Support/dwim/` on macOS).

## Verifying

CI runs tests, Clippy, and `cargo fmt --check` with the toolchain pinned
in `rust-toolchain.toml`.

- **Test**: `make test` runs tests in parallel via `cargo-nextest`, then
  doc tests with Cargo (GPU kernels are checked against the CPU
  reference); `cargo test` works without nextest. `cargo test gpu::`
  skips absent backends, so it passes on a CPU-only machine without
  checking them.
- **Lint**: `cargo clippy --all-targets -- -D warnings`
- **Format**: `cargo fmt --check`
- **Specs**: `make specs` checks the Lean specs in `specs/` (examples
  and proofs; needs `lake`). `make site` renders them as a web site and
  prints its path.
- **Difftests against specs**: `make difftest-compaction` checks
  compaction against its Lean spec on 10,000 generated conversations
  (tail start, briefing's user messages, transcript path, budgets);
  `make difftest-read` checks `read` against its own on 10,000 generated
  files (page lines, numbering/formatting, file total, cut lines, next
  page start). Search new cases with a random seed:
  - `cargo run --release --bin difftest compaction --random --cases 1000000`
  - `cargo run --release --bin difftest read --random --cases 100000`
  A disagreement shrinks to a minimal case and prints its seed and rerun
  command.
- **All of the above**: `make check` runs `fmt`, `clippy`, `test`,
  `difftest-compaction`, and `difftest-read` (with `specs`) in parallel.
  Uses the CPU count unless `make -jN` or `CHECK_JOBS=N` overrides it;
  `NEXTEST_TEST_THREADS=N` sets nextest concurrency.
- **Line coverage**: `make coverage-test`, `make coverage-compaction`,
  and `make coverage-read` build with `-Cinstrument-coverage` and write
  reports to `.coverage/<subject>/` (needs
  `rustup component add llvm-tools-preview`).
- **Real model** (weights in cache):
  - `cargo test real_model -- --ignored --nocapture` completes a prompt
    and reports speed with and without the drafter.
  - `cargo run --bin difftest model` checks GPU against CPU on chunked
    prompts, token-by-token continuations, and mark/rewind detours. The
    CPU reference is cached in `target/difftest/` and recomputed only
    when CPU or model code changes. `--repeat <n>` reruns the GPU side
    for intermittent bugs.
- **Live endpoints** (streamed answers, tool calls/results, reasoning):
  - Single server:
    `DWIM_TEST_ENDPOINT=http://localhost:8000/v1 cargo test real_endpoint_ -- --ignored --nocapture --test-threads=1`
  - Switching between two servers while keeping the conversation:
    `DWIM_TEST_ENDPOINT=http://localhost:8000/v1 DWIM_TEST_SECOND_ENDPOINT=http://localhost:8080/v1 cargo test real_endpoints_switch -- --ignored --nocapture`
- **Manual check**: before calling a change done, run
  `./target/debug/dwim` in a terminal, ask the model something in the
  shell, and check a one-off prompt too.

## Layout and Layering

`dwim` has two sides that meet in `model`: the agent side (`harness`,
`tools`, `providers`) and the engine side (`server`, `inference`, `gpu`).
Neither side imports the other: providers reach the dwim server over a
Unix socket. Imports only point down — a module does not import one above
or beside it, and `model` imports nothing but `sys`. Exception: harness
tests run the agent loop against a scripted model from `inference`.

- `cli/` - the `dwim` command: options, and `cmd/`, what it does, a
  module each: `once`, `serve`, `bench`, `download`
- `ui/` - the interfaces and what they share: `config` (what is kept in
  `config.json`), `session` (the settings a session runs with, and
  opening it), `worker` (the thread that has the session), `report`
  (what the terminal is told dwim is doing), `units`
  (sizes and counts as text); and `tui/`, the terminal shell `dwim` opens
  (`screen` is its drawing and key handling, `markdown` renders replies,
  and `picker`, `slash`, `view`, `activity` the shell's parts)
- `harness/` - the agent: system prompt (includes this file), tool loop,
  the plan of the work, compaction, thinking budget, transcript
- `providers/` - where a session's model runs: `Provider` is a model
  asked with the whole conversation each time, as a chat API is,
  `conversation` the `Session` the harness holds on one (owning
  `Box<dyn Provider>`), and `keys` API key lookup and storage. `dwim/`
  is the local dwim server over its Unix socket (`client`, `launch`);
  `openai/` is the OpenAI chat completions API client (`Client`,
  `Dialect`, `messages`, `stream`); `openrouter/` (with OAuth `login`),
  `vercel`, `cerebras`, and `endpoint/` (with server `probe`) each
  implement `Dialect`
- `server/` - the process that has the model, and the `protocol` it is
  asked in: a request carries the whole conversation, and the server
  reads only what it has not read of it
- `inference/` - running the model on this machine: `gguf`, `quants`,
  `arch` (which architecture a file is of), `qwen4` (Qwen4-35B-A3B's
  transformer, documented there) and `inkling2` (Inkling 2 Mini's,
  likewise), `loaded` (loading and sizing), `local`, `sampler`, `states`
  (saved system prompts), `fetch` (downloads into the cache)
- `model/` - what is known of the model wherever it runs: `session` (the
  `Session` the harness holds), `chat` (a conversation as a request
  carries it), `format` (the chat format), `tokenizer`, `gguf` (a file's
  header), `hub` (the Hugging Face cache), and a directory for each
  family of models with what is its own: `qwen`, and `inkling` (Inkling
  2 Mini, which `--model inkling2-mini` runs, on Metal, CUDA and
  Vulkan)
- `tools/` - the tools, one file each; `call` parses a call
- `gpu/` - the `Device` trait; `cpu` is the reference, `cuda` (CUDA C
  kernels, compiled by NVRTC when the device opens), `vulkan` (WGSL
  kernels, compiled by `build.rs`), `metal` (MSL kernels), `platform`
  (`Gpu`, whichever of them opens: CUDA before Vulkan), `quant`, `float`
- `sys/` - what is asked of the operating system: `darwin/` and `linux/`
  with the same modules, `unix/` for what both do the same way, all
  re-exported as `sys::memory` and so on
- `evals/` - the benchmarks `dwim` is run over, a directory each with its
  `run.py`: `swebench` (Lite, Verified, Verified Mini), and
  `terminalbench` (Terminal-Bench, with Harbor, `dwim` in each task's
  container); `results/` is the report of each run over a whole
  dataset, and `runs/` what the runs leave, which is not kept in git
- `specs/` - Lean specs of the code, a file for each Rust one they
  specify: the intents, what the part is for, in plain sentences; the
  design as Lean definitions, with examples checked when built; and
  proofs that the design meets the intents; `site/` renders them as a web
  site
- `scripts/` - `release`, and `coverage`
- `man/dwim.1` - the manual page
- `third_party/` - references to read, not built

## Tests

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

## Coding Style

- **Never `pub(crate)`.** A definition is `pub` or not.
- One `use` per crate with nested paths, grouped `std`, external crates,
  `crate`, separated by blank lines.
- Doc comments say what a thing is or does, in plain sentences.
- A file reads top to bottom: a function comes before the ones it calls,
  helpers and foreign declarations last.
- Code that differs by system goes in `sys/`, not behind a `cfg` where it
  is used.
- Where `BeautifulRust` (`rust-best-practices`, `rust-review`) and this
  file disagree, this file wins. `.agents/skills/` also has
  `untangle-codebase` (`/untangle-codebase`).

## Commits and Pull Requests

- A subject is `area: What changes`, as in `tools: Read only regular
  files`: the area is the directory or module (`sys`, `gpu/vulkan`, `ci`),
  the rest imperative, all within 72 characters.
- It names the things that change, not the intent: `sys: Move libc, mmap
  and dirs callers behind sys/unix`, not `Move what dwim asks of the
  operating system into sys/`.
- The body says why, and what was and was not verified.
- A commit whose change `dwim` made ends with `Generated-by: dwim`.
- A pull request's title is a subject too, written the same way.

A pull request's description is mandatory and is written for a reader
who has not seen the code or the commits, and does not know how the
part being changed works. It stands on its own, in four parts:

1. **Background**: how the part being changed works today, as far as
   the problem needs it. A few sentences.
2. **Problem**: what is wrong or missing, and why it matters, with the
   case that showed it.
3. **Solution**: what the change does about it, as a whole. When most
   of the files changed are plumbing, say which have the logic.
4. **Results**: numbers for the claims, such as a benchmark, timings,
   sizes, or tokens, measured before and after where there is a before.
   Then what was verified and what was not. Say so when a claim cannot
   be measured.

Write it as it would be explained aloud: short sentences, plain words,
a number or an example for a claim, a table for before and after.

Leave the details of each change to the commits. A description does not
list the commits, retell their messages, or list every flag and fix. When
a pull request changes, rewrite its description to match.

## Evaluations

Run both benchmarks in a virtual machine, not on a machine you care
about.

### SWE-bench

`evals/swebench/run.py` runs `dwim` over `verified-mini` (50 instances,
default), `verified` (500), or `lite` (300). Needs Docker and `uv` (on
Apple Silicon, x86_64 Docker such as Colima with `--vz-rosetta`).

```
evals/swebench/run.py --instance django__django-11790  # one instance
evals/swebench/run.py --limit 10                       # the first ten
evals/swebench/run.py                                  # all 50
evals/swebench/run.py --dataset lite -- --temperature 0
evals/swebench/run.py --agent opencode                 # another agent
evals/swebench/run.py --pull                           # fetch images
evals/swebench/run.py --gold                           # check scoring
```

- **How it runs**: builds `dwim` (or uses `--binary ~/.local/bin/dwim`
  installed from the commit the run is named for), runs `dwim --shell`
  with commands in a network-less container of the instance's image,
  extracts the patch, and scores it with the official harness in a fresh
  container. Arguments after `--` go to `dwim`. `--help` lists all flags.
- **Outputs & resuming**: writes to `evals/runs/` named for dataset,
  agent, and the last commit touching anything outside `evals/`
  (`manifest.json`, `report.md` with provider/effort/budget/sampling
  read from transcripts, and per-instance `result.json`, `patch.diff`,
  transcript, logs). Full-dataset runs also write
  `evals/results/<agent>-swebench-<dataset>.md` (commit with the change
  it measures). Rerunning the same command resumes: skips finished
  instances, retries non-agent failures, and scores unscored patches.
- **Comparing with `opencode`**: `--agent opencode` runs `opencode`
  (installed and signed in via `opencode auth login`, isolated from your
  home config) on the same model via Vercel AI Gateway unless `--model`
  overrides, with web tools off. Pass `-- --provider vercel` to pin
  `dwim` to the same provider.
- **Validation & images**: run `--gold` once per machine (all gold
  patches should resolve). Sampling is unseeded; run a few times with
  distinct `--run-id` values before reading into small differences.
  `--pull` prefetches images (`--workers N` for parallelism); clean them
  up afterward with `docker image rm`.
- **Risk**: commands run in the container, but the model and its `read`
  and `edit` tools run on the host checkout as you on an untrusted issue.

### Terminal-Bench

`evals/terminalbench/run.py` runs `dwim` via Harbor over Terminal-Bench
4.1 (66 tasks, default) or another `--dataset` (e.g.
`terminal-bench@2.0`). Needs Docker, `uv`, and for local inference
`cargo-zigbuild` and `zig` (Linux only; builds for glibc 2.28).

```
evals/terminalbench/run.py --task fix-git              # one task or glob
evals/terminalbench/run.py --limit 10                  # the first ten
evals/terminalbench/run.py                             # all tasks
evals/terminalbench/run.py --workers 4                 # four at once
evals/terminalbench/run.py --provider openrouter -- --model large
```

- **How it runs**: `dwim` runs inside each task container. For local
  models, the script starts a host `dwim` server with `--workers`
  sessions and mounts the binary (the same build as the server) and
  socket directory into each container. With `--provider <host>`, `dwim`
  calls the host from the container using the env API key and starts no
  server.
- **Outputs & resuming**: writes to `evals/runs/` (`manifest.json`,
  `report.md`, `server.log`, and Harbor's `job/` with per-task
  `result.json` and `agent/` logs/transcripts). Full-dataset runs also
  write `evals/results/dwim-terminal-bench.md`. Rerunning resumes with
  `harbor jobs resume`.
- **Risk**: task containers have network access and some build from
  Dockerfiles that fetch packages.

## Releasing

Version lives in `Cargo.toml`:

```
scripts/release 0.2.0
git push --atomic origin main v0.2.0
```

`scripts/release` updates `Cargo.toml`, `Cargo.lock`, and `man/dwim.1`,
commits `dwim v<version>`, and tags `v<version>` without pushing.
Pushing the tag runs `.github/workflows/release.yml`, which checks the
tag against `Cargo.toml`, builds Apple Silicon macOS and x86-64/ARM64
Linux binaries, and publishes the GitHub release used by
`https://dwim.sh/install.sh`.
