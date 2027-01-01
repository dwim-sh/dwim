# Contributing

How `dwim` is built, run, verified, and shipped. The rules for code,
tests, commits, and pull requests are in [`AGENTS.md`](AGENTS.md), which
`dwim` and other agents read too; the benchmarks are in
[`EVALS.md`](EVALS.md).

## Building and running

- **Build**: `cargo build` needs only Rust (debug build, with the model
  and devices optimized). Vulkan WGSL kernels compile to SPIR-V via
  `naga` in `build.rs`; CUDA (NVRTC) and Metal compile from source when
  the device opens. Use `cargo build --release` for long model runs.
- **Install**: `make install` installs a release build and `man/dwim.1`
  into `~/.local`; `make install PREFIX=/usr/local` installs system-wide
  (may need `sudo`); `make uninstall` removes what `make install` put
  there.
- **GTK interface**: optional, in `ui/gtk`. With GTK 4's development
  libraries installed, `make install` finds them with `pkg-config` and
  includes it; `GTK=0` leaves it out. For development, build with
  `cargo build --features gtk` and run `./target/debug/dwim --gtk`. Its
  widget tests need a display: `xvfb-run -a cargo test --features gtk
  ui::gtk` on Linux without one.
- **GPUs**: Metal on macOS; elsewhere an NVIDIA driver with the CUDA
  toolkit's NVRTC library (tried first), or Vulkan 1.1 with
  `VK_KHR_push_descriptor`. `--device cuda` or `--device vulkan` insists
  on one; `--device cpu` runs anywhere, slowly.
- **Weights**: `inkling2-mini` is a 17.6 GB Q4_K_XL GGUF, downloaded on
  first use into `~/.cache/huggingface/hub` in the `huggingface_hub`
  layout (reuses files fetched by `hf download`, resumes interrupted
  downloads). `dwim --download` fetches the model ahead of time and
  prints its path. Honors `HF_HOME`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE`,
  and `HF_ENDPOINT`.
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

## Architecture

![The modules of dwim and what each imports](.github/assets/architecture.svg)

`dwim` has two sides that meet in `model`. The agent side is `harness`,
the `tools` it calls, and the `providers` it asks for a reply. The engine
side is `server`, `inference`, and `gpu`. Neither side imports the other:
a provider reaches the `dwim` server over a Unix socket, so the agent
builds and runs without the transformer or a GPU. `model` is what both
sides know of the model (the chat format, the tokenizer, its size), `sys`
is what is asked of the operating system, and `agent` puts it all
together, for `ui`, `cli`, and any program that has the library in it.

Every arrow points down, and a new import should too. A module does not
import one above it or beside it, and `model` imports nothing but `sys`.
Tests are the exception: the harness tests run the agent loop against a
scripted model from `inference`.

See [`AGENTS.md`](AGENTS.md#source-organization) for what each directory holds.

## Verifying a change

Run `make check` before opening a pull request. It runs `fmt`, `clippy`,
`test`, `difftest-compaction`, and `difftest-read` (with `specs`) in
parallel. CI runs tests, Clippy, and `cargo fmt --check` with the
toolchain pinned in `rust-toolchain.toml`.

- **Test**: `make test` runs tests in parallel via
  [cargo-nextest](https://nexte.st/docs/installation/), then doc tests
  with Cargo (GPU kernels are checked against the CPU reference);
  `cargo test` works without nextest. `cargo test gpu::` skips absent
  backends, so it passes on a CPU-only machine without checking them.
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
- **Jobs**: `make check` uses the CPU count unless `make -jN` or
  `CHECK_JOBS=N` overrides it; `NEXTEST_TEST_THREADS=N` sets nextest
  concurrency.
- **Line coverage**: `make coverage-test`, `make coverage-compaction`,
  and `make coverage-read` build with `-Cinstrument-coverage` and write
  reports to `.coverage/<subject>/` (needs
  `rustup component add llvm-tools-preview`).
- **Real model** (weights in cache), after a change to inference or GPU
  kernels:
  - `cargo test real_model -- --ignored --nocapture` completes a prompt
    and reports speed with and without the drafter.
  - `cargo run --bin difftest model` checks GPU against CPU on chunked
    prompts, token-by-token continuations, and mark/rewind detours. The
    CPU reference is cached in `target/difftest/` and recomputed only
    when CPU or model code changes. `--repeat <n>` reruns the GPU side
    for intermittent bugs.
- **Live endpoints** (streamed answers, tool calls/results, reasoning),
  after a change to providers:
  - Single server:
    `DWIM_TEST_ENDPOINT=http://localhost:8000/v1 cargo test real_endpoint_ -- --ignored --nocapture --test-threads=1`
  - Switching between two servers while keeping the conversation:
    `DWIM_TEST_ENDPOINT=http://localhost:8000/v1 DWIM_TEST_SECOND_ENDPOINT=http://localhost:8080/v1 cargo test real_endpoints_switch -- --ignored --nocapture`

Always run `dwim` itself before calling a change done. The model is easy
to break in ways automated tests do not catch — such as replies that end
with nothing to show — so ask it something in the shell and try a one-off
prompt too.

## Commits and pull requests

The person who commits a change has read it and stands behind it, and the
commit message is theirs. The subject, body, and pull request description
rules are in [`AGENTS.md`](AGENTS.md#commits-and-pull-requests), the
coding style in [`AGENTS.md`](AGENTS.md#important-development-notes), and what a test
should and should not check in [`AGENTS.md`](AGENTS.md#writing-tests).

## Benchmarks

`dwim` is evaluated on [SWE-bench](https://www.swebench.com) and
[Terminal-Bench](https://www.tbench.ai), with full-dataset reports
committed under `evals/results/` alongside the changes they measure.
[`EVALS.md`](EVALS.md) has how to run them. Run both in a virtual
machine, not on a machine you care about.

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

### The Mac app

The app is published on its own, as a disk image signed with a Developer
ID and notarized by Apple. It cannot be in the Mac App Store: an app there
has to be in the App Sandbox, where it could not run the user's own
compilers and tests or confine the agent with `sandbox-exec`.

Once, on the Mac that publishes:

1. Join the [Apple Developer Program](https://developer.apple.com/programs/).
   Its Account Holder creates a **Developer ID Application** certificate
   and adds it to the keychain. `security find-identity -v -p codesigning`
   shows its name. Keep a backup of its private key.
2. Make an app-specific password at <https://account.apple.com> and keep
   it in the keychain, where `dwim` is the name of the profile. It asks for
   the password:

   ```
   xcrun notarytool store-credentials dwim --apple-id EMAIL --team-id TEAM
   ```

For each release, set the version in `desktop/core/Cargo.toml`, which is
the app's too and has to go up, run `cargo update --workspace`, commit, and:

```
DWIM_SIGN_IDENTITY="Developer ID Application: NAME (TEAM)" \
DWIM_NOTARY_PROFILE=dwim make mac-dist
```

It leaves `target/Dwim-<version>.dmg` and its checksum. Before publishing,
download the image with a browser on another Mac, or a new account, and go
through [`desktop/mac/TRYING.md`](desktop/mac/TRYING.md): a file that was
not downloaded is not checked by Gatekeeper. Without the two variables,
`make mac-dist` makes an image that is only to try on this Mac.

The bundle identifier, `sh.dwim.desktop`, is what macOS keeps settings and
permissions by: it does not change once the app is published.

The icon is drawn from the layers in `desktop/mac/Icon`. They are 1024
points, to the edges and without the rounded shape, as Apple's
[guidelines](https://developer.apple.com/design/human-interface-guidelines/app-icons)
ask, so Icon Composer can take them for the dark and tinted icons of
macOS 26. That needs Xcode and is not done yet.

## Maintenance

Two agent skills help keep the codebase easy for both people and agents
to work in:

- [`untangle-codebase`](https://skill-sets.md/skills/caldoai/skills/untangle-codebase/)
  (installed in `.agents/skills/`, invoked with `/untangle-codebase`)
  refactors across the codebase in one pass to reduce coupling.
- [BeautifulRust](https://github.com/morganlinton/BeautifulRust) provides
  `rust-best-practices` and `rust-review` for idiomatic Rust; where it and
  `AGENTS.md` disagree, `AGENTS.md` wins.
