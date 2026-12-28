# dwim Changelog

## [0.6.5] - 2026-12-28

### Added

- ui/tui: Select and copy text from the prompt (#351)

## [0.6.4] - 2026-12-27

### Added

- ui: Hand the mouse back to the terminal on right-click (#350)

### Changed

- docs: Move evals to EVALS.md and reference detail to CONTRIBUTING.md (#348)
- docs: Consolidate AGENTS.md and CONTRIBUTING.md (#347)
- providers: Rename completions to openai (#345)
- cli: Move --version into cmd/version.rs (#344)
- cli: Report what the endpoint serves in once and the shell, not main (#343)
- cli: Load one config for every command (#342)

## [0.6.3] - 2026-12-23

### Added

- ui: Ask to stop the dwim server when the shell exits (#339)

### Changed

- ci: Cancel superseded runs and bound job timeouts (#338)
- providers: Clean up the providers module (#337)

### Removed

- gpu: Remove the unused gated_update kernels (#331)

## [0.6.2] - 2026-12-19

### Added

- ui/tui: Open on a welcome the first time dwim is run (#328)
- ui: Keep the /model pick in config.json and start sessions on it (#324)
- ui: Report status, progress and title to the terminal (#323)
- specs: Add Lean specification and difftest for the read tool (#321)
- THREAT: Add a threat model (#318)

### Changed

- evals: Run SWE-bench with Inkling 2 Mini against opencode 2.6.4 (#325)

### Fixed

- cli/once: Print no control characters to a terminal (#320)
- inference: Check downloads against their pinned digests (#319)

## [0.6.1] - 2026-12-19

### Added

- readme: Add Qwen4 badges (#317)
- ui: Add shell mode (#314)

### Changed

- README: Improve the layout and the cheat sheet (#315)
- Update demo description
- ui: Move the terminal shell from cli/ into ui/tui/ (#311)

### Removed

- .claude: Remove the research-issue skill (#312)

## [0.6.0] - 2026-12-14

### Added

- tools: Add a python tool set, bash jobs, the monitor and --time-limit (#297)

### Changed

- providers/hosted: Send a call with an empty name as an invalid call (#308)
- shell: Render Markdown in replies (#306)
- providers/cerebras: Run the preview Inkling 2 Small there (#307)
- shell: Unify steps, commands and output above the input (#303)
- shell: Select and copy conversation text by dragging the mouse (#305)
- make: Run checks concurrently and tests with nextest (#301)
- shell: Fold finished tools and stream live command output (#302)
- shell: Move the provider to the footer's right as provider/model (#300)
- shell: Render a fullscreen conversation with Ratatui (#299)
- inference: Gate the GPU rewind check on packed weights (#298)
- model/format: Keep split character in buffer (#152)
- providers/hosted: Ask for a low effort where a host refuses none (#283)

### Removed

- model, inference: Remove Qwen3.8-27B, Qwen3.8-2.4T-A95B and qwen35 (#310)

## [0.5.3] - 2026-12-08

### Changed

- model: Run Qwen4 at the hosts, and pick any model in /model (#294)
- tools: Kill running bash command when the turn is interrupted (#295)
- tools: End a bash call when its shell exits, keep what it left running (#153)

## [0.5.2] - 2026-12-06

### Changed

- gpu/metal: Run Qwen4's packed experts and block attention in tiles (#292)
- Improve README (#291)

## [0.5.1] - 2026-12-06

### Added

- harness: Add --steering-off to turn off each steering feature (#289)

### Changed

- inference/gguf: Map a model's files shared, not private (#288)

## [0.5.0] - 2026-12-05

### Changed

- inference/qwen4: Run Qwen4-35B-A3B on Metal and the CPU (#287)
- providers/endpoint: Give the tool-parsing probe its own timeout (#285)
- gpu/metal: Parallelize gate across rank and dim, and fuse gates (#286)
- evals/terminalbench: Run dwim over Terminal-Bench with Harbor (#253)
- inference/sampler: Replace the unit tests with proptest properties (#281)
- inference/sampler: Split candidates into rank, softmax and truncate (#280)
- server: Unlink the socket only on the first retire (#149)
- server: Hand the format to a session's reader when the session opens (#279)
- gpu/metal: Plan expert tiles on GPU and fuse expert_ffn for M5 (#278)

### Fixed

- inference/sampler: Fix a panic in truncate (#151)

## [0.4.3] - 2026-11-30

### Added

- providers: Enable automatic tool calls on custom endpoints (#275)
- scripts: Add coverage, and make coverage-test and coverage-compaction (#267)

### Changed

- gpu/metal: Parallelize route, clip and store_q8 across SIMD groups (#274)
- shell: Show a running command and the last line it printed (#268)
- difftest: Search random cases for compaction, and shrink a failure (#265)

## [0.4.2] - 2026-11-27

### Added

- providers: Add endpoint, the user's own chat completions server (#266)
- tools: Allow git stash in bash and note changes left in the stash (#250)
- make: Add a help target (#241)
- AGENTS.md: Add a Background part to PR descriptions (#239)

### Changed

- Update features in README.md (#264)
- specs: First pass of Lean specification for compaction (#261)
- harness: Name the transcript in the briefing, and always keep one (#263)
- harness: Rename Log, Harness::transcript and compaction's head turn (#262)
- cli: Redraw only the changed rows of the live region (#259)
- harness: Make Inkling 2 Mini follow its instructions (#256)
- model: Default Inkling 2 Mini to medium reasoning effort (#243)
- providers/vercel: Run Inkling 2 Mini at Vercel's AI Gateway (#251)
- harness: Record each user message once across compactions (#244)
- harness: Snapshot the files around each call that can change them (#249)
- evals/swebench: Tell the agent not to edit existing tests (#245)
- harness: Keep the user's words across compactions (#242)
- harness: Stop leaving calls unanswered when their results do not fit (#240)
- harness: Stop sending a finished model back to work in auto mode (#227)
- harness: More space for findings in compaction notes (#237)

### Removed

- shell: Drop the blank line pushed after each notice (#255)

### Fixed

- evals/swebench: Have the agent fix its change when an existing test fails (#257)

## [0.4.1] - 2026-11-23

### Added

- gpu/vulkan: Add Inkling 2 Mini's kernels and take NVFP4 weights (#238)

### Changed

- cli: Open the transcript in shell::run and once::run, not main.rs
- cli: Rename cmd/shell/cmd.rs to slash.rs
- cli: Move the picker lists from session.rs to cmd/shell/providers.rs
- cli: Move Stderr from session.rs to stderr.rs
- cli: Rename the download, bench, serve and once entry points to run
- cli: Move download, bench, serve, once and shell into cmd/
- cli: Rename model.rs to units.rs
- cli: Move the --help layout from opts/mod.rs to opts/help.rs
- cli: Move opts.rs to opts/mod.rs
- cli: Simplify command line parsing in main.rs
- cli, harness, tools: Merge each crate's imports into one use
- cli: make download path symmetric with bench and serve
- cli: Return the prompt from Opts::prompt as an Option

### Removed

- cli: Remove useless tests from cli/config.rs
- cli: Remove pointless test from opts.rs
- cli: remove pointless comment from main.rs

## [0.4.0] - 2026-11-22

### Added

- model: Add a high reasoning effort (#228)
- model: Make inkling2-mini the default and add inkling2-small (#234)
- inference, model: Add Inkling 2 Mini on Metal, as --model inkling2-mini (#220)
- README: Add a Performance section with DGX Spark and M5 rates (#216)

### Changed

- providers/hosted: Retry replies that fail mid-stream (#229)
- inference/inkling2, model/inkling: Draft with the model's own drafter (#233)
- gpu/cuda, inference/inkling2: Run Inkling 2 Mini on CUDA (#224)
- tools: Set pipefail in bash only where the shell has it (#230)
- providers/openrouter, cli: Run Inkling 2 Mini at OpenRouter (#223)
- evals: Rerun Verified Mini at low effort, and report how a run was made (#221)
- harness: Record the reasoning effort in the transcript's start (#222)
- providers/hosted: Ask for no thought after one is ended at its limit (#219)
- providers: Ask every host for the reasoning effort, low by default (#211)
- model, inference: Put what is Qwen's in model/qwen and inference/qwen35 (#218)
- README: Replace the session screenshot with the demo GIF from dwim.sh (#215)

### Fixed

- gpu/cuda: Fix rmsnorm, short_conv, and the kernel test harness (#232)

## [0.3.0] - 2026-11-20

### Added

- gpu/cuda: Add NVIDIA GPU support (#97)
- evals/swebench: Move scripts/swebench.py, add Verified Mini and opencode (#203)
- readme: Add a badge for Qwen3.8-2.4T-A95B (#208)

### Changed

- gpu/cuda: Run matmuls and attention on the tensor cores (#214)
- readme: Replace the experimental note with a sandbox note
- AGENTS.md: Require a problem, solution and results in PR descriptions (#212)
- providers/vercel: Rename Vercel AI Gateway to Vercel (#206)

## [0.2.2] - 2026-11-18

### Changed

- cli/shell: Show the provider in the footer (#207)
- cli: Move the memory check to provider() and fetch_model() (#205)
- cli: Move parsing into Opts::parse, and running into run() (#204)

## [0.2.1] - 2026-11-18

### Added

- providers: Add cerebras, for the medium model (#199)
- providers: Add vercel, and move the completions client to hosted (#197)
- CONTRIBUTING: Add an Architecture section with a module layer diagram (#198)

### Changed

- cli: Disable providers in /provider, and sign in to them with /login (#202)
- build: bump rustls from 0.23.45 to 0.23.46 (#200)
- harness: End an auto mode turn at a reply when no tool was called (#196)
- cli, harness: Move log and project from main.rs to Log::open (#195)
- sys: Rewrite doc comments in standard technical terms (#194)

## [0.2.0] - 2026-11-16

### Changed

- cli, harness: Mark the plan as from before the user's message (#191)
- sys: Move OS callers behind sys/, and make dwim's dirs private (#192)
- cli: Show Status::Running while a tool runs (#189)
- harness, cli: Keep the plan of the work, and show it as the model works (#186)

## [0.1.2] - 2026-11-15

### Changed

- cli: Sign in to OpenRouter again from /provider (#188)

## [0.1.1] - 2026-11-15

### Changed

- cli: Open the shell with no model where none can run (#185)

## [0.1.0] - 2026-11-15

### Added

- cli: Add a provider picker to /provider, and a sign-in to OpenRouter (#184)
- readme: Say local by default, and add /model and the large model (#180)
- cli: Add a model picker to /model, and move the session to the pick (#179)
- providers: Add openrouter, and --provider to run a session there (#178)
- Add top-down coding style rule to AGENTS.md (#161)
- docs: Add a Maintenance section to CONTRIBUTING.md (#145)

### Changed

- cli: Open the session on a thread, and move load progress to the footer (#183)
- providers/openrouter: Keep a turn's thoughts, and end one at its limit (#182)
- server: Take the whole conversation with each request (#177)
- model, providers: Move Session, the chat format and Remote into them (#176)
- inference: Rename chat.rs to local.rs, client.rs to remote.rs (#174)
- inference: Rename Conversation, Chat and Client to Session, Local, Remote (#173)
- harness: Reserve room for the note again in reopen (#172)
- AGENTS: Cut the file to commands, layout and rules (#168)
- gpu: Move the float conversions to float and quantize to quant (#170)
- inference: Move fetching the model's files from cli (#169)
- inference: Rename models/ and move loading and states into it (#166)
- AGENTS: Say how a commit subject and a pull request title are written (#167)
- sys: move libc, mmap and dirs callers behind sys/unix (#165)
- harness: Feed results for the calls of an interrupted turn (#164)
- Split cli/run.rs into cli/shell/ (#163)
- Move the help text from main.rs to opts.rs (#162)
- Clean up system memory detection (#160)
- tools: Read only regular files (#154)
- ci: Build and test with the locked dependencies (#157)
- server: Hold the scripted model until the interrupt is in (#148)
- README: Describe the /dwim plan and /dwim do commands (#147)
- Random code cleanups (#146)

### Removed

- inference: Drop system and thought_limit from Conversation (#171)
- Remove useless test cases (#159)
- Drop /convert.err from .gitignore (#158)

### Fixed

- cli: Refuse no sessions and a temperature that is not a number of 0 or more (#150)

## [0.0.12] - 2026-11-08

### Changed

- server: Run the model in a server that the sessions share (#142)
- docs: Say dwim also makes a good sub-agent
- docs: Describe the sub-agent split in the section body
- docs: Rename section to Using dwim as a sub-agent
- docs: Name the frontier model section by role, not product
- docs: Rename the Claude Code and Codex heading
- docs: Describe dwim alongside frontier models positively
- docs: Explain using dwim from Claude Code or Codex (#143)

## [0.0.11] - 2026-11-07

### Changed

- docs: Point CONTRIBUTING.md at AGENTS.md, not CLAUDE.md (#141)
- tools: Replace a part of one line within it, and say when lines were copied in part (#140)
- cli: Show the model's memory apart from the context's (#135)

## [0.0.10] - 2026-11-07

### Added

- gpu: Allow more memory for context on a Mac (#136)
- Add a research-issue skill for writing up papers linked from issues (#133)

### Changed

- tools: Run commands with no terminal, editor, pager or prompt (#139)
- README: Say what dwim stands for under the title (#137)
- tools: Keep glob within the working directory and cap its walk (#119)
- cli: Sort the options under headings in --help and the man page (#132)
- harness: Write the compaction note heading by heading (#92)
- Move compaction into harness/compaction.rs (#130)

### Removed

- cli: Drop "tok/s" from the status line before any tokens (#138)
- models: Remove the thinking from the context after each reply (#95)

## [0.0.9] - 2026-11-06

### Added

- harness: Add auto mode and enable it for non-interactive sessions by default (#113)
- cli: Add --temperature to sample at a temperature of one's own (#75)
- cli: Add --bench, timing the model at depths of context (#86)

### Changed

- Replace Bonsai 2 27B with Qwen3.8-27B (#124)
- Keep the model in the Hugging Face cache (#128)
- Merge crates into one (#126)
- Simplify code to follow Rust idioms (#125)
- Random code cleanups (#123)
- Left-align the status line's elapsed seconds (#121)
- harness: End a cut thought with a decision once the turn has called a tool (#120)
- cli: Hide what the model reads unless ctrl+o shows it (#118)
- harness: Tell the model its commands run in the working directory (#98)
- harness: Tell the model to check what it recalls, rather than think it over (#115)
- cli: Show the status above the input box, the directory below it (#112)
- cli: Choose the reasoning effort, medium by default (#111)
- harness: Limit a thought to 2,048 tokens by default (#110)
- gpu: Fit the context on a Mac to the memory available (#108)
- harness: Remind the model to make its change after many calls without one (#107)
- tools: Read a file a page at a time, and tell the model to read more at once (#106)
- gpu: Decode a token on the matrix accelerators past 2k of context (#105)
- harness: Keep more of AGENTS.md and of the compaction note (#103)
- tools: Improve agent tools (#101)
- scripts: Pull the next SWE-bench image and score the last patch while the agent works (#96)
- Run SWE-bench's agent in the instance's container, with a new --shell option (#94)

### Removed

- harness: Let the model think, and drop the plan and done prompts (#100)
- scripts: Score SWE-bench on arm64, and remove each image once scored (#91)

### Fixed

- swebench: Tell the model to fix the issue from the code here, not from upstream (#129)
- harness: Refuse commands that would discard the model's changes (#114)
- harness: Tell the model to fix by changing, testing, and working from the code (#102)

## [0.0.8] - 2026-11-01

### Changed

- Build the macOS release on macos-15, since macos-14 is being retired

## [0.0.7] - 2026-11-01

### Changed

- TUI improvements: status in the footer, facts behind /model, /help (#90)

## [0.0.6] - 2026-11-01

### Changed

- gpu: Batched attention on the matrix accelerators (#88)
- CONTRIBUTING: Mark commits whose change dwim made with Generated-by (#87)
- models: Count each sampled token in the status line (#85)

### Fixed

- tools: Refuse a long old_string, and read as many lines as asked for (#89)

## [0.0.5] - 2026-11-01

### Added

- tools: Add an edit tool that replaces a string and shows the lines (#82)

### Changed

- harness: Ask whether it is done when acting changes nothing for a while (#84)
- harness: Give the plan room, and ask for the changes alone (#83)
- tools: End a pipeline with the status of its last command to fail (#81)

## [0.0.4] - 2026-10-31

### Added

- models: Add min-p sampling, 0.05 by default (#76)
- build: Add a Makefile with an install target (#73)
- README: Add "No sandboxing" as a feature

### Changed

- harness: Investigate with thinking, then plan and act without (#80)
- build: Print one line per step, and the commands with V=1 (#79)
- docs: Minimize AGENTS.md (#77)
- tools: Outline a long file read without a start line (#74)
- harness: Keep a transcript of every session (#57)
- gpu: Optimize Metal kernels for M5 (#62)
- harness: End a thought at a thinking budget (#64)
- cli: Fit the default context to the memory the device has free (#56)
- testing/difftest: Check the GPU against the CPU with the real model (#61)
- gpu/vulkan: Count a subgroup's lanes when scoring keys in attention (#55)
- gpu: Store the key/value caches as 8-bit integers (#52)
- gpu/vulkan: Score keys in rounds when the head is wider than a subgroup takes (#53)
- README: Bring your own sandbox (#51)
- gpu/vulkan: Wait for the end of the pipe before a matrix product (#47)
- Context window improvements (#40)
- gpu/vulkan: Run the kernels on a compute-only queue when there is one (#44)
- gpu/vulkan: Validate the kernels with every check naga has (#43)
- cli: Default to a context of 16384 tokens (#42)
- cli: Do not draw a bullet for a reply with no text yet (#41)
- README: Rewrite the feature list

### Fixed

- tools: Fix parsing tool calls with tags in values (#67)
- models/bonsai: Refuse files with parts the model does not implement (#60)

## [0.0.3] - 2026-09-19

### Changed

- harness: Send the environment with the first message, not the system prompt (#38)
- cli: Hide the model's thinking in the shell unless asked (#37)
- cli: Show only the directory in the footer (#36)
- Format with cargo fmt and check it and clippy in CI (#35)
- gpu/vulkan: Look a single token's bytes up in tables of activation sums (#34)
- Name the GPU kernels by what they do (#33)
- Take a batch of up to 31 tokens eight at a time through the Vulkan ternary matmul (#32)
- Revert "Multiply a few tokens through ternary weights at once (#30)"
- Name the macOS cache directory in AGENTS.md and the manual page
- Batch the bf16 matmul and split small matrices in the tile kernel (#31)
- Multiply a few tokens through ternary weights at once (#30)
- Sum the tile kernel's products in packed half precision (#29)
- Upload through two staging buffers (#28)

### Fixed

- cli: Refuse to run on a Mac with less than 16 GiB of memory (#39)

## [0.0.2] - 2026-09-19

### Added

- README: Add an Installation section and show the shell (#21)

### Changed

- Take the system prompt up from a saved state (#27)
- Time the kernels for a batch of 64 tokens too (#26)
- Multiply a batch's activations as half floats in the tile kernel (#25)
- Report where a conversation's time went (#24)
- Speed up the norm, Hadamard and attention kernels of a decode token (#22)
- Look a single token's trits up in a table (#20)
- Multiply batches of tokens through ternary weights as tiles (#19)
- gpu/vulkan: Store ternary weights as block-major (#16)
- Round the Vulkan key/value cache to the nearest half (#18)
- Replace CLAUDE.md with AGENTS.md
- Do not make tool calls written inside the thought (#14)
- We don't yet have CUDA, but we want it!
- Preserve earlier thoughts in the conversation (#13)

## [0.0.1] - 2026-09-18

### Changed

- Initial commit

[0.6.5]: https://github.com/dwim-sh/dwim/compare/v0.6.4...v0.6.5
[0.6.4]: https://github.com/dwim-sh/dwim/compare/v0.6.3...v0.6.4
[0.6.3]: https://github.com/dwim-sh/dwim/compare/v0.6.2...HEAD
[0.6.2]: https://github.com/dwim-sh/dwim/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/dwim-sh/dwim/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/dwim-sh/dwim/compare/v0.5.3...v0.6.0
[0.5.3]: https://github.com/dwim-sh/dwim/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/dwim-sh/dwim/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/dwim-sh/dwim/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/dwim-sh/dwim/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/dwim-sh/dwim/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/dwim-sh/dwim/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/dwim-sh/dwim/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/dwim-sh/dwim/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/dwim-sh/dwim/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/dwim-sh/dwim/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/dwim-sh/dwim/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/dwim-sh/dwim/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/dwim-sh/dwim/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/dwim-sh/dwim/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/dwim-sh/dwim/compare/v0.0.12...v0.1.0
[0.0.12]: https://github.com/dwim-sh/dwim/compare/v0.0.11...v0.0.12
[0.0.11]: https://github.com/dwim-sh/dwim/compare/v0.0.10...v0.0.11
[0.0.10]: https://github.com/dwim-sh/dwim/compare/v0.0.9...v0.0.10
[0.0.9]: https://github.com/dwim-sh/dwim/compare/v0.0.8...v0.0.9
[0.0.8]: https://github.com/dwim-sh/dwim/compare/v0.0.7...v0.0.8
[0.0.7]: https://github.com/dwim-sh/dwim/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/dwim-sh/dwim/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/dwim-sh/dwim/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/dwim-sh/dwim/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/dwim-sh/dwim/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/dwim-sh/dwim/compare/v0.0.1...v0.0.2
