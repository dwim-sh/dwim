# Evaluations

`dwim` is evaluated on two benchmarks. A run over a whole dataset writes
its report to `evals/results/`, which is committed with the change it
measures; everything else a run leaves is in `evals/runs/`, which is not
kept in git.

> [!WARNING]
> Run both benchmarks in a virtual machine, not on a machine you care
> about. See **Risk** under each.

## SWE-bench

[SWE-bench](https://www.swebench.com) gives an agent a real GitHub issue
and the repository at the commit before the fix, and checks the agent's
patch by running the project's tests. `evals/swebench/run.py` runs `dwim`
over `verified-mini` (50 instances, default), `verified` (500), or `lite`
(300). Needs Docker and `uv` (on Apple Silicon, x86_64 Docker such as
Colima with `--vz-rosetta`).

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
  `evals/results/<agent>-swebench-<dataset>.md`. Rerunning the same
  command resumes: skips finished instances, retries non-agent failures,
  and scores unscored patches.
- **Comparing with `opencode`**: `--agent opencode` runs
  [opencode](https://opencode.ai) (installed and signed in via
  `opencode auth login`, isolated from your home config) on the same
  model via Vercel AI Gateway unless `--model` overrides, with web tools
  off. Pass `-- --provider vercel` to pin `dwim` to the same provider.
- **Validation & images**: run `--gold` once per machine (all gold
  patches should resolve). Sampling is unseeded; run a few times with
  distinct `--run-id` values before reading into small differences.
  `--pull` prefetches images (`--workers N` for parallelism); clean them
  up afterward with `docker image rm`.
- **Risk**: commands run in the container, but the model and its `read`
  and `edit` tools run on the host checkout as you on an untrusted issue.

## Terminal-Bench

[Terminal-Bench](https://www.tbench.ai) gives an agent an instruction
and a container to carry it out in, and its tests check what the
container has become. `evals/terminalbench/run.py` runs `dwim` via
[Harbor](https://harborframework.com) over Terminal-Bench 4.1 (66 tasks,
default) or another `--dataset` (e.g. `terminal-bench@2.0`). Needs
Docker, `uv`, and for local inference `cargo-zigbuild` and `zig` (Linux
only; builds for glibc 2.28).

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
