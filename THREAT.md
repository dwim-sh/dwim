# Threat model

This says what `dwim` protects, from whom, and what it leaves to you. It
describes the code as it is, names the gaps that are known, and is to be
changed with the code.

## In short

`dwim` runs a model that runs shell commands as you, without asking.
**It is not a sandbox, and nothing in it is a boundary between the model
and your account.** Whatever the model is led to do, it does with
everything your user can do. The boundary is the one you put around
`dwim`: a container, a virtual machine, or a user of its own.

What `dwim` itself takes care of is narrower:

- that nothing leaves the machine unless you asked for a provider;
- that your keys and transcripts are readable by you alone;
- that other users of the machine cannot reach your model or your
  session;
- that what the model prints cannot take over your terminal.

## What there is

```
                    you
                     |  keys, prompts
                     v
  +-------------- dwim (client) --------------+
  |  tui  ->  harness  ->  tools              |      project files,
  |             |           bash, python,     | ---> the shell, the
  |             |           read, edit, ...   |      whole account
  +-------------|-----------------------------+
                |
      +---------+----------+------------------------+
      |                    |                        |
      v                    v                        v
  dwim server          a host                  your own server
  (Unix socket,        (OpenRouter, Vercel,    (any URL, http or
  same user)           Cerebras, over TLS)     https)
      |
      v
  weights in the Hugging Face cache  <---  huggingface.co
```

One program is the agent, the client, and the server that has the
model. The client has the harness, the tools and the terminal. The
server has the weights and each session's conversation, and is reached
over a Unix socket. A session's model is the server's, a host's, or
your own server's, and can move between them with `/model`.

## What is protected

| Asset | Where it is |
| --- | --- |
| Your account: files, credentials, SSH and cloud keys, the network | Everything the user `dwim` runs as can reach |
| The project being worked on | The working directory |
| Provider keys | `~/.config/dwim/*.key`, or the environment |
| Conversations, which hold the file contents and command output the model saw | Transcripts in `~/.local/state/dwim/projects/`, command output in `$TMPDIR/dwim-<pid>-<n>/`, the server's memory |
| The model's integrity: that the weights are the ones pinned | The Hugging Face cache |
| The `dwim` binary's integrity | The release, and `install.sh` |

## Who is trusted

- **You**, and every process running as you. `dwim` does not defend
  against your own user: such a process can already read the keys,
  connect to the socket and write to the project.
- **The provider you chose.** A host sees the whole conversation, and
  what it answers is run as tool calls. Choosing a host is trusting it
  as much as the model.
- **Root**, and the operating system.

## Who is not

- **The model.** It is not malicious, but it does what text tells it,
  and it makes mistakes. Treat its tool calls as untrusted input that
  is executed anyway.
- **Anything the model reads.** The project's files, `AGENTS.md`, an
  issue's text, a command's output, a web page fetched with `curl`, a
  dependency's source. Any of it can carry instructions.
- **Other users of the machine.**
- **The network** between `dwim` and a host, a download, or your own
  server.
- **Servers `dwim` downloads from**, past what TLS says of them.

## Threats

### 1. The model runs something harmful

*By mistake, or because something it read told it to (prompt
injection).*

A file in the project, an `AGENTS.md` in a repository you cloned, or
the output of a command can say "run this", and the model may. So can a
mistaken plan. The result runs as you: it can read `~/.ssh` and the
provider keys, send them anywhere, install something that outlives the
session, or delete what it can reach.

What the code does:

- Nothing asks before a command runs. This is by design.
- The tools are not confined to the working directory. `read`, `edit`,
  `write`, `grep` and `glob` take a path from there, but an absolute
  path or `..` goes anywhere (`tools/mod.rs`, `tools/edit.rs`).
- `bash` refuses commands that would discard the model's own changes,
  such as `git checkout .` and `git reset --hard` (`discards` in
  `tools/bash.rs`). **This is a guard against a mistake, not a control.**
  It matches text, and `sh -c`, an alias or `rm` gets past it.
- Commands run with no terminal and no prompt, so nothing can ask for a
  password on your terminal. They inherit your environment otherwise,
  provider keys included.
- A command past its timeout goes on as a job, and jobs are killed, with
  what they started, when `dwim` exits. A process that left its session
  or sent its output elsewhere is not found.
- `--time-limit` bounds the work. `/auto on` removes the pauses where you
  would otherwise read what it did.

**Not mitigated in `dwim`.** Run it in a container or a virtual machine
with only the project in it, without your SSH agent or cloud
credentials, and with the network limited if the work allows. Keep the
project committed. `--shell` runs the model's commands through a
program of yours, such as one that enters a container, but `read`,
`edit` and `write` still work on the host as you: that is the case
`CONTRIBUTING.md` warns of for SWE-bench.

### 2. The conversation leaves the machine

With the local model, nothing is sent anywhere, and the only network
use is downloading the weights.

With a host, every request carries the whole conversation: your
prompts, the system prompt with `AGENTS.md` and the list of files, and
every file and command output the model read. A secret the model
`cat`s is sent. What the host keeps is the host's policy.

What the code does:

- A model runs at a host only when you pick it with `--provider`,
  `/model`, or by signing in. `/provider` disables a host, and a
  disabled one runs only when the command line names it.
- The three hosts are asked over HTTPS at fixed addresses
  (`providers/*/mod.rs`), with the certificate checked.

Gaps:

- **Your own server may be plain `http`**, on any address, and its key
  is sent as a bearer token either way (`providers/endpoint/mod.rs`).
  On a network you do not control, the key and the conversation can be
  read, and the answer, which becomes tool calls, can be replaced: that
  is code running as you. Use `https`, `localhost`, or a tunnel.
- Nothing tells secrets apart from other text before it is sent.

### 3. A key is read

Keys are kept in `~/.config/dwim/<host>.key`, mode `0600`, in a
directory made `0700` (`providers/hosted/key.rs`, `sys/unix/fs.rs`). A
key in the environment is used ahead of the one kept.

Signing in to OpenRouter is OAuth with PKCE (S256): the listener is on
`127.0.0.1` at a port of its own, the code is taken only with this
sign-in's state, and the secret comes from the system's random numbers
(`providers/openrouter/login.rs`).

Gaps:

- **The model can read the keys**: the files with `read`, the
  environment with `env`. Threat 1 turns into a stolen key. A key with a
  spending limit, made for `dwim` alone, bounds the loss.
- A directory that already exists is left with the mode it has.
- Keys are not in the system's keychain.

### 4. Another user of the machine

A session runs the tool calls of whatever answers at the server's
socket, and the protocol has no authentication: who can connect can
read with your model, ask for replies, and retire the server; who can
listen there is the model. So the socket is only ever in a directory
that is yours alone, owned by you with mode `0700`
(`socket_path_in` in `server/mod.rs`): the runtime directory, or the
temporary directory where there is none and it is yours, as on macOS,
and otherwise `dwim-server-<uid>/` in it, which `dwim` makes `0700`
and refuses to use if it is there and is not yours alone.

Who is at the other end of the socket is not checked. A socket you
mount into a container, as Terminal-Bench's runs do, is used by the
container's user.

Transcripts are `0600` in `0700` directories. A command's kept output
is in a directory made `0700`.

Gaps:

- **Another user can stop `dwim` in a shared `/tmp`.** On Linux
  without `XDG_RUNTIME_DIR`, such as under `su`, in some containers and
  cron, anyone can make `/tmp/dwim-server-<uid>/` first. `dwim` then
  refuses to start a session on the model on this machine, and says
  why. It does not connect.
- **Predictable names in the temporary directory.**
  `$TMPDIR/dwim-<pid>-<n>/` is made `0700` if it is not there, and used
  as it is if it is: in a shared `/tmp`, another user can make it first
  and read or redirect the output kept there. A transcript falls back
  to the temporary directory when the state directory cannot be
  written.
- `server.log` and the saved states in `~/.cache/dwim/states/` are
  written with the umask's mode. The log has no conversation in it; a
  state is the model's memory of the system prompt, `AGENTS.md`
  included.

### 5. The weights are not the ones pinned

The weights come from Hugging Face at a pinned revision, a commit hash,
over HTTPS, into the Hugging Face cache, which other tools share
(`inference/fetch.rs`, `model/hub.rs`). A blob is named by its digest,
and a download is taken only if its content has it: what does not is
removed.

Gaps:

- **A blob that is already in the cache is used as it is found**, its
  digest not checked: one another tool put there, or one changed since
  it was downloaded. What stands between you and other weights there is
  the cache's permissions.
- `HF_ENDPOINT` sends the download to any server, and `HF_HUB_CACHE`
  and `HF_HOME` point at any directory. These are yours to set, and
  whoever sets your environment already runs as you.

What other weights could do: steer the model, which is threat 1 again;
and reach the GGUF parser and the GPU kernels with a file made to break
them. The file is mapped, and neither the parser nor the kernels were
written or tested against a hostile file. Neither is treated as
hardened.

### 6. What is printed takes over the terminal

The model's text and a command's output can hold escape sequences,
which can move the cursor, rewrite what is on screen, set the title or
the clipboard.

- The shell drops control characters from everything it draws
  (`sanitize` in `ui/tui/screen.rs`).
- A one-shot prompt, `dwim "..."`, drops them from what it prints to
  a terminal, and leaves them in what goes to a file or a pipe, so that
  the reply can be redirected whole (`cli/cmd/once.rs`). What reads
  that file is given them.

Neither drops characters that are not control characters but change
how text reads, such as the bidirectional overrides.

### 7. The binary is not the one built

- A release is built by GitHub Actions when a tag is pushed, and each
  archive has its SHA-256 beside it (`.github/workflows/release.yml`).
  Nothing is signed: the digest is from the same place as the archive,
  and tells a damaged download from a whole one, not a replaced one.
- `curl ... | sh` trusts `dwim.sh` and GitHub at that moment.
- Dependencies are pinned by `Cargo.lock`, and releases build with
  `--locked`. They are not audited. `third_party/` is read, not built.
- On CUDA, the driver and NVRTC are loaded by name when the device
  opens, from wherever the loader finds them.
- With `--tools python`, `DWIM_PYTHON` or the `python3` on the path is
  run.

### 8. Denial of service

The model can fill the disk, use all the memory, or fork without end,
and so can any command it runs. A command's kept output is capped, a
`read` is a page, and the context is compacted, so the conversation is
bounded; the machine is not. Bound it from outside, with the
container's limits.

The server serves one request at a time and refuses a session it has no
room for. A request is a line of JSON of any length. Only your own user
can send one, save for threat 4.

## Out of scope

- A model that is hostile by training. `dwim` runs the weights you give
  it.
- An attacker who is already your user, or root.
- What a host does with what it is sent.
- Physical access, and side channels on the GPU or in shared memory.
- The benchmarks under `evals/`, which run untrusted tasks by design.
  Run them in a virtual machine.

## Known gaps, in order

1. No sandbox, by design. The mitigation is where you run `dwim`.
2. A command's output directory is at a predictable path in a shared
   `/tmp`, and is used as it is found.
3. Provider keys are readable by the model, from the environment and
   from their files.
4. A plain `http` endpoint carries the key and the tool calls in the
   clear.
5. Weights already in the cache are not checked against their digests.
6. Releases are not signed.

## Reporting

Report a vulnerability privately through GitHub's security advisories
on the repository, not in a public issue.
