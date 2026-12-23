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
  (HTTP, on this       (OpenRouter, Vercel,    (any URL, http or
  machine, no key)     Cerebras, over TLS)     https)
      |
      v
  weights in the Hugging Face cache  <---  huggingface.co
```

One program is the agent, the client, and the server that has the
model. The client has the harness, the tools and the terminal. The
server has the weights and each session's conversation, and is asked
over HTTP at an address of this machine, in the API a host is asked in.
A session's model is the server's, a host's, or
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
  ask the server and write to the project.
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

The server listens at `127.0.0.1:3946`, or where `DWIM_SERVER` says
(`server/mod.rs`), and speaks HTTP with no authentication. A port is
not yours alone as a file is: every user of the machine, and every
program on it, can connect. Who can connect can use your model, ask for
replies, end a session's reply early, and retire the server. What a
session said is not given out: a request is answered from the
conversation it carries. `cached_tokens` in an answer does say whether
the server has read a conversation that begins as the one sent does.

Transcripts are `0600` in `0700` directories. A command's kept output
is in a directory made `0700`.

Gaps:

- **Whoever has the port is the server.** A session asks whatever
  answers at the address, and the server does not prove it is yours.
  Another user who listens there first, while no server of yours is
  running, answers as the model: they get the conversation, and their
  replies are run as tool calls, as you. A session refuses a server
  whose process is another user's, as the server says its process is
  (`providers/dwim/launch.rs`): that catches two users of one machine
  meeting at the same port by mistake, and not a server that lies.
  Give each user an address with `DWIM_SERVER`, and do not run `dwim`
  on a machine whose other users you do not trust.
- **A page in a browser can ask an address of this machine.** The
  server refuses a request with an `Origin` header (`server/mod.rs`),
  which a browser sends with every `POST`, and all that reads a
  conversation or changes anything is a `POST`. A `GET` tells the
  model's name, and the server's process and build.
- **`DWIM_SERVER` with another address than this machine's own**, such
  as `0.0.0.0`, has the server answer the network, in plain HTTP and
  without a key: whoever reaches it has what a user of the machine
  has above. The Terminal-Bench runner does this for its containers.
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
(`inference/fetch.rs`, `model/hub.rs`). A blob is named by its digest.

Gaps:

- **The digest is not checked.** A download is taken for complete by
  its length, and a blob that is already in the cache is used as it is
  found. What stands between you and other weights is TLS, the
  revision, and the cache's permissions.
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
- **A one-shot prompt does not**: `dwim "..."` prints the reply to
  standard output and the rest to standard error as they come
  (`cli/cmd/once.rs`), so that the reply can be piped. On a terminal,
  escape sequences in them are obeyed.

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

The server serves one request for a reply at a time and refuses a
session it has no room for. A request is at most 64 KiB of headers and
256 MiB of body, and each connection has a thread, with nothing to
bound how many there are. Any program on the machine can send one, as
threat 4 has it.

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
2. The server's port is any user's of the machine to listen at when no
   server is running, and to ask when one is; the server does not
   prove whose it is, and asks for no key. The output directory is at
   a predictable path in a shared `/tmp`.
3. Downloaded weights are not checked against their digests.
4. Provider keys are readable by the model, from the environment and
   from their files.
5. A plain `http` endpoint carries the key and the tool calls in the
   clear.
6. One-shot output is not stripped of escape sequences.
7. Releases are not signed.

## Reporting

Report a vulnerability privately through GitHub's security advisories
on the repository, not in a public issue.
