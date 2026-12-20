# opencode-swebench-mini

| | |
|---|---|
| Dataset | verified-mini, 50 instances |
| Agent | opencode 2.6.4 |
| Model | openrouter/thinkingmachines/inkling-2-mini |
| Arguments | none |
| Time limit | 600 seconds an instance |
| Started | 2026-12-19T13:11:50+00:00 |

**33 of 50 resolved.**

| Outcome | Instances |
|---|---|
| resolved | 33 |
| unresolved | 14 |
| empty patch | 3 |

The agent timed out on 8, which are counted above by what it had changed by then.

## Method

Each instance is one go of the agent at one issue, and the run is one go at
each instance: the model's sampling is not seeded, so the count moves by a
few from one run to the next.

- **The task.** The agent is given the issue's text, asked to make the
  smallest change that fixes it in the checkout, to run the project's
  tests to check it, to leave the tests that are already there as they
  are, and to change its fix until they pass, but for one that checks
  the wrong behavior the issue describes. It is not given the tests the
  fix is scored by.
- **The checkout.** The repository is copied out of the instance's
  SWE-bench evaluation image, at the commit before the fix, with the
  project installed. The agent's shell commands run in a container of that
  image that has no network; the model is asked from this machine, and the
  agent's tools that read and edit files work on the checkout here.
- **The time.** The agent has the time limit above for an instance. One
  that runs out of it is stopped, and what it had changed by then is its
  patch.
- **The patch.** Whatever differs from the checkout as the image had it,
  files added as well as changed, committed or not.
- **The score.** The official SWE-bench harness (swebench 5.0.2) applies
  the patch in a fresh container of the same image and runs the tests of
  the instance: resolved is every test the fix was to make pass passing,
  and none that passed before failing. An instance with no patch is not
  resolved.
- **The settings.** The agent runs with its defaults and the arguments
  above. For `dwim`, the table has what each session's transcript says it
  was started with: where the model was served, the reasoning effort it
  was asked for, the thinking budget, and the sampling.

## Instances

| Instance | Agent | Seconds | Tool calls | Thinking tokens | Thoughts ended | Outcome |
|---|---|---|---|---|---|---|
| django__django-11790 | finished | 58 | 31 |  |  | unresolved |
| django__django-11815 | finished | 53 | 29 |  |  | resolved |
| django__django-11848 | finished | 19 | 11 |  |  | unresolved |
| django__django-11880 | finished | 32 | 24 |  |  | resolved |
| django__django-11885 | timed out | 600 | 107 |  |  | resolved |
| django__django-11951 | finished | 61 | 41 |  |  | resolved |
| django__django-11964 | finished | 462 | 89 |  |  | unresolved |
| django__django-11999 | finished | 319 | 35 |  |  | resolved |
| django__django-12039 | finished | 45 | 23 |  |  | resolved |
| django__django-12050 | finished | 65 | 33 |  |  | resolved |
| django__django-12143 | finished | 34 | 28 |  |  | resolved |
| django__django-12155 | finished | 28 | 11 |  |  | resolved |
| django__django-12193 | finished | 217 | 37 |  |  | unresolved |
| django__django-12209 | timed out | 600 | 87 |  |  | empty patch |
| django__django-12262 | finished | 110 | 36 |  |  | resolved |
| django__django-12273 | finished | 458 | 50 |  |  | unresolved |
| django__django-12276 | finished | 33 | 18 |  |  | resolved |
| django__django-12304 | finished | 237 | 32 |  |  | resolved |
| django__django-12308 | finished | 72 | 30 |  |  | unresolved |
| django__django-12325 | finished | 49 | 19 |  |  | unresolved |
| django__django-12406 | finished | 307 | 75 |  |  | unresolved |
| django__django-12708 | timed out | 600 | 158 |  |  | resolved |
| django__django-12713 | finished | 237 | 44 |  |  | resolved |
| django__django-12774 | finished | 42 | 31 |  |  | resolved |
| django__django-9296 | finished | 51 | 29 |  |  | resolved |
| sphinx-doc__sphinx-10323 | timed out | 600 | 93 |  |  | resolved |
| sphinx-doc__sphinx-10435 | finished | 88 | 33 |  |  | unresolved |
| sphinx-doc__sphinx-10466 | finished | 316 | 80 |  |  | resolved |
| sphinx-doc__sphinx-10673 | timed out | 600 | 150 |  |  | resolved |
| sphinx-doc__sphinx-11510 | finished | 528 | 114 |  |  | unresolved |
| sphinx-doc__sphinx-7590 | timed out | 601 | 93 |  |  | empty patch |
| sphinx-doc__sphinx-7748 | finished | 104 | 48 |  |  | unresolved |
| sphinx-doc__sphinx-7757 | finished | 343 | 39 |  |  | resolved |
| sphinx-doc__sphinx-7985 | finished | 268 | 78 |  |  | resolved |
| sphinx-doc__sphinx-8035 | finished | 115 | 62 |  |  | resolved |
| sphinx-doc__sphinx-8056 | finished | 510 | 55 |  |  | unresolved |
| sphinx-doc__sphinx-8265 | finished | 241 | 60 |  |  | resolved |
| sphinx-doc__sphinx-8269 | finished | 69 | 23 |  |  | resolved |
| sphinx-doc__sphinx-8475 | finished | 31 | 20 |  |  | resolved |
| sphinx-doc__sphinx-8548 | finished | 199 | 77 |  |  | resolved |
| sphinx-doc__sphinx-8551 | finished | 510 | 102 |  |  | resolved |
| sphinx-doc__sphinx-8638 | timed out | 600 | 134 |  |  | empty patch |
| sphinx-doc__sphinx-8721 | finished | 215 | 69 |  |  | resolved |
| sphinx-doc__sphinx-9229 | timed out | 601 | 143 |  |  | unresolved |
| sphinx-doc__sphinx-9230 | finished | 411 | 68 |  |  | resolved |
| sphinx-doc__sphinx-9281 | finished | 274 | 58 |  |  | resolved |
| sphinx-doc__sphinx-9320 | finished | 241 | 20 |  |  | resolved |
| sphinx-doc__sphinx-9367 | finished | 108 | 13 |  |  | resolved |
| sphinx-doc__sphinx-9461 | finished | 333 | 90 |  |  | unresolved |
| sphinx-doc__sphinx-9698 | finished | 192 | 23 |  |  | resolved |
