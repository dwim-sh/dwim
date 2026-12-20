# dwim-swebench-mini

| | |
|---|---|
| Dataset | verified-mini, 50 instances |
| Agent | dwim 0.6.0, commit 4c6d7314030f |
| Model | inkling2-mini, served as OpenRouter · thinkingmachines/inkling-2-mini with a context of 131072 tokens |
| Reasoning effort | medium |
| Thinking budget | 2048 tokens a thought |
| Sampling | temperature 1.0, top-p 1.0 |
| Arguments | --provider openrouter |
| Time limit | 600 seconds an instance |
| Started | 2026-12-19T11:30:07+00:00 |

**32 of 50 resolved.**

| Outcome | Instances |
|---|---|
| resolved | 32 |
| unresolved | 16 |
| empty patch | 2 |

The agent timed out on 2, which are counted above by what it had changed by then.

## Thinking

| | |
|---|---|
| Thinking tokens an instance, median | 5640 |
| Thinking tokens an instance, most | 73667 |
| Thinking tokens an instance as the host counted them, median | 6162 |
| Thinking tokens, all instances | 641870 |
| Replies with a thought | 2000 |
| Thoughts ended at the budget | 56, in 20 instances |
| Longest thought | 2107 tokens |

A thought's tokens are estimated from its text at four characters a token,
which is how `dwim` counts a thought against the budget as it streams from
a host: the host does not say what a reply that was ended early took. A
thought that runs to the budget is ended, and the reply asked for again
with no thought, up to three times in a reply. The host's own count is of the
replies that ran to their end only, so it leaves out the thoughts that
were ended.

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
| django__django-11790 | finished | 55 | 36 | 3972 | 0 | unresolved |
| django__django-11815 | finished | 66 | 40 | 10426 | 2 | unresolved |
| django__django-11848 | finished | 22 | 18 | 1617 | 0 | unresolved |
| django__django-11880 | finished | 26 | 22 | 1200 | 0 | resolved |
| django__django-11885 | finished | 298 | 162 | 46472 | 6 | resolved |
| django__django-11951 | finished | 57 | 39 | 3698 | 0 | resolved |
| django__django-11964 | finished | 146 | 100 | 24206 | 2 | unresolved |
| django__django-11999 | finished | 23 | 22 | 1698 | 0 | resolved |
| django__django-12039 | finished | 32 | 28 | 1658 | 0 | resolved |
| django__django-12050 | finished | 23 | 21 | 957 | 0 | resolved |
| django__django-12143 | finished | 41 | 23 | 585 | 0 | resolved |
| django__django-12155 | finished | 54 | 35 | 5825 | 0 | resolved |
| django__django-12193 | finished | 35 | 27 | 3079 | 0 | unresolved |
| django__django-12209 | finished | 194 | 127 | 27419 | 2 | resolved |
| django__django-12262 | finished | 42 | 28 | 5456 | 0 | resolved |
| django__django-12273 | finished | 113 | 66 | 20205 | 2 | unresolved |
| django__django-12276 | finished | 23 | 25 | 829 | 0 | resolved |
| django__django-12304 | finished | 50 | 33 | 5445 | 0 | resolved |
| django__django-12308 | finished | 56 | 42 | 7543 | 1 | unresolved |
| django__django-12325 | finished | 42 | 27 | 3711 | 1 | unresolved |
| django__django-12406 | finished | 71 | 61 | 6949 | 0 | unresolved |
| django__django-12708 | finished | 511 | 149 | 52800 | 12 | resolved |
| django__django-12713 | finished | 15 | 15 | 412 | 0 | resolved |
| django__django-12774 | finished | 22 | 21 | 1095 | 0 | resolved |
| django__django-9296 | finished | 9 | 11 | 179 | 0 | resolved |
| sphinx-doc__sphinx-10323 | finished | 20 | 16 | 985 | 0 | resolved |
| sphinx-doc__sphinx-10435 | finished | 45 | 24 | 6048 | 1 | resolved |
| sphinx-doc__sphinx-10466 | finished | 98 | 69 | 7904 | 0 | resolved |
| sphinx-doc__sphinx-10673 | finished | 307 | 105 | 18231 | 2 | unresolved |
| sphinx-doc__sphinx-11510 | finished | 227 | 122 | 30806 | 4 | unresolved |
| sphinx-doc__sphinx-7590 | finished | 77 | 40 | 7994 | 1 | unresolved |
| sphinx-doc__sphinx-7748 | finished | 156 | 93 | 18176 | 3 | unresolved |
| sphinx-doc__sphinx-7757 | finished | 31 | 25 | 3382 | 0 | resolved |
| sphinx-doc__sphinx-7985 | finished | 145 | 97 | 24450 | 2 | unresolved |
| sphinx-doc__sphinx-8035 | finished | 126 | 77 | 15688 | 2 | resolved |
| sphinx-doc__sphinx-8056 | finished | 167 | 85 | 16966 | 2 | unresolved |
| sphinx-doc__sphinx-8265 | finished | 67 | 57 | 5159 | 0 | resolved |
| sphinx-doc__sphinx-8269 | finished | 34 | 29 | 2116 | 0 | resolved |
| sphinx-doc__sphinx-8475 | finished | 26 | 17 | 700 | 0 | resolved |
| sphinx-doc__sphinx-8548 | finished | 415 | 193 | 38626 | 5 | resolved |
| sphinx-doc__sphinx-8551 | finished | 321 | 66 | 17570 | 3 | resolved |
| sphinx-doc__sphinx-8638 | timed out | 600 | 382 | 72506 | 2 | empty patch |
| sphinx-doc__sphinx-8721 | finished | 238 | 122 | 17340 | 0 | resolved |
| sphinx-doc__sphinx-9229 | timed out | 600 | 275 | 73667 | 0 | empty patch |
| sphinx-doc__sphinx-9230 | finished | 81 | 47 | 8682 | 0 | resolved |
| sphinx-doc__sphinx-9281 | finished | 20 | 18 | 642 | 0 | resolved |
| sphinx-doc__sphinx-9320 | finished | 21 | 17 | 1491 | 0 | resolved |
| sphinx-doc__sphinx-9367 | finished | 12 | 15 | 443 | 0 | resolved |
| sphinx-doc__sphinx-9461 | finished | 139 | 75 | 13349 | 1 | unresolved |
| sphinx-doc__sphinx-9698 | finished | 40 | 32 | 1513 | 0 | resolved |
