# Trying Dwim for the first time

Run `make mac` at the repository root and open `target/Dwim.app`.
Use a fresh macOS user for a first-run test. Settings and keys are shared
with the CLI. Use a test account for any remote provider. A returning user
can open Settings with ⌘, or choose Dwim → Welcome to Dwim (⇧⌘0)
to reach setup and the sample report while keeping projects open.

## Walk through one route at a time

| Route | What to try | What to observe |
| --- | --- | --- |
| No model | Open a project first. Switch to the map with ⇧⌘M, return, write a request and press Return. | The map works. Setup opens without losing the draft or starting a download. |
| On this Mac | Choose a model, note the size, start downloading, stop, then resume. Relaunch after completion. | The UI stays usable. A stopped download doesn't switch providers. Cached weights don't require another full download. |
| Server | Enter a base URL with two models, find models, choose the second, save, then relaunch. | The name persists. Discovery only requests the model list. Check the server log for the actual model on the first agent request. |
| Recovery | Try an unreachable URL, a bad key, an empty list and an address change after discovery. | The previous configuration still works. An address change clears the draft key and model list. A saved key is only offered for its own address. |
| Cloud | Select a provider, enter a test key, save, then build a report. Repeat with an invalid key. | Saving is distinct from authentication. A failed request can be retried in a new work after correcting the key in Settings. |

## The first change

Give a participant this goal, without naming the controls: **“The $32 order
in Bend just cleared. Make a report of payments by city. Check whether
it will still work when new orders arrive.”**

The original four paid orders total $280. After marking the $32 order
paid, the city preview should show Portland $160, Bend $104 and Seattle
$48, for $312. Hover over Portland to find both contributing orders.
This works before configuring a model. Choose a model and return; the
preview should still be there.

Build Report → compare results with Preview → Run Again → Keep → Show in
Finder. Confirm the directory contains `orders.csv` and `report.sh`.
In Terminal, from that directory, try a second input in a throwaway copy:

```sh
example=$(mktemp -d)
cp orders.csv report.sh "$example/"
printf '107,Flask,Seattle,17,paid\n108,Flask,Seattle,50,pending\n' >> "$example/orders.csv"
(cd "$example" && sh report.sh)  # Seattle $65, total $329
```

Repeat with all orders grouped by product ($456) and Discard. Record
a missing result separately from mismatched numbers or hardcoded totals.
The scripted endpoint in `cargo test -p dwim-desktop --test work` checks
discovery, editable results and isolation without needing a model.
`make mac-test` checks the Swift client and map.

## Compare the next interactions

Use the same model, inputs and starting files for each pair. Alternate
which version people see first. Record unaided completion, wrong results
kept, prompts typed, requests for help, and time spent interacting
separately from waiting for inference or downloads. Start with five new
users to find friction; record counts, not claims of statistical significance.

| Experiment | Task | Compare with |
| --- | --- | --- |
| Multiple examples | Make a formatter handle a new filename while preserving two earlier examples. Try a held-out filename. | One editable result at a time. |
| Preview switch | Find which of two changes accidentally alters a second line. Reject that change. | Show How and Run Again. |
| Protect a behavior | Change the greeting but preserve an exact second line. Introduce a faulty edit and see if users catch it. | A written instruction to preserve the line. |
| Intent lens | Find the source of an unfamiliar output and request a correction. | Map selection and a typed question. |

Ship each experiment separately. Keep the current route available until
people can discover the new control and recover from an incorrect change.
