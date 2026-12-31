# Trying Dwim for the first time

Run `make mac` and open `target/Dwim.app`. Use a fresh macOS account
for the first-run test. The app and CLI share model settings and keys.
Return to Welcome with ⇧⌘0 without closing any projects.

## First session

Compare the two starts on the same project, alternating which one comes
first. Return to Welcome with ⇧⌘0 between attempts.

- **Project:** open a folder. Check that the overview describes the files
  on the map. Try Show me around, Run it and View map. Only the first two
  need a model.
- **Idea or error:** paste a problem before choosing a folder. Switch to
  Project and back. Cancel the folder chooser, then attach the project
  and press Start. Check that a previous project draft survives. Repeat
  with a new empty folder and an idea.

Give a participant their own project and a goal: “Find where this app
starts, then ask for one change you can check. Leave the project as it was.”
Let them choose the change. Observe whether they can start without help,
identify which folder they opened, tell where their code goes, verify the
result and discard the change. Record time spent waiting for inference
separately from time spent finding controls.

## Checks

- Open the folder with ⌘O. Repeat by dropping it on Welcome. Dropping a
  file or several folders should leave the project list unchanged.
- With no model, open the map with ⇧⌘M. Return and submit a draft.
  Setup should open without losing the draft or starting a download.
- On this Mac: check the size, interrupt a download and resume it. Relaunch
  and check that cached weights don't require another full download.
- Server: discover two models, choose the second and save. Check the model
  on the first request. Changing the address should clear the draft key
  and discovered list. Failed discovery should preserve the saved server.
- Cloud: try a test key, then an invalid key. Check the first request
  separately from saving the key. Correct it in Settings and start a new request.
- Compare Keep and Discard on separate changes. Verify the files on disk.

Run `make mac-test` for Swift tests and `cargo test -p dwim-desktop`
for the desktop core, including scripted discovery and isolated changes.
