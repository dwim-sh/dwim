# Trying Dwim for the first time

Run `make mac` and open `target/Dwim.app`. Use a fresh macOS account
for the first-run test. The app and CLI share model settings and keys.
The app opens on Welcome, with the projects that were open in the sidebar.
Return to Welcome with ⇧⌘0 without closing any projects.

## First session

Try both starts on the same project, alternating which one comes first.
Start a new request with ⌘N between attempts. No project should be
highlighted. Until you choose one, Return opens the folder chooser.

- **Project first:** with nothing written, choose a project with the arrow
  keys and Return, or click it. Check that the line under its name
  describes the files on the map. Try Show me around, Run it and View map.
  Only the first two need a model.
- **Idea first:** paste a problem, then click another project. It should be
  highlighted and the text should stay. Cancel the folder chooser, then
  press Return. Check that a previous project draft survives. Repeat with
  a new empty folder and an idea.
- **Selected text:** select part of an answer, of what a program prints and
  of the code, and right-click it. Copy is first. Ask About This puts it in
  the box, and what is typed next goes after it.

Give a participant their own project and a goal: “Find where this app
starts, then ask for one change you can check. Leave the project as it was.”
Let them choose the change. Observe whether they can start without help,
identify which folder they opened, tell where their code goes, verify the
result and ask for it to be taken back. Record time spent waiting for inference
separately from time spent finding controls.

## Checks

- From the disk image: drag Dwim to Applications and open it from there.
  See the icon in the Dock and Finder, in light and dark, the version in
  About Dwim, and the licenses in Help › Acknowledgements.
- Quit Dwim and drop a folder on its icon. It should be the one shown,
  over those that were open the last time.
- Open the folder with ⌘O. Repeat by dropping it on Welcome. Dropping a
  file or several folders should leave the project list unchanged.
- With no model, open the map with ⇧⌘M. Return and submit a draft.
  Setup should open without losing the draft or starting a download.
- Write part of a request, select a word in it and switch to the map
  and back. Typing should replace that word. Find a file with ⌘P, follow
  Uses or Used by and go back with ⌥⌘←. Remove the file from the prompt.
  Switch requests and check that each keeps its own text and file.
- On this Mac: check the size, interrupt a download and resume it. Relaunch
  and check that cached weights don't require another full download.
- Server: discover two models, choose the second and save. Check the model
  on the first request. Changing the address should clear the draft key
  and discovered list. Failed discovery should preserve the saved server.
- Cloud: try a test key, then an invalid key. Check the first request
  separately from saving the key. Correct it in Settings and start a new request.
- Ask for a change. Once the agent is done, verify the file on disk, edit
  it yourself and ask for more in the same request: your edit should stay.
- Stop a request in the middle. It should say that its changes are not in
  your project, and the files on disk should be as they were. Ask it to go
  on and check that they are there.
- While the agent works, change the line that it changes. Nothing of yours
  should be overwritten, and the request should name the file.

## Automated checks

Run `make mac-test` for Swift tests and `cargo test -p dwim-desktop`
for the desktop core. The development build also accepts these arguments
to `target/Dwim.app/Contents/MacOS/Dwim`:

- `--rehearse-start PICTURES "down,return,home,fix it" FOLDER…` saves a
  picture after each step through Welcome.
- `--measure DIR` moves over the map and reports frame times (budget: 8 ms).
- `--rehearse DIR TEXT PICTURES` sends `TEXT` to the agent and saves a
  picture each second. Use a scratch project: the agent can change `DIR`.
