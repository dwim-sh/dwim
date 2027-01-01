#if !PUBLISHED
import AppKit

/// `Dwim --rehearse FOLDER TEXT PICTURES` asks the agent for `TEXT`
/// as a user would, or with `TEXT => OLD => NEW` then types over what is
/// printed, for several things at once if ` || ` is between them,
/// leaves a picture of the window every second in the folder for them, or
/// none if that is `-`, deletes the requests and quits. The changes stay
/// in the project.
@MainActor
final class Rehearsal {
    private static var running: Rehearsal?
    private let window: ProjectPane
    private let pictures: URL?
    private var count = 0
    private var closing = false
    private var looked = 0
    /// What to put in place of what in the result of the command.
    private var edits: [String] = []

    static func run(in window: ProjectPane, _ arguments: [String]) {
        guard arguments.count > 1 else { return }
        window.onShown = { _ in
            let rehearsal = Rehearsal(
                window, into: arguments[1] == "-" ? nil : URL(filePath: arguments[1]))
            running = rehearsal
            for text in arguments[0].components(separatedBy: " || ") {
                let parts = text.components(separatedBy: " => ")
                rehearsal.edits = Array(parts.dropFirst())
                window.works.new()
                window.works.shown.draft = parts[0]
                window.works.prepare()
                rehearsal.look()
                window.works.ask()
            }
            Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in
                MainActor.assumeIsolated { rehearsal.step() }
            }
        }
    }

    private init(_ window: ProjectPane, into pictures: URL?) {
        self.window = window
        self.pictures = pictures
    }

    private func step() {
        look()
        let work = window.works.shown
        if edits.count > 1 {
            guard work.canEdit else { return }
            type(edits[1], over: edits[0])
            edits = []
            return
        }
        if work.isEdited { return window.works.want() }
        guard !window.works.isWorking, work.result?.running != true else { return }
        switch window.works.shown.phase {
        case .working, .stopping, .deleting: break
        case .waiting where looked < 4:
            looked += 1
            window.works.mapped = looked == 2 || looked == 3
        case .waiting where !closing:
            closing = true
            window.works.delete(work)
        case .blank where !window.works.all.isEmpty:
            (looked, closing) = (0, false)
            window.works.show(window.works.all[0])
        case .waiting, .blank:
            NSApp.terminate(nil)
        }
    }

    /// Types in the result as the keyboard does, a letter at a time.
    private func type(_ new: String, over old: String) {
        let found = window.view.texts.first { $0.isEditable && $0.string.contains(old) }
        guard let found else { return print("nowhere to type") }
        found.window?.makeFirstResponder(found)
        found.setSelectedRange((found.string as NSString).range(of: old))
        for letter in new {
            found.insertText(String(letter), replacementRange: found.selectedRange())
            RunLoop.main.run(until: .now + 0.03)
        }
        print("typed, and the cursor is at", found.selectedRange().location)
    }

    private func look() {
        if let pictures {
            Picture.take(of: window.view, to: pictures.appending(path: "\(100 + count).png"))
        }
        count += 1
        for work in window.works.all {
            print(
                count, work.phase, work.now, work.changed.files, work.problem ?? "",
                work.steps.map { "\($0.ok.map { $0 ? "+" : "x" } ?? ".") \($0.text)" })
        }
    }
}
#endif
