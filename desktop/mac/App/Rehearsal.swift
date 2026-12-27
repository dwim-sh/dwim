import AppKit
import Client

/// `Dwim --rehearse FOLDER TEXT PICTURES [keep]` asks the agent for `TEXT`
/// as a user would, or with `$ COMMAND => OLD => NEW` runs a command and
/// changes what it prints, for several things at once if ` || ` is between them,
/// leaves a picture of the window every second in the folder for them, or
/// none if that is `-`, keeps the changes or discards them, and quits.
@MainActor
final class Rehearsal {
    private static var running: Rehearsal?
    private let window: ProjectPane
    private let pictures: URL?
    private let keep: Bool
    private var count = 0
    private var closing = false
    private var looked = 0
    /// What to put in place of what in the result of the command.
    private var edits: [String] = []

    static func run(in window: ProjectPane, _ arguments: [String]) {
        guard arguments.count > 1 else { return }
        window.onShown = { _ in
            let rehearsal = Rehearsal(
                window, into: arguments[1] == "-" ? nil : URL(filePath: arguments[1]),
                keep: arguments.dropFirst(2).first == "keep")
            running = rehearsal
            if arguments[0].hasPrefix("$ ") {
                rehearsal.edits = arguments[0].dropFirst(2).components(separatedBy: " => ")
                rehearsal.look()
                window.works.run(rehearsal.edits.removeFirst())
            } else {
                for text in arguments[0].components(separatedBy: " || ") {
                window.works.new()
                window.works.shown.draft = text
                window.works.prepare()
                rehearsal.look()
                window.works.ask()
                }
            }
            Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in
                MainActor.assumeIsolated { rehearsal.step() }
            }
        }
    }

    private init(_ window: ProjectPane, into pictures: URL?, keep: Bool) {
        self.window = window
        self.pictures = pictures
        self.keep = keep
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
        case .working: break
        case .waiting where looked < 4:
            looked += 1
            window.works.mapped = looked == 2 || looked == 3
        case .waiting where !closing:
            closing = true
            if keep { window.works.keep() } else { window.works.discard(window.works.shown) }
        // It is being kept.
        case .waiting where window.works.shown.problem == nil: break
        case .none where !window.works.all.isEmpty:
            (looked, closing) = (0, false)
            window.works.show(window.works.all[0])
        case .waiting, .none:
            NSApp.terminate(nil)
        }
    }

    /// Types in the result as the keyboard does, a letter at a time.
    private func type(_ new: String, over old: String) {
        func texts(in view: NSView) -> [NSTextView] {
            ((view as? NSTextView).map { [$0] } ?? []) + view.subviews.flatMap(texts)
        }
        let found = texts(in: window.view).first { $0.isEditable && $0.string.contains(old) }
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
            print(count, work.phase, work.now, work.changed.files, work.problem ?? "",
                work.steps.map { "\($0.ok.map { $0 ? "+" : "x" } ?? ".") \($0.text)" })
        }
    }
}

/// A picture of the window a view is in, as it is on the screen. An app may
/// take one of its own windows without being allowed to record the screen.
@MainActor
enum Picture {
    private typealias Take = @convention(c) (CGRect, UInt32, UInt32, UInt32) ->
        Unmanaged<CGImage>?

    /// Swift no longer knows the function, which is there all the same: what
    /// has come in its place asks to record all of the screen.
    private static let take: Take? = {
        let all = UnsafeMutableRawPointer(bitPattern: -2)
        return dlsym(all, "CGWindowListCreateImage").map { unsafeBitCast($0, to: Take.self) }
    }()

    static func take(of view: NSView, to file: URL) {
        guard let window = view.window else { return }
        let only = CGWindowListOption.optionIncludingWindow.rawValue
        let sharp = CGWindowImageOption([.boundsIgnoreFraming, .bestResolution]).rawValue
        guard
            let image = take?(.null, only, UInt32(window.windowNumber), sharp)?
                .takeRetainedValue()
        else { return }
        let bitmap = NSBitmapImageRep(cgImage: image)
        try? bitmap.representation(using: .png, properties: [:])?.write(to: file)
    }
}
